"""Atenção multi-cabeça e encoder Transformer (Vaswani et al., 2017).

Tudo é composição de operações do Tensor (matmul, softmax, reshapes, máscaras),
então o autograd cuida do backward — inclusive das máscaras causais e de padding.
"""

from __future__ import annotations

import copy
import math
from typing import Optional, Tuple, Union

import numpy as np

from minitorch import functional as F
from minitorch.nn.container import ModuleList
from minitorch.nn.dropout import Dropout
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.nn.normalization import LayerNorm
from minitorch.tensor import Tensor, get_default_dtype

MaskLike = Optional[Union[Tensor, np.ndarray]]


def _np_mask(mask: MaskLike) -> Optional[np.ndarray]:
    if mask is None:
        return None
    return mask.data if isinstance(mask, Tensor) else np.asarray(mask)


class MultiheadAttention(Module):
    """Atenção multi-cabeça com projeções Q, K, V e de saída.

    Entradas ``(L, N, E)`` (ou ``(N, L, E)`` com ``batch_first=True``).

    Máscaras seguem ``torch.nn.MultiheadAttention``:

    * ``attn_mask`` (L, S): booleana com **True = bloqueado**, ou float somada aos scores;
    * ``key_padding_mask`` (N, S): booleana com **True = posição de padding (ignorar)**.

    Devolve ``(saída, pesos)``; os pesos (N, L, S) são a média entre as cabeças
    (``None`` com ``need_weights=False``).
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        batch_first: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if embed_dim < 1 or num_heads < 1 or embed_dim % num_heads:
            raise ValueError(
                f"embed_dim ({embed_dim}) deve ser divisível por num_heads ({num_heads})"
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout deve estar em [0, 1); recebeu {dropout}")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.batch_first = batch_first
        self.rng = rng
        self.q_proj = Linear(embed_dim, embed_dim, bias, rng)
        self.k_proj = Linear(embed_dim, embed_dim, bias, rng)
        self.v_proj = Linear(embed_dim, embed_dim, bias, rng)
        self.out_proj = Linear(embed_dim, embed_dim, bias, rng)

    def _heads(self, x: Tensor) -> Tensor:
        n, length, _ = x.shape
        return x.reshape(n, length, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask: MaskLike = None,
        need_weights: bool = True,
        attn_mask: MaskLike = None,
        is_causal: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError("MultiheadAttention espera entradas 3D")
        if not self.batch_first:
            query, key, value = (t.swapaxes(0, 1) for t in (query, key, value))
        if query.shape[-1] != self.embed_dim:
            raise ValueError(f"embed_dim esperado {self.embed_dim}; recebeu {query.shape[-1]}")
        n, length, _ = query.shape
        src_len = key.shape[1]

        q = self._heads(self.q_proj(query))  # (N, H, L, d)
        k = self._heads(self.k_proj(key))  # (N, H, S, d)
        v = self._heads(self.v_proj(value))

        allowed = None
        additive = None
        am = _np_mask(attn_mask)
        if am is not None:
            if am.shape[-2:] != (length, src_len):
                raise ValueError(f"attn_mask deve ter shape ({length}, {src_len})")
            if am.dtype == bool:
                allowed = ~am
            else:
                additive = am
        kpm = _np_mask(key_padding_mask)
        if kpm is not None:
            if kpm.shape != (n, src_len):
                raise ValueError(f"key_padding_mask deve ter shape ({n}, {src_len})")
            keep = ~kpm.astype(bool)[:, None, None, :]
            allowed = keep if allowed is None else (allowed & keep)

        # uma consulta sem nenhuma chave permitida daria softmax de linha inteira -inf, isto é NaN
        # silencioso; falhar aqui com a causa é melhor que propagar NaN até a perda
        bloqueadas = np.zeros((n, length), dtype=bool)
        if allowed is not None:
            bloqueadas |= ~np.broadcast_to(allowed, (n, 1, length, src_len)).any(axis=-1)[:, 0]
        if additive is not None:
            bloqueadas |= np.all(
                np.isneginf(np.broadcast_to(additive, (n, 1, length, src_len))), axis=-1
            )[:, 0]
        if bloqueadas.any():
            amostras, consultas = np.nonzero(bloqueadas)
            raise ValueError(
                "atenção sem chave permitida para algumas consultas (máscara bloqueia tudo): "
                f"amostra(s) {sorted(set(amostras.tolist()))}, consulta(s) {sorted(set(consultas.tolist()))[:5]}"
            )
        out, attn = F._attention(
            q, k, v, allowed, additive, is_causal, self.dropout, self.training, self.rng
        )
        out = out.permute(0, 2, 1, 3).reshape(n, length, self.embed_dim)
        out = self.out_proj(out)
        if not self.batch_first:
            out = out.swapaxes(0, 1)
        weights = attn.mean(axis=1) if need_weights else None
        return out, weights

    def extra_repr(self) -> str:
        return (
            f"embed_dim={self.embed_dim}, num_heads={self.num_heads}, "
            f"dropout={self.dropout}, batch_first={self.batch_first}"
        )


class TransformerEncoderLayer(Module):
    """Bloco do encoder: self-attention + feed-forward, cada um com residual e LayerNorm.

    ``norm_first=False`` (pós-norm, como no artigo original) ou ``True`` (pré-norm,
    mais estável em redes profundas).
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        norm_first: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if activation not in ("relu", "gelu"):
            raise ValueError(f"activation deve ser 'relu' ou 'gelu'; recebeu {activation!r}")
        self.self_attn = MultiheadAttention(d_model, nhead, dropout, True, batch_first, rng)
        self.linear1 = Linear(d_model, dim_feedforward, rng=rng)
        self.linear2 = Linear(dim_feedforward, d_model, rng=rng)
        self.norm1 = LayerNorm(d_model, layer_norm_eps)
        self.norm2 = LayerNorm(d_model, layer_norm_eps)
        self.dropout = Dropout(dropout, rng)
        self.dropout1 = Dropout(dropout, rng)
        self.dropout2 = Dropout(dropout, rng)
        self.activation = activation
        self.norm_first = norm_first

    def _sa(self, x: Tensor, mask: MaskLike, kpm: MaskLike, is_causal: bool) -> Tensor:
        out, _ = self.self_attn(
            x, x, x, key_padding_mask=kpm, need_weights=False, attn_mask=mask, is_causal=is_causal
        )
        return self.dropout1(out)

    def _ff(self, x: Tensor) -> Tensor:
        h = self.linear1(x)
        h = h.relu() if self.activation == "relu" else F.gelu(h)
        return self.dropout2(self.linear2(self.dropout(h)))

    def forward(
        self,
        src: Tensor,
        src_mask: MaskLike = None,
        src_key_padding_mask: MaskLike = None,
        is_causal: bool = False,
    ) -> Tensor:
        x = src
        if self.norm_first:
            x = x + self._sa(self.norm1(x), src_mask, src_key_padding_mask, is_causal)
            x = x + self._ff(self.norm2(x))
        else:
            x = self.norm1(x + self._sa(x, src_mask, src_key_padding_mask, is_causal))
            x = self.norm2(x + self._ff(x))
        return x

    def extra_repr(self) -> str:
        return f"activation={self.activation!r}, norm_first={self.norm_first}"


class TransformerEncoder(Module):
    """Pilha de ``num_layers`` cópias **independentes** de ``encoder_layer``."""

    def __init__(
        self, encoder_layer: TransformerEncoderLayer, num_layers: int, norm: Optional[Module] = None
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers deve ser >= 1; recebeu {num_layers}")
        self.layers = ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(
        self,
        src: Tensor,
        mask: MaskLike = None,
        src_key_padding_mask: MaskLike = None,
        is_causal: bool = False,
    ) -> Tensor:
        x = src
        for layer in self.layers:
            x = layer(x, mask, src_key_padding_mask, is_causal)
        return self.norm(x) if self.norm is not None else x


class TransformerDecoderLayer(Module):
    """Bloco do decoder: self-attention (causal) + cross-attention sobre a memória do
    encoder + feed-forward, cada um com residual e LayerNorm (pós ou pré-norm)."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        norm_first: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if activation not in ("relu", "gelu"):
            raise ValueError(f"activation deve ser 'relu' ou 'gelu'; recebeu {activation!r}")
        self.self_attn = MultiheadAttention(d_model, nhead, dropout, True, batch_first, rng)
        self.multihead_attn = MultiheadAttention(d_model, nhead, dropout, True, batch_first, rng)
        self.linear1 = Linear(d_model, dim_feedforward, rng=rng)
        self.linear2 = Linear(dim_feedforward, d_model, rng=rng)
        self.norm1 = LayerNorm(d_model, layer_norm_eps)
        self.norm2 = LayerNorm(d_model, layer_norm_eps)
        self.norm3 = LayerNorm(d_model, layer_norm_eps)
        self.dropout = Dropout(dropout, rng)
        self.dropout1 = Dropout(dropout, rng)
        self.dropout2 = Dropout(dropout, rng)
        self.dropout3 = Dropout(dropout, rng)
        self.activation = activation
        self.norm_first = norm_first

    def _sa(self, x: Tensor, mask: MaskLike, kpm: MaskLike, is_causal: bool) -> Tensor:
        out, _ = self.self_attn(
            x, x, x, key_padding_mask=kpm, need_weights=False, attn_mask=mask, is_causal=is_causal
        )
        return self.dropout1(out)

    def _mha(self, x: Tensor, memory: Tensor, mask: MaskLike, kpm: MaskLike) -> Tensor:
        out, _ = self.multihead_attn(
            x, memory, memory, key_padding_mask=kpm, need_weights=False, attn_mask=mask
        )
        return self.dropout2(out)

    def _ff(self, x: Tensor) -> Tensor:
        h = self.linear1(x)
        h = h.relu() if self.activation == "relu" else F.gelu(h)
        return self.dropout3(self.linear2(self.dropout(h)))

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: MaskLike = None,
        memory_mask: MaskLike = None,
        tgt_key_padding_mask: MaskLike = None,
        memory_key_padding_mask: MaskLike = None,
        tgt_is_causal: bool = False,
    ) -> Tensor:
        x = tgt
        if self.norm_first:
            x = x + self._sa(self.norm1(x), tgt_mask, tgt_key_padding_mask, tgt_is_causal)
            x = x + self._mha(self.norm2(x), memory, memory_mask, memory_key_padding_mask)
            x = x + self._ff(self.norm3(x))
        else:
            x = self.norm1(x + self._sa(x, tgt_mask, tgt_key_padding_mask, tgt_is_causal))
            x = self.norm2(x + self._mha(x, memory, memory_mask, memory_key_padding_mask))
            x = self.norm3(x + self._ff(x))
        return x

    def extra_repr(self) -> str:
        return f"activation={self.activation!r}, norm_first={self.norm_first}"


class TransformerDecoder(Module):
    """Pilha de ``num_layers`` cópias **independentes** de ``decoder_layer``."""

    def __init__(
        self, decoder_layer: TransformerDecoderLayer, num_layers: int, norm: Optional[Module] = None
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers deve ser >= 1; recebeu {num_layers}")
        self.layers = ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: MaskLike = None,
        memory_mask: MaskLike = None,
        tgt_key_padding_mask: MaskLike = None,
        memory_key_padding_mask: MaskLike = None,
        tgt_is_causal: bool = False,
    ) -> Tensor:
        x = tgt
        for layer in self.layers:
            x = layer(
                x,
                memory,
                tgt_mask,
                memory_mask,
                tgt_key_padding_mask,
                memory_key_padding_mask,
                tgt_is_causal,
            )
        return self.norm(x) if self.norm is not None else x


class Transformer(Module):
    """Transformer encoder-decoder completo (Vaswani et al., 2017), como ``nn.Transformer``."""

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        norm_first: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        enc = TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, activation, layer_norm_eps, batch_first,
            norm_first, rng,
        )  # fmt: skip
        dec = TransformerDecoderLayer(
            d_model, nhead, dim_feedforward, dropout, activation, layer_norm_eps, batch_first,
            norm_first, rng,
        )  # fmt: skip
        self.encoder = TransformerEncoder(
            enc, num_encoder_layers, LayerNorm(d_model, layer_norm_eps)
        )
        self.decoder = TransformerDecoder(
            dec, num_decoder_layers, LayerNorm(d_model, layer_norm_eps)
        )
        self.d_model, self.nhead, self.batch_first = d_model, nhead, batch_first

    def forward(
        self,
        src: Tensor,
        tgt: Tensor,
        src_mask: MaskLike = None,
        tgt_mask: MaskLike = None,
        memory_mask: MaskLike = None,
        src_key_padding_mask: MaskLike = None,
        tgt_key_padding_mask: MaskLike = None,
        memory_key_padding_mask: MaskLike = None,
        src_is_causal: bool = False,
        tgt_is_causal: bool = False,
    ) -> Tensor:
        memory = self.encoder(src, src_mask, src_key_padding_mask, src_is_causal)
        return self.decoder(
            tgt,
            memory,
            tgt_mask,
            memory_mask,
            tgt_key_padding_mask,
            memory_key_padding_mask,
            tgt_is_causal,
        )

    @staticmethod
    def generate_square_subsequent_mask(size: int) -> np.ndarray:
        """Máscara causal **aditiva** (0 na diagonal e abaixo, -inf acima), como no PyTorch."""
        return np.triu(np.full((size, size), -np.inf), k=1)

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, nhead={self.nhead}, batch_first={self.batch_first}"


class PositionalEncoding(Module):
    """Codificação posicional senoidal (fixa, buffer ``pe``) somada à entrada.

    PE[pos, 2i] = sin(pos / 10000^(2i/d)), PE[pos, 2i+1] = cos(pos / 10000^(2i/d)).
    """

    def __init__(
        self,
        d_model: int,
        max_len: int = 5000,
        dropout: float = 0.0,
        batch_first: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        pos = np.arange(max_len)[:, None]
        div = np.exp(np.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = np.zeros((max_len, d_model), dtype=get_default_dtype())
        pe[:, 0::2] = np.sin(pos * div)
        pe[:, 1::2] = np.cos(pos * div)[:, : d_model // 2]
        self.register_buffer("pe", pe)
        self.batch_first = batch_first
        self.dropout = Dropout(dropout, rng)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[2] != self.pe.shape[1]:
            raise ValueError(
                f"PositionalEncoding espera entrada 3D com d_model={self.pe.shape[1]}; "
                f"recebeu shape={x.shape}"
            )
        length = x.shape[1] if self.batch_first else x.shape[0]
        if length > self.pe.shape[0]:
            raise ValueError(f"sequência ({length}) maior que max_len ({self.pe.shape[0]})")
        pe = self.pe[:length]
        pe = pe[None] if self.batch_first else pe[:, None]
        return self.dropout(x + Tensor(pe, dtype=x.dtype))

    def extra_repr(self) -> str:
        return f"d_model={self.pe.shape[1]}, max_len={self.pe.shape[0]}"
