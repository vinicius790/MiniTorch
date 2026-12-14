"""Blocos de LLMs modernos: RoPE, SwiGLU, atenção com grupos de K/V e KV-cache.

* :class:`RotaryEmbedding` — posições rotativas (Su et al., 2021): cada par de
  dimensões de Q/K é girado por um ângulo proporcional à posição, então o
  produto ``⟨q_m, k_n⟩`` depende só de ``m - n`` (posição **relativa**) e as
  normas são preservadas.
* :class:`SwiGLU` — FFN com porta (Shazeer, 2020): ``W₂(SiLU(W₁x) ⊙ W₃x)``.
* :class:`GroupedQueryAttention` — GQA (Ainslie et al., 2023): ``n_kv_heads``
  cabeças de K/V compartilhadas por grupos de cabeças de Q (``n_kv_heads = 1`` é
  MQA; ``= n_heads`` é a atenção multi-cabeça comum). Suporta :class:`KVCache`
  para geração incremental: cada token novo custa O(T) em vez de O(T²).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from minitorch import functional as F
from minitorch.functional.attention import _attention
from minitorch.nn.dropout import Dropout
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.tensor import Tensor, cat

__all__ = ["RotaryEmbedding", "apply_rotary", "SwiGLU", "KVCache", "GroupedQueryAttention"]


def apply_rotary(x: Tensor, cos: np.ndarray, sin: np.ndarray) -> Tensor:
    """Aplica a rotação RoPE (convenção "rotate half") a ``x`` (..., T, D).

    ``cos``/``sin`` têm shape (T, D) com as frequências repetidas nas duas metades.
    """
    d = x.shape[-1]
    half = d // 2
    rotated = cat([-x[..., half:], x[..., :half]], axis=-1)
    c = Tensor(cos, dtype=x.data.dtype)
    s = Tensor(sin, dtype=x.data.dtype)
    return x * c + rotated * s


class RotaryEmbedding(Module):
    """Embedding posicional rotativo para cabeças de dimensão ``dim`` (par).

    ``forward(x, offset)`` gira ``x`` (..., T, dim) usando as posições
    ``offset, …, offset + T - 1`` (``offset`` = tokens já no KV-cache).
    """

    def __init__(self, dim: int, base: float = 10_000.0) -> None:
        super().__init__()
        if dim < 2 or dim % 2:
            raise ValueError(f"RotaryEmbedding exige dim par >= 2; recebeu {dim}")
        self.dim, self.base = dim, base
        self.register_buffer("inv_freq", 1.0 / base ** (np.arange(0, dim, 2) / dim))

    def angles(self, length: int, offset: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        pos = np.arange(offset, offset + length, dtype=np.float64)
        freqs = pos[:, None] * self.inv_freq[None, :]
        emb = np.concatenate([freqs, freqs], axis=1)
        return np.cos(emb), np.sin(emb)

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        if x.shape[-1] != self.dim:
            raise ValueError(
                f"RotaryEmbedding(dim={self.dim}) recebeu última dimensão {x.shape[-1]}"
            )
        cos, sin = self.angles(x.shape[-2], offset)
        return apply_rotary(x, cos, sin)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, base={self.base:g}"


class SwiGLU(Module):
    """FFN com porta SiLU: ``W₂(SiLU(W₁x) ⊙ W₃x)``.

    ``hidden`` padrão = 8/3·d arredondado para múltiplo de ``multiple_of``
    (mantém o custo igual ao de uma FFN 4·d com duas matrizes).
    """

    def __init__(
        self,
        d_model: int,
        hidden: Optional[int] = None,
        bias: bool = False,
        multiple_of: int = 8,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if hidden is None:
            hidden = int(8 * d_model / 3)
            hidden = multiple_of * ((hidden + multiple_of - 1) // multiple_of)
        self.d_model, self.hidden = d_model, hidden
        self.w1 = Linear(d_model, hidden, bias=bias, rng=rng)
        self.w3 = Linear(d_model, hidden, bias=bias, rng=rng)
        self.w2 = Linear(hidden, d_model, bias=bias, rng=rng)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, hidden={self.hidden}"


class KVCache:
    """Chaves e valores já calculados de uma camada de atenção (geração incremental).

    Guarda tensores (N, n_kv_heads, S, head_dim); ``length`` é o número S de
    posições armazenadas. Use um cache por camada e ``reset()`` entre prompts.
    """

    def __init__(self) -> None:
        self.k: Optional[Tensor] = None
        self.v: Optional[Tensor] = None

    @property
    def length(self) -> int:
        return 0 if self.k is None else self.k.shape[2]

    def update(self, k: Tensor, v: Tensor) -> Tuple[Tensor, Tensor]:
        if self.k is None or self.v is None:
            self.k, self.v = k, v
        else:
            self.k = cat([self.k, k], axis=2)
            self.v = cat([self.v, v], axis=2)
        return self.k, self.v

    def reset(self) -> None:
        self.k = self.v = None

    def __repr__(self) -> str:
        return f"KVCache(length={self.length})"


class GroupedQueryAttention(Module):
    """Atenção causal com ``n_kv_heads`` grupos de K/V, RoPE opcional e KV-cache.

    Entrada/saída (N, T, d_model). ``forward(x, cache=cache)`` concatena K/V ao
    cache e usa ``offset = cache.length`` nas posições e na máscara causal.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        rope: bool = True,
        rope_base: float = 10_000.0,
        bias: bool = False,
        dropout: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        n_kv = n_heads if n_kv_heads is None else n_kv_heads
        if d_model % n_heads:
            raise ValueError(f"d_model ({d_model}) deve ser divisível por n_heads ({n_heads})")
        if n_kv < 1 or n_heads % n_kv:
            raise ValueError(f"n_kv_heads ({n_kv}) deve dividir n_heads ({n_heads})")
        self.d_model, self.n_heads, self.n_kv_heads = d_model, n_heads, n_kv
        self.head_dim = d_model // n_heads
        self.q_proj = Linear(d_model, d_model, bias=bias, rng=rng)
        self.k_proj = Linear(d_model, n_kv * self.head_dim, bias=bias, rng=rng)
        self.v_proj = Linear(d_model, n_kv * self.head_dim, bias=bias, rng=rng)
        self.o_proj = Linear(d_model, d_model, bias=bias, rng=rng)
        self.rotary = RotaryEmbedding(self.head_dim, rope_base) if rope else None
        self.dropout_p = dropout
        self.attn_dropout = Dropout(dropout, rng)

    def _split(self, x: Tensor, heads: int) -> Tensor:
        n, t, _ = x.shape
        return x.reshape(n, t, heads, self.head_dim).transpose(0, 2, 1, 3)

    def _repeat_kv(self, x: Tensor) -> Tensor:
        rep = self.n_heads // self.n_kv_heads
        if rep == 1:
            return x
        n, h, s, d = x.shape
        return x.unsqueeze(2).expand(n, h, rep, s, d).reshape(n, h * rep, s, d)

    def forward(
        self,
        x: Tensor,
        cache: Optional[KVCache] = None,
        is_causal: bool = True,
        key_padding_mask: Optional[np.ndarray] = None,
    ) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"GroupedQueryAttention espera (N, T, {self.d_model}); recebeu {x.shape}"
            )
        n, t, _ = x.shape
        offset = cache.length if cache is not None else 0
        q = self._split(self.q_proj(x), self.n_heads)
        k = self._split(self.k_proj(x), self.n_kv_heads)
        v = self._split(self.v_proj(x), self.n_kv_heads)
        if self.rotary is not None:
            q = self.rotary(q, offset)
            k = self.rotary(k, offset)
        if cache is not None:
            k, v = cache.update(k, v)
        s = k.shape[2]
        allowed: Optional[np.ndarray] = None
        if is_causal:
            allowed = np.arange(s)[None, :] <= (offset + np.arange(t))[:, None]
        if key_padding_mask is not None:
            kpm = np.asarray(key_padding_mask, dtype=bool)  # True = padding (ignorar)
            if kpm.shape != (n, s):
                raise ValueError(f"key_padding_mask deve ter shape {(n, s)}; recebeu {kpm.shape}")
            keep = ~kpm[:, None, None, :]
            allowed = keep if allowed is None else (allowed[None, None] & keep)
        if allowed is not None:
            # consulta sem chave permitida daria softmax de linha inteira -inf (NaN silencioso)
            sem_chave = ~np.broadcast_to(allowed, (n, 1, t, s)).any(axis=-1)[:, 0]
            if sem_chave.any():
                amostras, consultas = np.nonzero(sem_chave)
                raise ValueError(
                    "atenção sem chave permitida para algumas consultas (máscara bloqueia tudo): "
                    f"amostra(s) {sorted(set(amostras.tolist()))}, "
                    f"consulta(s) {sorted(set(consultas.tolist()))[:5]}"
                )
        out, _ = _attention(
            q,
            self._repeat_kv(k),
            self._repeat_kv(v),
            allowed=allowed,
            dropout_p=self.dropout_p,
            training=self.training,
            rng=self.attn_dropout.rng,
        )
        out = out.transpose(0, 2, 1, 3).reshape(n, t, self.d_model)
        return self.o_proj(out)

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, n_heads={self.n_heads}, n_kv_heads={self.n_kv_heads}, "
            f"rope={self.rotary is not None}"
        )
