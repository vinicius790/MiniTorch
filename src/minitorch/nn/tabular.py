"""Blocos de Deep Learning tabular: Tokenizers de features, TabResNet e FT-Transformer."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from minitorch import functional as F
from minitorch.nn.container import ModuleList
from minitorch.nn.dropout import Dropout
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.nn.normalization import BatchNorm1d, LayerNorm
from minitorch.nn.parameter import Parameter
from minitorch.nn.sparse import Embedding
from minitorch.nn.transformer import TransformerEncoder, TransformerEncoderLayer
from minitorch.tensor import Tensor, cat, get_default_dtype, get_rng, stack

__all__ = [
    "NumericalFeatureTokenizer",
    "CategoricalFeatureTokenizer",
    "TabResNetBlock",
    "FTTransformer",
]


class NumericalFeatureTokenizer(Module):
    """Converte ``(N, F_num)`` em tokens ``(N, F_num, d_token)`` via projeção por coluna."""

    def __init__(
        self,
        n_features: int,
        d_token: int,
        bias: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if n_features < 1 or d_token < 1:
            raise ValueError("n_features e d_token devem ser >= 1")
        g = get_rng() if rng is None else rng
        dtype = get_default_dtype()
        bound = 1.0 / np.sqrt(d_token)
        self.n_features = n_features
        self.d_token = d_token
        self.weight = Parameter(g.uniform(-bound, bound, size=(n_features, d_token)).astype(dtype))
        self.bias = Parameter(np.zeros((n_features, d_token), dtype=dtype)) if bias else None

    def forward(self, x_num: Tensor) -> Tensor:
        """Transforma ``(N, F_num)`` em ``(N, F_num, d_token)``."""
        if x_num.ndim != 2 or x_num.shape[1] != self.n_features:
            raise ValueError(f"esperado shape (N, {self.n_features}); recebeu {x_num.shape}")
        out = x_num.unsqueeze(-1) * self.weight.unsqueeze(0)
        if self.bias is not None:
            out = out + self.bias.unsqueeze(0)
        return out


class CategoricalFeatureTokenizer(Module):
    """Converte colunas categóricas inteiras ``(N, F_cat)`` em tokens ``(N, F_cat, d_token)``."""

    def __init__(
        self,
        cardinalities: Sequence[int],
        d_token: int,
        bias: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if not cardinalities or d_token < 1 or any(c < 1 for c in cardinalities):
            raise ValueError("cardinalities deve ser não vazia com valores >= 1 e d_token >= 1")
        g = get_rng() if rng is None else rng
        dtype = get_default_dtype()
        self.cardinalities = tuple(int(c) for c in cardinalities)
        self.d_token = d_token
        self.embeddings = ModuleList([Embedding(c, d_token, rng=g) for c in self.cardinalities])
        self.bias = (
            Parameter(np.zeros((len(self.cardinalities), d_token), dtype=dtype)) if bias else None
        )

    def forward(self, x_cat: Tensor | np.ndarray) -> Tensor:
        """Transforma índices inteiros ``(N, F_cat)`` em ``(N, F_cat, d_token)``."""
        arr = x_cat.data if isinstance(x_cat, Tensor) else np.asarray(x_cat)
        if arr.ndim != 2 or arr.shape[1] != len(self.cardinalities):
            raise ValueError(
                f"esperado shape (N, {len(self.cardinalities)}); recebeu {arr.shape}"
            )
        cols = [emb(arr[:, i]) for i, emb in enumerate(self.embeddings)]
        out = stack(cols, axis=1)
        if self.bias is not None:
            out = out + self.bias.unsqueeze(0)
        return out


class TabResNetBlock(Module):
    """Bloco residual tabular (BatchNorm -> Linear -> ReLU -> Dropout -> Linear + resíduo)."""

    def __init__(
        self,
        d_main: int,
        d_hidden: int,
        dropout: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if d_main < 1 or d_hidden < 1:
            raise ValueError("d_main e d_hidden devem ser >= 1")
        g = get_rng() if rng is None else rng
        self.norm = BatchNorm1d(d_main)
        self.fc1 = Linear(d_main, d_hidden, rng=g)
        self.drop = Dropout(dropout, rng=g)
        self.fc2 = Linear(d_hidden, d_main, rng=g)

    def forward(self, x: Tensor) -> Tensor:
        """Aplica bloco residual sobre matriz tabular ``(N, d_main)``."""
        h = self.fc2(self.drop(F.relu(self.fc1(self.norm(x)))))
        return x + h


class FTTransformer(Module):
    """Feature Tokenizer + Transformer para dados tabulares numéricos e categóricos."""

    def __init__(
        self,
        n_num_features: int,
        d_token: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        n_classes: int = 2,
        cardinalities: Sequence[int] = (),
        ff_mult: int = 2,
        dropout: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if n_num_features < 0 or (n_num_features == 0 and not cardinalities):
            raise ValueError("FTTransformer precisa de ao menos uma feature numérica ou categórica")
        if d_token < 1 or n_heads < 1 or n_layers < 1 or n_classes < 1:
            raise ValueError("hiperparâmetros estruturais do FTTransformer devem ser >= 1")
        g = get_rng() if rng is None else rng
        dtype = get_default_dtype()
        self.num_tokenizer = (
            NumericalFeatureTokenizer(n_num_features, d_token, rng=g)
            if n_num_features > 0
            else None
        )
        self.cat_tokenizer = (
            CategoricalFeatureTokenizer(cardinalities, d_token, rng=g) if cardinalities else None
        )
        self.cls_token = Parameter((g.standard_normal((1, 1, d_token)) * 0.02).astype(dtype))
        enc_layer = TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * ff_mult,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            rng=g,
        )
        self.encoder = TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head_norm = LayerNorm(d_token)
        self.head = Linear(d_token, n_classes, rng=g)

    def forward(
        self, x_num: Optional[Tensor] = None, x_cat: Optional[Tensor | np.ndarray] = None
    ) -> Tensor:
        """Retorna logits ``(N, n_classes)`` a partir de features numéricas e/ou categóricas."""
        tokens = []
        batch = None
        if self.num_tokenizer is not None:
            if x_num is None:
                raise ValueError("x_num é obrigatório quando n_num_features > 0")
            t_num = self.num_tokenizer(x_num)
            batch = t_num.shape[0]
            tokens.append(t_num)
        if self.cat_tokenizer is not None:
            if x_cat is None:
                raise ValueError("x_cat é obrigatório quando cardinalities foi informado")
            t_cat = self.cat_tokenizer(x_cat)
            batch = t_cat.shape[0] if batch is None else batch
            tokens.append(t_cat)
        assert batch is not None
        cls = self.cls_token.expand(batch, 1, self.cls_token.shape[-1])
        seq = cat([cls] + tokens, axis=1)
        encoded = self.encoder(seq)
        return self.head(self.head_norm(encoded[:, 0, :]))
