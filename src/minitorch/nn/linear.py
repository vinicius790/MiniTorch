"""Camadas lineares e de forma: ``Linear``, ``Identity``, ``Flatten``, ``Unflatten``."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from minitorch import functional as F
from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.tensor import Tensor, get_rng


class Identity(Module):
    """Devolve a entrada sem alterações (útil como placeholder)."""

    def forward(self, x: Tensor) -> Tensor:
        return x


class Linear(Module):
    """Camada linear: ``y = x @ Wᵀ + b`` com W de shape (out_features, in_features).

    Inicialização Xavier/Glorot uniforme em ±sqrt(6 / (in + out)) e bias zero;
    passe ``rng=np.random.default_rng(seed)`` para reprodutibilidade.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError(
                f"in_features e out_features devem ser >= 1 ({in_features}, {out_features})"
            )
        self.in_features = in_features
        self.out_features = out_features
        lim = np.sqrt(6.0 / (in_features + out_features))
        g = rng if rng is not None else get_rng()
        self.weight = Parameter(g.uniform(-lim, lim, size=(out_features, in_features)), "weight")
        if bias:
            self.bias = Parameter(np.zeros(out_features), "bias")
        else:
            self.bias = None  # type: ignore[assignment]

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"Linear espera última dimensão {self.in_features}; recebeu shape={x.shape}"
            )
        return F.linear(x, self.weight, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


class Bilinear(Module):
    """y_k = x1ᵀ · W_k · x2 + b_k — interação multiplicativa entre duas entradas."""

    def __init__(
        self,
        in1_features: int,
        in2_features: int,
        out_features: int,
        bias: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if min(in1_features, in2_features, out_features) < 1:
            raise ValueError("Bilinear: todas as dimensões devem ser >= 1")
        self.in1_features, self.in2_features = in1_features, in2_features
        self.out_features = out_features
        bound = 1.0 / np.sqrt(in1_features)  # mesma escala do PyTorch
        g = rng if rng is not None else get_rng()
        w = g.uniform(-bound, bound, size=(out_features, in1_features, in2_features))
        self.weight = Parameter(w, "weight")
        if bias:
            self.bias = Parameter(g.uniform(-bound, bound, size=out_features), "bias")
        else:
            self.bias = None  # type: ignore[assignment]

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        if x1.ndim != 2 or x2.ndim != 2 or x1.shape[0] != x2.shape[0]:
            raise ValueError(f"Bilinear espera (N, in1) e (N, in2); recebeu {x1.shape}, {x2.shape}")
        return F.bilinear(x1, x2, self.weight, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in1_features={self.in1_features}, in2_features={self.in2_features}, "
            f"out_features={self.out_features}, bias={self.bias is not None}"
        )


class Flatten(Module):
    """Achata as dimensões ``start_dim..end_dim`` (padrão: tudo menos o lote)."""

    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, x: Tensor) -> Tensor:
        return x.flatten(self.start_dim, self.end_dim)

    def extra_repr(self) -> str:
        return f"start_dim={self.start_dim}, end_dim={self.end_dim}"


class Unflatten(Module):
    """Expande a dimensão ``dim`` em ``unflattened_size`` (inverso de Flatten)."""

    def __init__(self, dim: int, unflattened_size: Sequence[int]) -> None:
        super().__init__()
        self.dim = dim
        self.unflattened_size = tuple(unflattened_size)

    def forward(self, x: Tensor) -> Tensor:
        d = self.dim % x.ndim
        if int(np.prod(self.unflattened_size)) != x.shape[d]:
            raise ValueError(f"Unflatten: {self.unflattened_size} não tem {x.shape[d]} elementos")
        return x.reshape(x.shape[:d] + self.unflattened_size + x.shape[d + 1 :])

    def extra_repr(self) -> str:
        return f"dim={self.dim}, unflattened_size={self.unflattened_size}"
