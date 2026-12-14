"""PEFT extra: IA³ (Liu et al., 2022) e adaptador gargalo (Houlsby et al., 2019)."""

from __future__ import annotations

from typing import Dict

import numpy as np

from minitorch.nn.activation import SiLU
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.tensor import Tensor

__all__ = ["IA3Linear", "BottleneckAdapter", "trainable_parameter_summary"]


class IA3Linear(Module):
    """Envolve uma ``Linear`` congelada com um vetor de escala aprendido ``ia3_l``.

    Saída: ``(x @ W.T) * l + bias``; com ``is_feedforward=True`` a *entrada* é
    escalada: ``(x * l) @ W.T + bias``.
    """

    def __init__(self, base: Linear, is_feedforward: bool = False) -> None:
        super().__init__()
        if not isinstance(base, Linear):
            raise TypeError(f"IA3Linear envolve uma Linear; recebeu {type(base).__name__}")
        self.base = base
        self.is_feedforward = is_feedforward
        base.weight.requires_grad = False
        if base.bias is not None:
            base.bias.requires_grad = False
        n = base.in_features if is_feedforward else base.out_features
        dt = base.weight.data.dtype
        self.ia3_l = Parameter(np.ones(n, dtype=dt), "ia3_l")
        self.ia3_l.data = self.ia3_l.data.astype(dt)
        self.merged = False

    def forward(self, x: Tensor) -> Tensor:
        if self.merged:
            return self.base(x)
        w = self.base.weight
        if self.is_feedforward:
            out = (x * self.ia3_l) @ w.T
            return out + self.base.bias if self.base.bias is not None else out
        out = (x @ w.T) * self.ia3_l
        return out + self.base.bias if self.base.bias is not None else out

    def merge(self) -> None:
        """Incorpora ``l`` em ``W`` (e no bias, se não for feedforward). Idempotente."""
        if self.merged:
            return
        self._scale(self.ia3_l.data, inverse=False)
        self.merged = True

    def unmerge(self) -> None:
        """Desfaz ``merge()``."""
        if not self.merged:
            return
        self._scale(self.ia3_l.data, inverse=True)
        self.merged = False

    def _scale(self, l: np.ndarray, inverse: bool) -> None:
        w = self.base.weight.data
        f = (1.0 / l) if inverse else l
        if self.is_feedforward:
            self.base.weight.data = (w * f[None, :]).astype(w.dtype, copy=False)
        else:
            self.base.weight.data = (w * f[:, None]).astype(w.dtype, copy=False)
            b = self.base.bias
            if b is not None:
                b.data = (b.data * f).astype(b.data.dtype, copy=False)


class BottleneckAdapter(Module):
    """Adaptador gargalo: ``x + up(silu(down(x)))``, com ``up`` zerado (identidade inicial)."""

    def __init__(self, d_model: int, bottleneck_dim: int = 16) -> None:
        super().__init__()
        self.down = Linear(d_model, bottleneck_dim)
        self.up = Linear(bottleneck_dim, d_model)
        self.act = SiLU()
        self.up.weight.data = np.zeros_like(self.up.weight.data)
        if self.up.bias is not None:
            self.up.bias.data = np.zeros_like(self.up.bias.data)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.up(self.act(self.down(x)))


def trainable_parameter_summary(model: Module) -> Dict[str, float]:
    """Resumo: ``trainable_params``, ``all_params`` e ``trainable_pct``."""
    allp = 0
    tr = 0
    for p in model.parameters():
        n = int(p.data.size)
        allp += n
        if p.requires_grad:
            tr += n
    return {
        "trainable_params": tr,
        "all_params": allp,
        "trainable_pct": 100.0 * tr / allp if allp else 0.0,
    }
