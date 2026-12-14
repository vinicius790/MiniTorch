"""Otimizadores modernos: SignSGD, Sophia-G e Muon (apenas NumPy)."""

from __future__ import annotations

import numbers
from typing import Any, Dict

import numpy as np

from minitorch.optim.optimizer import Optimizer, ParamsLike
from minitorch.tensor import Tensor

__all__ = ["SignSGD", "SophiaG", "Muon", "newton_schulz_orthogonalize"]


def _num(group: Dict[str, Any], name: str) -> float:
    value = group[name]
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} deve ser numérico")
    return value


def newton_schulz_orthogonalize(g: np.ndarray, steps: int = 5) -> np.ndarray:
    """Aproxima a ortogonalização de ``g`` por iteração quíntica de Newton-Schulz."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = np.asarray(g)
    dtype = x.dtype if x.dtype.kind == "f" else np.float32
    x = x.astype(dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    norm = np.linalg.norm(x)
    if norm == 0:
        return (x.T if transposed else x).copy()
    x = x / norm
    for _ in range(steps):
        m = x @ x.T
        x = a * x + (b * m + c * (m @ m)) @ x
    x = x.astype(dtype, copy=False)
    return x.T if transposed else x


class SignSGD(Optimizer):
    """SignSGD com momentum: ``θ ← θ - lr·sign(m)``."""

    def __init__(self, params: ParamsLike, lr: float = 1e-3, momentum: float = 0.9,
                 weight_decay: float = 0.0) -> None:
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        if not 0.0 <= _num(group, "momentum") < 1.0:
            raise ValueError("momentum deve estar em [0, 1)")
        if _num(group, "weight_decay") < 0:
            raise ValueError("weight_decay deve ser >= 0")

    def _update(self, p: Tensor, grad: np.ndarray, state: Dict[str, Any], group: Dict) -> None:
        mom = group["momentum"]
        buf = state.get("momentum_buffer")
        buf = grad.copy() if buf is None else mom * buf + (1.0 - mom) * grad
        state["momentum_buffer"] = buf
        new = p.data * (1.0 - group["lr"] * group["weight_decay"]) - group["lr"] * np.sign(buf)
        p.data = new.astype(p.data.dtype, copy=False)


class SophiaG(Optimizer):
    """Sophia-G com hessiana diagonal estimada por EMA de ``grad²``."""

    def __init__(self, params: ParamsLike, lr: float = 1e-4, betas=(0.965, 0.99),
                 rho: float = 0.04, weight_decay: float = 0.0, eps: float = 1e-12) -> None:
        super().__init__(params, dict(lr=lr, betas=betas, rho=rho,
                                      weight_decay=weight_decay, eps=eps))

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        betas = group["betas"]
        if not isinstance(betas, (tuple, list)) or len(betas) != 2:
            raise ValueError("betas deve ter dois valores")
        for b in betas:
            if isinstance(b, (bool, np.bool_)) or not isinstance(b, numbers.Real):
                raise TypeError("betas deve ser numérico")
            if not 0.0 <= b < 1.0:
                raise ValueError("betas devem estar em [0, 1)")
        if _num(group, "rho") <= 0:
            raise ValueError("rho deve ser > 0")
        if _num(group, "weight_decay") < 0:
            raise ValueError("weight_decay deve ser >= 0")
        if _num(group, "eps") <= 0:
            raise ValueError("eps deve ser > 0")

    def _update(self, p: Tensor, grad: np.ndarray, state: Dict[str, Any], group: Dict) -> None:
        b1, b2 = group["betas"]
        m = state.get("exp_avg")
        h = state.get("hessian")
        if m is None:
            m = np.zeros_like(grad)
            h = np.zeros_like(grad)
        m = b1 * m + (1.0 - b1) * grad
        h = b2 * h + (1.0 - b2) * grad * grad
        state["exp_avg"], state["hessian"] = m, h
        upd = np.clip(m / np.maximum(group["rho"] * h, group["eps"]), -1.0, 1.0)
        new = p.data * (1.0 - group["lr"] * group["weight_decay"]) - group["lr"] * upd
        p.data = new.astype(p.data.dtype, copy=False)


class Muon(Optimizer):
    """Muon: momentum + ortogonalização Newton-Schulz para parâmetros 2D."""

    def __init__(self, params: ParamsLike, lr: float = 0.02, momentum: float = 0.95,
                 ns_steps: int = 5, weight_decay: float = 0.0) -> None:
        super().__init__(params, dict(lr=lr, momentum=momentum, ns_steps=ns_steps,
                                      weight_decay=weight_decay))

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        if not 0.0 <= _num(group, "momentum") < 1.0:
            raise ValueError("momentum deve estar em [0, 1)")
        steps = group["ns_steps"]
        if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, numbers.Integral):
            raise TypeError("ns_steps deve ser inteiro")
        if steps < 1:
            raise ValueError("ns_steps deve ser >= 1")
        if _num(group, "weight_decay") < 0:
            raise ValueError("weight_decay deve ser >= 0")

    def _update(self, p: Tensor, grad: np.ndarray, state: Dict[str, Any], group: Dict) -> None:
        mom = group["momentum"]
        buf = state.get("momentum_buffer")
        buf = grad.copy() if buf is None else mom * buf + grad
        state["momentum_buffer"] = buf
        d = grad + mom * buf
        if p.data.ndim == 2:
            d = newton_schulz_orthogonalize(d, group["ns_steps"])
            d = d * max(1.0, p.data.shape[0] / p.data.shape[1]) ** 0.5
        new = p.data * (1.0 - group["lr"] * group["weight_decay"]) - group["lr"] * d
        p.data = new.astype(p.data.dtype, copy=False)
