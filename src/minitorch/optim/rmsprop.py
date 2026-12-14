"""RMSprop (Hinton, 2012) com momentum e variante centrada; Adadelta (Zeiler, 2012)."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from minitorch.optim.optimizer import Optimizer, ParamsLike
from minitorch.tensor import Tensor


class RMSprop(Optimizer):
    """::

    v ← α·v + (1-α)·g²
    (centered) ḡ ← α·ḡ + (1-α)·g ;  den = sqrt(v - ḡ²) + ε   senão  den = sqrt(v) + ε
    b ← μ·b + g/den ; θ ← θ - lr·b      (sem momentum: θ ← θ - lr·g/den)
    """

    def __init__(
        self,
        params: ParamsLike,
        lr: float = 1e-2,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        centered: bool = False,
    ) -> None:
        defaults = dict(
            lr=lr,
            alpha=alpha,
            eps=eps,
            weight_decay=weight_decay,
            momentum=momentum,
            centered=centered,
        )
        super().__init__(params, defaults)

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        if not 0.0 <= group["alpha"] < 1.0:
            raise ValueError(f"alpha deve estar em [0, 1); recebeu {group['alpha']}")
        if group["eps"] < 0 or group["weight_decay"] < 0 or group["momentum"] < 0:
            raise ValueError("eps, weight_decay e momentum devem ser >= 0")

    def _update(self, p: Tensor, grad: np.ndarray, st: Dict[str, Any], group: Dict) -> None:
        a = group["alpha"]
        g = grad + group["weight_decay"] * p.data if group["weight_decay"] else grad
        if not st:
            st["square_avg"] = np.zeros_like(p.data)
            if group["centered"]:
                st["grad_avg"] = np.zeros_like(p.data)
            if group["momentum"]:
                st["momentum_buffer"] = np.zeros_like(p.data)
        st["square_avg"] = a * st["square_avg"] + (1 - a) * (g * g)
        if group["centered"]:
            st["grad_avg"] = a * st["grad_avg"] + (1 - a) * g
            # Jensen garante v − ḡ² ≥ 0; em ponto flutuante a diferença pode sair ligeiramente
            # negativa (e a raiz daria NaN), então é truncada em zero
            den = np.sqrt(np.maximum(st["square_avg"] - st["grad_avg"] ** 2, 0.0)) + group["eps"]
        else:
            den = np.sqrt(st["square_avg"]) + group["eps"]
        if group["momentum"]:
            st["momentum_buffer"] = group["momentum"] * st["momentum_buffer"] + g / den
            p.data = p.data - group["lr"] * st["momentum_buffer"]
        else:
            p.data = p.data - group["lr"] * g / den


class Adadelta(Optimizer):
    """::

    v ← ρ·v + (1-ρ)·g²
    Δ = sqrt(u + ε) / sqrt(v + ε) · g
    u ← ρ·u + (1-ρ)·Δ²
    θ ← θ - lr·Δ
    """

    def __init__(
        self,
        params: ParamsLike,
        lr: float = 1.0,
        rho: float = 0.9,
        eps: float = 1e-6,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, dict(lr=lr, rho=rho, eps=eps, weight_decay=weight_decay))

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        if not 0.0 <= group["rho"] <= 1.0:
            raise ValueError(f"rho deve estar em [0, 1]; recebeu {group['rho']}")
        if group["eps"] < 0 or group["weight_decay"] < 0:
            raise ValueError("eps e weight_decay devem ser >= 0")

    def _update(self, p: Tensor, grad: np.ndarray, st: Dict[str, Any], group: Dict) -> None:
        rho, eps = group["rho"], group["eps"]
        g = grad + group["weight_decay"] * p.data if group["weight_decay"] else grad
        if not st:
            st["square_avg"] = np.zeros_like(p.data)
            st["acc_delta"] = np.zeros_like(p.data)
        st["square_avg"] = rho * st["square_avg"] + (1 - rho) * (g * g)
        delta = np.sqrt(st["acc_delta"] + eps) / np.sqrt(st["square_avg"] + eps) * g
        st["acc_delta"] = rho * st["acc_delta"] + (1 - rho) * (delta * delta)
        p.data = p.data - group["lr"] * delta
