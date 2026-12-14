"""Família Adam: Adam/AMSGrad (Kingma & Ba, 2015), AdamW (Loshchilov & Hutter, 2019),
Adamax (Kingma & Ba, 2015), NAdam (Dozat, 2016) e RAdam (Liu et al., 2020)."""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np

from minitorch.optim.optimizer import Optimizer, ParamsLike
from minitorch.tensor import Tensor


def _check_betas(betas: Tuple[float, float]) -> None:
    b1, b2 = betas
    if not (0.0 <= b1 < 1.0 and 0.0 <= b2 < 1.0):
        raise ValueError(f"betas devem estar em [0, 1); recebeu {betas}")


def _init_moments(st: Dict[str, Any], p: Tensor) -> None:
    if not st:
        st["step"] = 0
        st["exp_avg"] = np.zeros_like(p.data)
        st["exp_avg_sq"] = np.zeros_like(p.data)


class Adam(Optimizer):
    """Adam clássico com correção de viés; ``weight_decay`` é L2 acoplado ao gradiente.

    ::

        m ← β1·m + (1-β1)·g          v ← β2·v + (1-β2)·g²
        m̂ = m / (1-β1ᵗ)              v̂ = v / (1-β2ᵗ)   (AMSGrad: usa max(v) histórico)
        θ ← θ - lr·m̂ / (sqrt(v̂) + ε)
    """

    _decoupled = False

    def __init__(
        self,
        params: ParamsLike,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=(float(betas[0]), float(betas[1])),
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
        )
        super().__init__(params, defaults)

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        _check_betas(group["betas"])
        group["betas"] = (float(group["betas"][0]), float(group["betas"][1]))
        if group["eps"] < 0 or group["weight_decay"] < 0:
            raise ValueError("eps e weight_decay devem ser >= 0")

    # aliases de compatibilidade (versões anteriores expunham beta1/beta2)
    @property
    def beta1(self) -> float:
        return self.param_groups[0]["betas"][0]

    @property
    def beta2(self) -> float:
        return self.param_groups[0]["betas"][1]

    def _update(self, p: Tensor, grad: np.ndarray, st: Dict[str, Any], group: Dict) -> None:
        b1, b2 = group["betas"]
        lr, wd = group["lr"], group["weight_decay"]
        g = grad
        if wd:
            if self._decoupled:
                p.data = p.data * (1.0 - lr * wd)
            else:
                g = g + wd * p.data
        if not st:
            _init_moments(st, p)
            if group["amsgrad"]:
                st["max_exp_avg_sq"] = np.zeros_like(p.data)
        st["step"] += 1
        t = st["step"]
        st["exp_avg"] = b1 * st["exp_avg"] + (1 - b1) * g
        st["exp_avg_sq"] = b2 * st["exp_avg_sq"] + (1 - b2) * (g * g)
        v = st["exp_avg_sq"]
        if group["amsgrad"]:
            st["max_exp_avg_sq"] = np.maximum(st["max_exp_avg_sq"], v)
            v = st["max_exp_avg_sq"]
        m_hat = st["exp_avg"] / (1 - b1**t)
        v_hat = v / (1 - b2**t)
        p.data = p.data - lr * m_hat / (np.sqrt(v_hat) + group["eps"])


class AdamW(Adam):
    """Adam com weight decay **desacoplado**: θ ← θ·(1 - lr·λ) antes do passo do Adam."""

    _decoupled = True

    def __init__(
        self,
        params: ParamsLike,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
    ) -> None:
        super().__init__(params, lr, betas, eps, weight_decay, amsgrad)


class Adamax(Optimizer):
    """Variante do Adam com norma infinito: u ← max(β2·u, |g| + ε); θ ← θ - lr/(1-β1ᵗ)·m/u."""

    def __init__(
        self,
        params: ParamsLike,
        lr: float = 2e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(
            params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay)
        )

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        _check_betas(group["betas"])
        if group["eps"] < 0 or group["weight_decay"] < 0:
            raise ValueError("eps e weight_decay devem ser >= 0")

    def _update(self, p: Tensor, grad: np.ndarray, st: Dict[str, Any], group: Dict) -> None:
        b1, b2 = group["betas"]
        g = grad + group["weight_decay"] * p.data if group["weight_decay"] else grad
        if not st:
            st["step"] = 0
            st["exp_avg"] = np.zeros_like(p.data)
            st["exp_inf"] = np.zeros_like(p.data)
        st["step"] += 1
        st["exp_avg"] = b1 * st["exp_avg"] + (1 - b1) * g
        st["exp_inf"] = np.maximum(b2 * st["exp_inf"], np.abs(g) + group["eps"])
        clr = group["lr"] / (1 - b1 ** st["step"])
        p.data = p.data - clr * st["exp_avg"] / st["exp_inf"]


class NAdam(Optimizer):
    """Adam com momento de Nesterov e *momentum decay* (mesma fórmula do PyTorch)."""

    def __init__(
        self,
        params: ParamsLike,
        lr: float = 2e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum_decay: float = 4e-3,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=tuple(betas),
            eps=eps,
            weight_decay=weight_decay,
            momentum_decay=momentum_decay,
        )
        super().__init__(params, defaults)

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        _check_betas(group["betas"])
        if group["eps"] < 0 or group["weight_decay"] < 0 or group["momentum_decay"] < 0:
            raise ValueError("eps, weight_decay e momentum_decay devem ser >= 0")

    def _update(self, p: Tensor, grad: np.ndarray, st: Dict[str, Any], group: Dict) -> None:
        b1, b2 = group["betas"]
        lr, psi = group["lr"], group["momentum_decay"]
        g = grad + group["weight_decay"] * p.data if group["weight_decay"] else grad
        if not st:
            _init_moments(st, p)
            st["mu_product"] = 1.0
        st["step"] += 1
        t = st["step"]
        mu = b1 * (1.0 - 0.5 * 0.96 ** (t * psi))
        mu_next = b1 * (1.0 - 0.5 * 0.96 ** ((t + 1) * psi))
        st["mu_product"] *= mu
        mu_prod = st["mu_product"]
        st["exp_avg"] = b1 * st["exp_avg"] + (1 - b1) * g
        st["exp_avg_sq"] = b2 * st["exp_avg_sq"] + (1 - b2) * (g * g)
        denom = np.sqrt(st["exp_avg_sq"] / (1 - b2**t)) + group["eps"]
        p.data = p.data - lr * (1 - mu) / (1 - mu_prod) * g / denom
        p.data = p.data - lr * mu_next / (1 - mu_prod * mu_next) * st["exp_avg"] / denom


class RAdam(Optimizer):
    """Rectified Adam: usa SGD com momento enquanto a variância de v̂ é instável
    (ρₜ <= 5) e Adam retificado depois (mesma fórmula do PyTorch)."""

    def __init__(
        self,
        params: ParamsLike,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(
            params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay)
        )

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        _check_betas(group["betas"])
        if group["eps"] < 0 or group["weight_decay"] < 0:
            raise ValueError("eps e weight_decay devem ser >= 0")

    def _update(self, p: Tensor, grad: np.ndarray, st: Dict[str, Any], group: Dict) -> None:
        b1, b2 = group["betas"]
        g = grad + group["weight_decay"] * p.data if group["weight_decay"] else grad
        _init_moments(st, p)
        st["step"] += 1
        t = st["step"]
        st["exp_avg"] = b1 * st["exp_avg"] + (1 - b1) * g
        st["exp_avg_sq"] = b2 * st["exp_avg_sq"] + (1 - b2) * (g * g)
        bc1, bc2 = 1 - b1**t, 1 - b2**t
        m_hat = st["exp_avg"] / bc1
        rho_inf = 2.0 / (1.0 - b2) - 1.0
        rho_t = rho_inf - 2.0 * t * b2**t / bc2
        if rho_t > 5.0:
            rect = math.sqrt(
                (rho_t - 4) * (rho_t - 2) * rho_inf / ((rho_inf - 4) * (rho_inf - 2) * rho_t)
            )
            adaptive = math.sqrt(bc2) / (np.sqrt(st["exp_avg_sq"]) + group["eps"])
            p.data = p.data - group["lr"] * m_hat * rect * adaptive
        else:
            p.data = p.data - group["lr"] * m_hat
