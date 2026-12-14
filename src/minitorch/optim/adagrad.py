"""Adagrad (Duchi et al., 2011) e Lion (Chen et al., 2023)."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from minitorch.optim.optimizer import Optimizer, ParamsLike
from minitorch.tensor import Tensor


class Adagrad(Optimizer):
    """::

    lr_t = lr / (1 + (t-1)·lr_decay)
    s ← s + g²
    θ ← θ - lr_t·g / (sqrt(s) + ε)
    """

    def __init__(
        self,
        params: ParamsLike,
        lr: float = 1e-2,
        lr_decay: float = 0.0,
        weight_decay: float = 0.0,
        initial_accumulator_value: float = 0.0,
        eps: float = 1e-10,
    ) -> None:
        defaults = dict(
            lr=lr,
            lr_decay=lr_decay,
            weight_decay=weight_decay,
            initial_accumulator_value=initial_accumulator_value,
            eps=eps,
        )
        super().__init__(params, defaults)

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        keys = ("lr_decay", "weight_decay", "initial_accumulator_value", "eps")
        if any(group[k] < 0 for k in keys):
            raise ValueError(
                "lr_decay, weight_decay, initial_accumulator_value e eps devem ser >= 0"
            )

    def _update(self, p: Tensor, grad: np.ndarray, st: Dict[str, Any], group: Dict) -> None:
        g = grad + group["weight_decay"] * p.data if group["weight_decay"] else grad
        if not st:
            st["step"] = 0
            st["sum"] = np.full_like(p.data, group["initial_accumulator_value"])
        st["step"] += 1
        clr = group["lr"] / (1 + (st["step"] - 1) * group["lr_decay"])
        st["sum"] = st["sum"] + g * g
        p.data = p.data - clr * g / (np.sqrt(st["sum"]) + group["eps"])


class Lion(Optimizer):
    """EvoLved Sign Momentum (descoberto por busca simbólica)::

        θ ← θ·(1 - lr·λ) - lr·sign(β1·m + (1-β1)·g)
        m ← β2·m + (1-β2)·g

    Atualizações de magnitude fixa: use lr ~3-10x menor que o do AdamW.
    """

    def __init__(
        self,
        params: ParamsLike,
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, dict(lr=lr, betas=tuple(betas), weight_decay=weight_decay))

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        b1, b2 = group["betas"]
        if not (0.0 <= b1 < 1.0 and 0.0 <= b2 < 1.0):
            raise ValueError(f"betas devem estar em [0, 1); recebeu {group['betas']}")
        if group["weight_decay"] < 0:
            raise ValueError("weight_decay deve ser >= 0")

    def _update(self, p: Tensor, grad: np.ndarray, st: Dict[str, Any], group: Dict) -> None:
        b1, b2 = group["betas"]
        lr, wd = group["lr"], group["weight_decay"]
        if not st:
            st["exp_avg"] = np.zeros_like(p.data)
        update = np.sign(b1 * st["exp_avg"] + (1 - b1) * grad)
        if wd:
            p.data = p.data * (1.0 - lr * wd)
        p.data = p.data - lr * update
        st["exp_avg"] = b2 * st["exp_avg"] + (1 - b2) * grad
