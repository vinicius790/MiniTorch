"""Gradiente descendente estocástico com momentum (clássico ou Nesterov)."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from minitorch.optim.optimizer import Optimizer, ParamsLike
from minitorch.tensor import Tensor


class SGD(Optimizer):
    """SGD com momentum opcional, dampening, Nesterov e weight decay (L2).

    Mesma regra do PyTorch::

        g ← ∇θ + λθ
        b ← g (1º passo) | μ·b + (1 - dampening)·g
        d ← g + μ·b (Nesterov) | b (clássico)
        θ ← θ - lr·d
    """

    def __init__(
        self,
        params: ParamsLike,
        lr: float = 0.01,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )
        super().__init__(params, defaults)

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        for name in ("momentum", "dampening", "weight_decay"):
            value = group[name]
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.number))
            ):
                raise TypeError(f"{name} deve ser numérico")
        if group["momentum"] < 0 or group["weight_decay"] < 0:
            raise ValueError("momentum e weight_decay devem ser >= 0")
        if not 0.0 <= group["dampening"] <= 1.0:
            raise ValueError("dampening deve estar em [0, 1]")
        if not isinstance(group["nesterov"], (bool, np.bool_)):
            raise TypeError("nesterov deve ser bool")
        if group["nesterov"] and (group["momentum"] <= 0 or group["dampening"] != 0):
            raise ValueError("Nesterov exige momentum > 0 e dampening = 0")

    def _update(self, p: Tensor, grad: np.ndarray, st: Dict[str, Any], group: Dict) -> None:
        g = grad
        if group["weight_decay"]:
            g = g + group["weight_decay"] * p.data
        mom = group["momentum"]
        if mom:
            buf = st.get("momentum_buffer")
            buf = g.copy() if buf is None else mom * buf + (1.0 - group["dampening"]) * g
            st["momentum_buffer"] = buf
            g = g + mom * buf if group["nesterov"] else buf
        p.data = p.data - group["lr"] * g
