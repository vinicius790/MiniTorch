"""Rprop: retropropagação resiliente (Riedmiller & Braun, 1993).

Usa só o **sinal** do gradiente. Cada peso tem seu próprio passo, que cresce
(×η₊) enquanto o sinal se mantém e encolhe (×η₋) quando ele troca — sinal de
que o mínimo foi ultrapassado. Indicado para treino com lote inteiro.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from minitorch.optim.optimizer import Optimizer, ParamsLike
from minitorch.tensor import Tensor

__all__ = ["Rprop"]


class Rprop(Optimizer):
    """Rprop (variante "Rprop−" do PyTorch: após troca de sinal o peso não se move)."""

    def __init__(
        self,
        params: ParamsLike,
        lr: float = 0.01,
        etas: Tuple[float, float] = (0.5, 1.2),
        step_sizes: Tuple[float, float] = (1e-6, 50.0),
    ) -> None:
        super().__init__(params, dict(lr=lr, etas=tuple(etas), step_sizes=tuple(step_sizes)))

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        eta_minus, eta_plus = group["etas"]
        if not 0.0 < eta_minus < 1.0 < eta_plus:
            raise ValueError(f"etas inválidos: {group['etas']} (exige 0 < η₋ < 1 < η₊)")
        lo, hi = group["step_sizes"]
        if not 0.0 <= lo <= hi:
            raise ValueError(f"step_sizes inválidos: {group['step_sizes']}")

    def _update(self, p: Tensor, grad: np.ndarray, st: Dict[str, Any], group: Dict) -> None:
        eta_minus, eta_plus = group["etas"]
        lo, hi = group["step_sizes"]
        if "step_size" not in st:
            st["prev"] = np.zeros_like(p.data)
            st["step_size"] = np.full_like(p.data, group["lr"])
        sign = np.sign(grad * st["prev"])
        step = st["step_size"]
        step = np.where(sign > 0, np.minimum(step * eta_plus, hi), step)
        step = np.where(sign < 0, np.maximum(step * eta_minus, lo), step)
        g = np.where(sign < 0, 0.0, grad)
        p.data = p.data - np.sign(g) * step
        st["prev"] = g
        st["step_size"] = step
