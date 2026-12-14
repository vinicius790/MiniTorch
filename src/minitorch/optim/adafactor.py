"""Adafactor: otimizador adaptativo com estado fatorado para matrizes e tensores."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from minitorch.optim.optimizer import Optimizer, ParamsLike
from minitorch.tensor import Tensor

__all__ = ["Adafactor"]


class Adafactor(Optimizer):
    """Otimizador adaptativo com custo de memória sublinear para parâmetros matriciais.

    Em parâmetros com pelo menos duas dimensões, aproxima o segundo momento por
    estatísticas por linha e coluna, evitando armazenar uma matriz adicional do
    mesmo tamanho do parâmetro. Vetores/escalares usam o estado não fatorado.

    A implementação oferece taxa de aprendizado fixa por padrão; ``relative_step``
    ativa a escala temporal ``min(lr, 1/sqrt(step))``. ``scale_parameter`` ajusta
    a taxa pela RMS do parâmetro. Weight decay é desacoplado.
    """

    def __init__(
        self,
        params: ParamsLike,
        lr: float = 1e-2,
        eps: Tuple[float, float] = (1e-30, 1e-3),
        clip_threshold: float = 1.0,
        decay_rate: float = -0.8,
        beta1: Optional[float] = None,
        weight_decay: float = 0.0,
        scale_parameter: bool = True,
        relative_step: bool = False,
        warmup_init: bool = False,
        min_dim_size_to_factor: int = 2,
    ) -> None:
        defaults = dict(
            lr=lr,
            eps=tuple(eps),
            clip_threshold=clip_threshold,
            decay_rate=decay_rate,
            beta1=beta1,
            weight_decay=weight_decay,
            scale_parameter=scale_parameter,
            relative_step=relative_step,
            warmup_init=warmup_init,
            min_dim_size_to_factor=min_dim_size_to_factor,
        )
        super().__init__(params, defaults)

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        eps = group["eps"]
        if not isinstance(eps, (tuple, list)) or len(eps) != 2:
            raise ValueError("eps deve conter dois valores finitos positivos")
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.number))
            or not np.isfinite(float(value))
            or value <= 0
            for value in eps
        ):
            raise ValueError("eps deve conter dois valores finitos positivos")
        for name, lower_ok in (("clip_threshold", lambda value: value > 0),
                               ("decay_rate", lambda value: value < 0),
                               ("weight_decay", lambda value: value >= 0)):
            value = group[name]
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.number))
            ):
                raise TypeError(f"{name} deve ser numérico")
            if not np.isfinite(float(value)) or not lower_ok(float(value)):
                relation = "> 0" if name == "clip_threshold" else (
                    "< 0" if name == "decay_rate" else ">= 0"
                )
                raise ValueError(f"{name} deve ser finito e {relation}")
        beta1 = group["beta1"]
        if beta1 is not None:
            if (
                isinstance(beta1, (bool, np.bool_))
                or not isinstance(beta1, (int, float, np.number))
            ):
                raise TypeError("beta1 deve ser numérico ou None")
            if not np.isfinite(float(beta1)) or not 0.0 <= beta1 < 1.0:
                raise ValueError("beta1 deve estar em [0, 1) ou ser None")
        threshold = group["min_dim_size_to_factor"]
        if (
            isinstance(threshold, (bool, np.bool_))
            or not isinstance(threshold, (int, np.integer))
            or threshold < 1
        ):
            raise ValueError("min_dim_size_to_factor deve ser um inteiro >= 1")
        for name in ("scale_parameter", "relative_step", "warmup_init"):
            if not isinstance(group[name], (bool, np.bool_)):
                raise TypeError(f"{name} deve ser bool")

    @staticmethod
    def _is_factored(p: Tensor, group: Dict[str, Any]) -> bool:
        threshold = group["min_dim_size_to_factor"]
        return p.ndim >= 2 and p.shape[-1] >= threshold and p.shape[-2] >= threshold

    @staticmethod
    def _learning_rate(p: Tensor, step: int, group: Dict[str, Any]) -> float:
        lr = float(group["lr"])
        if group["relative_step"]:
            relative = step ** -0.5
            if group["warmup_init"]:
                relative = min(relative, step * 1e-6)
            lr = min(lr, relative)
        if group["scale_parameter"]:
            rms = float(np.sqrt(np.mean(np.square(p.data))))
            lr *= max(float(group["eps"][1]), rms)
        return lr

    def _update(self, p: Tensor, grad: np.ndarray, state: Dict[str, Any], group: Dict) -> None:
        if not np.all(np.isfinite(grad)):
            raise FloatingPointError("Adafactor recebeu gradiente NaN ou infinito")
        step = int(state.get("step", 0)) + 1
        beta2 = 1.0 - step ** float(group["decay_rate"])
        grad_sq = np.square(grad) + float(group["eps"][0])
        if self._is_factored(p, group):
            row_shape = p.data.shape[:-1] + (1,)
            col_shape = p.data.shape[:-2] + (1, p.data.shape[-1])
            if "exp_avg_sq_row" not in state:
                state["exp_avg_sq_row"] = np.zeros(row_shape, dtype=p.data.dtype)
                state["exp_avg_sq_col"] = np.zeros(col_shape, dtype=p.data.dtype)
            row = state["exp_avg_sq_row"]
            col = state["exp_avg_sq_col"]
            row_mean = np.mean(grad_sq, axis=-1, keepdims=True)
            col_mean = np.mean(grad_sq, axis=-2, keepdims=True)
            row *= beta2
            row += (1.0 - beta2) * row_mean
            col *= beta2
            col += (1.0 - beta2) * col_mean
            row_factor = np.power(
                row / np.maximum(np.mean(row, axis=-2, keepdims=True), 1e-30), -0.5
            )
            col_factor = np.power(np.maximum(col, 1e-30), -0.5)
            update = grad * row_factor * col_factor
        else:
            if "exp_avg_sq" not in state:
                state["exp_avg_sq"] = np.zeros_like(p.data)
            state["exp_avg_sq"] *= beta2
            state["exp_avg_sq"] += (1.0 - beta2) * grad_sq
            update = grad * np.power(np.maximum(state["exp_avg_sq"], 1e-30), -0.5)
        update_rms = float(np.sqrt(np.mean(np.square(update))))
        update /= max(1.0, update_rms / float(group["clip_threshold"]))
        if group["beta1"] is not None:
            if "exp_avg" not in state:
                state["exp_avg"] = np.zeros_like(p.data)
            beta1 = float(group["beta1"])
            state["exp_avg"] *= beta1
            state["exp_avg"] += (1.0 - beta1) * update
            update = state["exp_avg"]
        lr = self._learning_rate(p, step, group)
        if group["weight_decay"]:
            p.data *= 1.0 - lr * float(group["weight_decay"])
        p.data -= lr * update
        state["step"] = step

    def _validate_state_array(self, parameter: Tensor, name: str, array: np.ndarray) -> None:
        if name == "exp_avg_sq_row":
            expected = parameter.data.shape[:-1] + (1,)
        elif name == "exp_avg_sq_col":
            expected = parameter.data.shape[:-2] + (1, parameter.data.shape[-1])
        elif name == "exp_avg_sq" or name == "exp_avg":
            expected = parameter.data.shape
        else:
            expected = None
        if expected is not None and array.shape != expected:
            raise ValueError(
                f"estado Adafactor {name}: shape {array.shape} incompatível; esperado {expected}"
            )
        if expected is None and array.ndim and array.shape != parameter.data.shape:
            raise ValueError(f"estado Adafactor {name} tem shape incompatível: {array.shape}")
