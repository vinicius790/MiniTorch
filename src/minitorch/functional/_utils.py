"""Utilitários internos compartilhados pelos módulos de ``minitorch.functional``."""

from __future__ import annotations

from typing import Any, Sequence, Tuple, Union

import numpy as np

from minitorch.tensor import Tensor, _to_int_array

_REDUCTIONS = ("mean", "sum", "none")

IntPair = Union[int, Tuple[int, int], Sequence[int]]


def _check_reduction(reduction: str) -> None:
    if reduction not in _REDUCTIONS:
        raise ValueError(f"reduction deve ser um de {_REDUCTIONS}; recebeu {reduction!r}")


def _reduce(loss: Tensor, reduction: str) -> Tensor:
    _check_reduction(reduction)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def _reduce_array(per: np.ndarray, reduction: str) -> np.ndarray:
    if reduction == "mean":
        return np.asarray(per.mean())
    if reduction == "sum":
        return np.asarray(per.sum())
    return per


def _grad_scale(grad: np.ndarray, reduction: str, n: int) -> np.ndarray:
    """Gradiente de entrada de uma redução: escalar/n (mean), escalar (sum) ou por item."""
    if reduction == "mean":
        return grad / n
    return grad


def _int_targets(targets: Any) -> np.ndarray:
    """Converte índices/rótulos para ``int64``, recusando valores não inteiros.

    ``astype`` truncaria em silêncio (``0.7`` viraria ``0``), produzindo resultados
    errados sem aviso; por isso valores não inteiros ou não finitos são erro.
    """
    arr = targets.data if isinstance(targets, Tensor) else np.asarray(targets)
    return _to_int_array(arr)


def _pair(value: IntPair, name: str = "valor") -> Tuple[int, int]:
    """``3`` → ``(3, 3)``; ``(2, 3)`` → ``(2, 3)``."""
    if isinstance(value, (int, np.integer)):
        return int(value), int(value)
    vals = tuple(value)
    if len(vals) != 2:
        raise ValueError(f"{name} deve ser um int ou um par; recebeu {value!r}")
    out = []
    for v in vals:
        # valor fracionário seria truncado em silêncio (2.7 -> 2): é erro
        if (
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, (int, float, np.integer, np.floating))
            or (isinstance(v, (float, np.floating)) and not float(v).is_integer())
        ):
            raise ValueError(f"{name} deve conter inteiros; recebeu {value!r}")
        out.append(int(v))
    return out[0], out[1]
