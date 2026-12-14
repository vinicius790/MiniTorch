"""Álgebra linear diferenciável (traço, solve, inversa, logdet, potência)."""
from __future__ import annotations

from typing import Tuple

import numpy as np

from minitorch.autograd import Function
from minitorch.tensor import Tensor, _wrap

__all__ = ["trace", "solve", "inv", "logdet", "matrix_power"]


def _square(a: Tensor, nome: str = "a") -> None:
    if a.data.ndim != 2 or a.data.shape[0] != a.data.shape[1]:
        raise ValueError(f"{nome} deve ser uma matriz quadrada 2D, recebeu {a.data.shape}")


class _Trace(Function):
    """Traço de uma matriz quadrada."""

    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        _square(a)
        ctx = cls(a)
        ctx.save_for_backward(a.data.shape[0])
        return _wrap(np.trace(a.data), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (n,) = self.saved
        return (grad * np.eye(n),)


class _Solve(Function):
    """Resolve A x = b."""

    @classmethod
    def apply(cls, a: Tensor, b: Tensor) -> Tensor:
        _square(a)
        if b.data.ndim not in (1, 2) or b.data.shape[0] != a.data.shape[0]:
            raise ValueError("b incompatível com a")
        x = np.linalg.solve(a.data, b.data)
        ctx = cls(a, b)
        ctx.save_for_backward(a.data, x)
        return _wrap(x, ctx, (a, b))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a, x = self.saved
        gb = np.linalg.solve(a.T, grad)
        x2 = x[:, None] if x.ndim == 1 else x
        gb2 = gb[:, None] if gb.ndim == 1 else gb
        return -gb2 @ x2.T, gb


class _Inv(Function):
    """Inversa de matriz."""

    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        _square(a)
        y = np.linalg.inv(a.data)
        ctx = cls(a)
        ctx.save_for_backward(y)
        return _wrap(y, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (y,) = self.saved
        return (-y.T @ grad @ y.T,)


class _Logdet(Function):
    """log|det A|."""

    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        _square(a)
        _, ld = np.linalg.slogdet(a.data)
        ctx = cls(a)
        ctx.save_for_backward(a.data)
        return _wrap(ld, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (a,) = self.saved
        return (grad * np.linalg.inv(a).T,)


def trace(a: Tensor) -> Tensor:
    """Traço de ``a`` (matriz quadrada)."""
    return _Trace.apply(a)


def solve(a: Tensor, b: Tensor) -> Tensor:
    """Resolve ``a @ x = b`` (``b`` vetor ou matriz)."""
    return _Solve.apply(a, b)


def inv(a: Tensor) -> Tensor:
    """Inversa da matriz quadrada ``a``."""
    return _Inv.apply(a)


def logdet(a: Tensor) -> Tensor:
    """Logaritmo do módulo do determinante de ``a``."""
    return _Logdet.apply(a)


def matrix_power(a: Tensor, n: int) -> Tensor:
    """``a`` elevada ao inteiro ``n >= 0`` por multiplicações matriciais."""
    _square(a)
    if n < 0:
        raise ValueError("n deve ser >= 0")
    if n == 0:
        return Tensor(np.eye(a.data.shape[0], dtype=a.data.dtype))
    r = a
    for _ in range(n - 1):
        r = r @ a
    return r
