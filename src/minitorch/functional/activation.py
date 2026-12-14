"""Funções de ativação diferenciáveis."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from minitorch.tensor import Function, Tensor, _sigmoid, _wrap, get_rng

__all__ = [
    "relu",
    "relu6",
    "leaky_relu",
    "prelu",
    "elu",
    "selu",
    "gelu",
    "silu",
    "mish",
    "sigmoid",
    "hardsigmoid",
    "hardswish",
    "hardtanh",
    "tanh",
    "softsign",
    "softplus",
    "logsigmoid",
    "glu",
    "softmax",
    "log_softmax",
]


def relu(x: Tensor) -> Tensor:
    """ReLU: ``max(x, 0)``."""
    return x.relu()


def sigmoid(x: Tensor) -> Tensor:
    """Sigmoide logística ``1 / (1 + exp(−x))`` (estável numericamente)."""
    return x.sigmoid()


def tanh(x: Tensor) -> Tensor:
    """Tangente hiperbólica."""
    return x.tanh()


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Softmax ao longo de ``axis`` (com subtração do máximo, estável)."""
    return x.softmax(axis=axis)


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Log-softmax ao longo de ``axis`` (mais estável que ``log(softmax)``)."""
    return x.log_softmax(axis=axis)


def silu(x: Tensor) -> Tensor:
    """SiLU / Swish: x · sigmoid(x)."""
    return x * x.sigmoid()


def hardtanh(x: Tensor, min_val: float = -1.0, max_val: float = 1.0) -> Tensor:
    """Satura em [min_val, max_val]."""
    if min_val >= max_val:
        raise ValueError("hardtanh exige min_val < max_val")
    return x.clamp(min_val, max_val)


def relu6(x: Tensor) -> Tensor:
    """min(max(x, 0), 6)."""
    return x.clamp(0.0, 6.0)


def hardsigmoid(x: Tensor) -> Tensor:
    """Aproximação linear por partes da sigmoide: relu6(x + 3) / 6."""
    return (x + 3.0).clamp(0.0, 6.0) / 6.0


def hardswish(x: Tensor) -> Tensor:
    """x · relu6(x + 3) / 6 (MobileNetV3)."""
    return x * hardsigmoid(x)


def softsign(x: Tensor) -> Tensor:
    """x / (1 + |x|)."""
    return x / (x.abs() + 1.0)


def mish(x: Tensor) -> Tensor:
    """x · tanh(softplus(x)) (Misra, 2019)."""
    return x * softplus(x).tanh()


def logsigmoid(x: Tensor) -> Tensor:
    """log(sigmoid(x)) = -softplus(-x), estável."""
    return -softplus(-x)


def glu(x: Tensor, axis: int = -1) -> Tensor:
    """Gated Linear Unit: divide ``x`` ao meio em (a, b) e devolve a · sigmoid(b)."""
    if x.shape[axis] % 2:
        raise ValueError(f"glu: a dimensão {axis} precisa ser par; recebeu {x.shape[axis]}")
    a, b = x.chunk(2, axis=axis)
    return a * b.sigmoid()


class LeakyReLU(Function):
    @classmethod
    def apply(cls, a: Tensor, slope: float) -> Tensor:
        ctx = cls(a)
        pos = a.data > 0
        ctx.save_for_backward(pos, slope)
        return _wrap(np.where(pos, a.data, slope * a.data), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        pos, slope = self.saved
        return (grad * np.where(pos, 1.0, slope).astype(grad.dtype),)


def leaky_relu(x: Tensor, negative_slope: float = 0.01) -> Tensor:
    """Leaky ReLU: ``x`` se ``x > 0``, senão ``negative_slope · x``."""
    return LeakyReLU.apply(x, float(negative_slope))


def prelu(x: Tensor, weight: Tensor) -> Tensor:
    """LeakyReLU com inclinação **aprendível** ``weight`` (escalar ou um por canal, eixo 1)."""
    w = weight
    if weight.ndim == 1 and weight.shape[0] > 1:
        if x.ndim < 2 or x.shape[1] != weight.shape[0]:
            raise ValueError(f"prelu: {weight.shape[0]} inclinações para {x.shape} canais")
        w = weight.reshape((1, -1) + (1,) * (x.ndim - 2))
    return x.relu() - (-x).relu() * w


class ELU(Function):
    @classmethod
    def apply(cls, a: Tensor, alpha: float) -> Tensor:
        ctx = cls(a)
        x = a.data
        pos = x > 0
        out = np.where(pos, x, alpha * np.expm1(np.minimum(x, 0.0)))
        ctx.save_for_backward(pos, out, alpha)
        return _wrap(out, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        pos, out, alpha = self.saved
        # para x <= 0: d/dx α(eˣ - 1) = αeˣ = saída + α
        return (grad * np.where(pos, 1.0, out + alpha),)


def elu(x: Tensor, alpha: float = 1.0) -> Tensor:
    """ELU: ``x`` se ``x > 0``, senão ``alpha · (exp(x) − 1)``."""
    return ELU.apply(x, float(alpha))


_SELU_ALPHA = 1.6732632423543772
_SELU_SCALE = 1.0507009873554805


def selu(x: Tensor) -> Tensor:
    """SELU (Klambauer et al., 2017): scale · ELU(x, α), autonormalizante."""
    return elu(x, _SELU_ALPHA) * _SELU_SCALE


class Softplus(Function):
    @classmethod
    def apply(cls, a: Tensor, beta: float) -> Tensor:
        ctx = cls(a)
        x = a.data
        ctx.save_for_backward(x, beta)
        return _wrap(np.logaddexp(0.0, beta * x) / beta, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        x, beta = self.saved
        return (grad * _sigmoid(beta * x),)


def softplus(x: Tensor, beta: float = 1.0) -> Tensor:
    """log(1 + exp(βx)) / β, estável para |x| grande."""
    if beta <= 0:
        raise ValueError(f"beta deve ser > 0; recebeu {beta}")
    return Softplus.apply(x, float(beta))


# erf de Abramowitz & Stegun 7.1.26 (erro absoluto < 1.5e-7): NumPy não tem erf
_AS_P = 0.3275911
_AS_A = (0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _erf(x: np.ndarray) -> np.ndarray:
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + _AS_P * ax)
    a1, a2, a3, a4, a5 = _AS_A
    poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t
    return sign * (1.0 - poly * np.exp(-ax * ax))


class GELU(Function):
    @classmethod
    def apply(cls, a: Tensor, approximate: str) -> Tensor:
        ctx = cls(a)
        x = a.data
        if approximate == "tanh":
            t = np.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x**3))
            ctx.save_for_backward(x, t, approximate)
            out = 0.5 * x * (1.0 + t)
        else:
            cdf = 0.5 * (1.0 + _erf(x * _INV_SQRT_2))
            ctx.save_for_backward(x, cdf, approximate)
            out = x * cdf
        return _wrap(out, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        x, aux, approximate = self.saved
        if approximate == "tanh":
            t = aux
            du = _SQRT_2_OVER_PI * (1.0 + 3 * 0.044715 * x * x)
            d = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du
        else:
            pdf = np.exp(-0.5 * x * x) * _INV_SQRT_2PI
            d = aux + x * pdf
        return (grad * d,)


def gelu(x: Tensor, approximate: str = "none") -> Tensor:
    """GELU exata (x·Φ(x), erf aproximada com erro < 1.5e-7) ou ``approximate='tanh'``."""
    if approximate not in ("none", "tanh"):
        raise ValueError(f"approximate deve ser 'none' ou 'tanh'; recebeu {approximate!r}")
    return GELU.apply(x, approximate)


def gumbel_softmax(
    logits: Tensor,
    tau: float = 1.0,
    hard: bool = False,
    axis: int = -1,
    rng: Optional[np.random.Generator] = None,
) -> Tensor:
    """Amostra relaxada de uma categórica (Jang et al., 2017; Maddison et al., 2017).

    ``softmax((logits + g) / tau)`` com ``g ~ Gumbel(0, 1)``: diferenciável em
    relação aos logits; ``tau → 0`` aproxima amostras one-hot. Com ``hard=True``
    devolve one-hot no forward e usa o gradiente da versão suave
    (*straight-through*).
    """
    if tau <= 0:
        raise ValueError(f"tau deve ser > 0; recebeu {tau}")
    g = (rng if rng is not None else get_rng()).gumbel(0.0, 1.0, logits.shape)
    y = ((logits + Tensor(g, dtype=logits.data.dtype)) / tau).softmax(axis=axis)
    if not hard:
        return y
    idx = np.argmax(y.data, axis=axis)
    one_hot = np.zeros_like(y.data)
    np.put_along_axis(one_hot, np.expand_dims(idx, axis), 1.0, axis=axis)
    return y - y.detach() + Tensor(one_hot, dtype=y.data.dtype)
