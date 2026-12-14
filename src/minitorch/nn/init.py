"""Inicializações de pesos (estilo ``torch.nn.init``).

Todas modificam ``tensor.data`` **in-place** (o objeto e o dtype são mantidos),
devolvem o próprio tensor e aceitam ``rng`` para reprodutibilidade.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from minitorch.tensor import Tensor, get_rng

__all__ = [
    "calculate_gain",
    "uniform_",
    "normal_",
    "constant_",
    "zeros_",
    "ones_",
    "eye_",
    "xavier_uniform_",
    "xavier_normal_",
    "kaiming_uniform_",
    "kaiming_normal_",
    "orthogonal_",
]


def _rng(rng: Optional[np.random.Generator]) -> np.random.Generator:
    return rng if rng is not None else get_rng()


def _fill(tensor: Tensor, values: np.ndarray) -> Tensor:
    tensor.data[...] = values
    return tensor


def calculate_gain(nonlinearity: str, param: Optional[float] = None) -> float:
    """Ganho recomendado para cada não-linearidade (mesmos valores do PyTorch)."""
    linear_like = ("linear", "conv1d", "conv2d", "conv3d", "sigmoid", "identity")
    if nonlinearity in linear_like:
        return 1.0
    if nonlinearity == "tanh":
        return 5.0 / 3.0
    if nonlinearity == "relu":
        return math.sqrt(2.0)
    if nonlinearity == "leaky_relu":
        slope = 0.01 if param is None else float(param)
        return math.sqrt(2.0 / (1.0 + slope * slope))
    if nonlinearity == "selu":
        return 3.0 / 4.0
    raise ValueError(f"não-linearidade desconhecida: {nonlinearity!r}")


def _calculate_fan_in_and_fan_out(tensor: Tensor) -> Tuple[int, int]:
    if tensor.ndim < 2:
        raise ValueError("fan_in/fan_out exigem um tensor com pelo menos 2 dimensões")
    receptive = int(np.prod(tensor.shape[2:])) if tensor.ndim > 2 else 1
    return tensor.shape[1] * receptive, tensor.shape[0] * receptive


def uniform_(
    tensor: Tensor, a: float = 0.0, b: float = 1.0, rng: Optional[np.random.Generator] = None
) -> Tensor:
    """Preenche com U(a, b) no lugar."""
    return _fill(tensor, _rng(rng).uniform(a, b, size=tensor.shape))


def normal_(
    tensor: Tensor, mean: float = 0.0, std: float = 1.0, rng: Optional[np.random.Generator] = None
) -> Tensor:
    """Preenche com N(mean, std²) no lugar."""
    return _fill(tensor, _rng(rng).normal(mean, std, size=tensor.shape))


def constant_(tensor: Tensor, val: float) -> Tensor:
    """Preenche com um valor constante."""
    return _fill(tensor, np.full(tensor.shape, val))


def zeros_(tensor: Tensor) -> Tensor:
    """Preenche com zeros."""
    return constant_(tensor, 0.0)


def ones_(tensor: Tensor) -> Tensor:
    """Preenche com uns."""
    return constant_(tensor, 1.0)


def eye_(tensor: Tensor) -> Tensor:
    """Preenche uma matriz 2-D com a identidade."""
    if tensor.ndim != 2:
        raise ValueError("eye_ exige um tensor 2D")
    return _fill(tensor, np.eye(*tensor.shape))


def xavier_uniform_(
    tensor: Tensor, gain: float = 1.0, rng: Optional[np.random.Generator] = None
) -> Tensor:
    """U(-a, a) com a = gain·sqrt(6 / (fan_in + fan_out)) (Glorot & Bengio, 2010)."""
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    a = gain * math.sqrt(6.0 / (fan_in + fan_out))
    return uniform_(tensor, -a, a, rng)


def xavier_normal_(
    tensor: Tensor, gain: float = 1.0, rng: Optional[np.random.Generator] = None
) -> Tensor:
    """Glorot normal: N(0, gain² · 2/(fan_in + fan_out))."""
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    std = gain * math.sqrt(2.0 / (fan_in + fan_out))
    return normal_(tensor, 0.0, std, rng)


def _kaiming_std(tensor: Tensor, a: float, mode: str, nonlinearity: str) -> float:
    if mode not in ("fan_in", "fan_out"):
        raise ValueError(f"mode deve ser 'fan_in' ou 'fan_out'; recebeu {mode!r}")
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    fan = fan_in if mode == "fan_in" else fan_out
    return calculate_gain(nonlinearity, a) / math.sqrt(fan)


def kaiming_uniform_(
    tensor: Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    rng: Optional[np.random.Generator] = None,
) -> Tensor:
    """He et al. (2015), uniforme: U(-b, b) com b = sqrt(3)·gain/sqrt(fan)."""
    bound = math.sqrt(3.0) * _kaiming_std(tensor, a, mode, nonlinearity)
    return uniform_(tensor, -bound, bound, rng)


def kaiming_normal_(
    tensor: Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    rng: Optional[np.random.Generator] = None,
) -> Tensor:
    """He et al. (2015), normal: N(0, gain²/fan)."""
    return normal_(tensor, 0.0, _kaiming_std(tensor, a, mode, nonlinearity), rng)


def orthogonal_(
    tensor: Tensor, gain: float = 1.0, rng: Optional[np.random.Generator] = None
) -> Tensor:
    """Matriz (semi-)ortogonal via QR de uma matriz gaussiana (Saxe et al., 2013)."""
    if tensor.ndim < 2:
        raise ValueError("orthogonal_ exige um tensor com pelo menos 2 dimensões")
    rows = tensor.shape[0]
    cols = int(np.prod(tensor.shape[1:]))
    flat = _rng(rng).standard_normal((rows, cols))
    if rows < cols:
        flat = flat.T
    q, r = np.linalg.qr(flat)
    q *= np.sign(np.diag(r))  # torna a decomposição única
    if rows < cols:
        q = q.T
    return _fill(tensor, gain * q.reshape(tensor.shape))
