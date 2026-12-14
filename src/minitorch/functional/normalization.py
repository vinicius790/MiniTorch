"""Normalizações: batch, layer, group e instance norm."""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np

from minitorch.tensor import Tensor

__all__ = ["batch_norm", "layer_norm", "group_norm", "instance_norm"]


def _affine(out: Tensor, weight: Optional[Tensor], bias: Optional[Tensor], c: int) -> Tensor:
    shape = (1, c) + (1,) * (out.ndim - 2)
    if weight is not None:
        out = out * weight.reshape(shape)
    if bias is not None:
        out = out + bias.reshape(shape)
    return out


def batch_norm(
    x: Tensor,
    running_mean: Optional[np.ndarray],
    running_var: Optional[np.ndarray],
    weight: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    """Batch normalization sobre o eixo de canais (eixo 1).

    Em treino usa as estatísticas do lote e atualiza ``running_mean``/``running_var``
    **in-place** (variância amostral, como no PyTorch); em avaliação usa as médias móveis.
    """
    if x.ndim < 2:
        raise ValueError(f"batch_norm espera (N, C, ...); recebeu shape={x.shape}")
    c = x.shape[1]
    axes = (0,) + tuple(range(2, x.ndim))
    shape = (1, c) + (1,) * (x.ndim - 2)
    if training:
        n = x.data.size // c
        if n <= 1:
            raise ValueError("batch_norm em treino precisa de mais de 1 valor por canal")
        mean = x.mean(axis=axes, keepdims=True)
        d = x - mean
        var = (d * d).mean(axis=axes, keepdims=True)
        if running_mean is not None:
            running_mean *= 1.0 - momentum
            running_mean += momentum * mean.data.reshape(-1)
        if running_var is not None:
            running_var *= 1.0 - momentum
            running_var += momentum * var.data.reshape(-1) * (n / (n - 1))
        out = d / (var + eps).sqrt()
    else:
        if running_mean is None or running_var is None:
            raise ValueError("batch_norm em avaliação exige running_mean e running_var")
        mean = Tensor(running_mean.reshape(shape), dtype=x.data.dtype)
        var = Tensor(running_var.reshape(shape), dtype=x.data.dtype)
        out = (x - mean) / (var + eps).sqrt()
    return _affine(out, weight, bias, c)


def layer_norm(
    x: Tensor,
    normalized_shape: Union[int, Sequence[int]],
    weight: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    eps: float = 1e-5,
) -> Tensor:
    """Layer normalization sobre as últimas dimensões (``normalized_shape``)."""
    ns = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    if tuple(x.shape[x.ndim - len(ns) :]) != ns:
        raise ValueError(f"layer_norm: shape final {x.shape} não termina em {ns}")
    axes = tuple(range(x.ndim - len(ns), x.ndim))
    mean = x.mean(axis=axes, keepdims=True)
    d = x - mean
    var = (d * d).mean(axis=axes, keepdims=True)
    out = d / (var + eps).sqrt()
    if weight is not None:
        out = out * weight
    if bias is not None:
        out = out + bias
    return out


def rms_norm(
    x: Tensor,
    normalized_shape: Union[int, Sequence[int]],
    weight: Optional[Tensor] = None,
    eps: float = 1e-6,
) -> Tensor:
    """RMSNorm (Zhang & Sennrich, 2019): ``x / sqrt(mean(x²) + eps) · weight``.

    Como a LayerNorm, mas sem centralizar nem bias — mais barata e usada nos LLMs
    modernos (LLaMA, Mistral, Gemma...).
    """
    ns = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    if tuple(x.shape[x.ndim - len(ns) :]) != ns:
        raise ValueError(f"rms_norm: shape final {x.shape} não termina em {ns}")
    axes = tuple(range(x.ndim - len(ns), x.ndim))
    out = x / ((x * x).mean(axis=axes, keepdims=True) + eps).sqrt()
    return out * weight if weight is not None else out


def group_norm(
    x: Tensor,
    num_groups: int,
    weight: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    eps: float = 1e-5,
) -> Tensor:
    """Group normalization (Wu & He, 2018): normaliza grupos de canais por amostra.

    Independe do tamanho do lote (funciona com batch 1). ``num_groups = C`` é a
    instance norm; ``num_groups = 1`` normaliza todos os canais juntos.
    """
    if x.ndim < 2:
        raise ValueError(f"group_norm espera (N, C, ...); recebeu shape={x.shape}")
    n, c = x.shape[0], x.shape[1]
    if num_groups < 1 or c % num_groups:
        raise ValueError(f"num_groups ({num_groups}) deve dividir o número de canais ({c})")
    xr = x.reshape(n, num_groups, -1)
    mean = xr.mean(axis=2, keepdims=True)
    d = xr - mean
    var = (d * d).mean(axis=2, keepdims=True)
    out = (d / (var + eps).sqrt()).reshape(x.shape)
    return _affine(out, weight, bias, c)


def instance_norm(
    x: Tensor,
    weight: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    eps: float = 1e-5,
) -> Tensor:
    """Instance normalization (Ulyanov et al., 2016): cada canal de cada amostra."""
    return group_norm(x, x.shape[1], weight, bias, eps)
