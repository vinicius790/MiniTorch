"""Camadas de normalização: ``BatchNorm1d``, ``BatchNorm2d`` e ``LayerNorm``."""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np

from minitorch import functional as F
from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.tensor import Tensor, get_default_dtype


class _BatchNorm(Module):
    _expected_ndims: tuple = ()

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        if num_features < 1:
            raise ValueError(f"num_features deve ser >= 1; recebeu {num_features}")
        if not 0.0 <= momentum <= 1.0:
            raise ValueError(f"momentum deve estar em [0, 1]; recebeu {momentum}")
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        if affine:
            self.weight = Parameter(np.ones(num_features), "weight")
            self.bias = Parameter(np.zeros(num_features), "bias")
        else:
            self.weight = None  # type: ignore[assignment]
            self.bias = None  # type: ignore[assignment]
        dt = get_default_dtype()
        if track_running_stats:
            self.register_buffer("running_mean", np.zeros(num_features, dtype=dt))
            self.register_buffer("running_var", np.ones(num_features, dtype=dt))
            self.register_buffer("num_batches_tracked", np.array(0, dtype=np.int64))
        else:
            self.register_buffer("running_mean", None)
            self.register_buffer("running_var", None)
            self.register_buffer("num_batches_tracked", None)

    def reset_running_stats(self) -> None:
        if self.track_running_stats:
            self.running_mean[...] = 0.0
            self.running_var[...] = 1.0
            self.num_batches_tracked[...] = 0

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim not in self._expected_ndims:
            raise ValueError(
                f"{type(self).__name__} espera entrada com {self._expected_ndims} dimensões; "
                f"recebeu shape={x.shape}"
            )
        if x.shape[1] != self.num_features:
            raise ValueError(
                f"{type(self).__name__}: esperado {self.num_features} canais; recebeu {x.shape[1]}"
            )
        use_batch_stats = self.training or self.running_mean is None
        if self.training and self.track_running_stats:
            self.num_batches_tracked += 1
        return F.batch_norm(
            x,
            self.running_mean if self.track_running_stats else None,
            self.running_var if self.track_running_stats else None,
            self.weight,
            self.bias,
            training=use_batch_stats,
            momentum=self.momentum if self.training else 0.0,
            eps=self.eps,
        )

    def extra_repr(self) -> str:
        return (
            f"{self.num_features}, eps={self.eps}, momentum={self.momentum}, "
            f"affine={self.affine}, track_running_stats={self.track_running_stats}"
        )


class BatchNorm1d(_BatchNorm):
    """BatchNorm para (N, C) ou (N, C, L)."""

    _expected_ndims = (2, 3)


class BatchNorm2d(_BatchNorm):
    """BatchNorm para (N, C, H, W)."""

    _expected_ndims = (4,)


class LayerNorm(Module):
    """Normaliza as últimas dimensões (``normalized_shape``) de cada amostra."""

    def __init__(
        self,
        normalized_shape: Union[int, Sequence[int]],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        ns = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.normalized_shape = ns
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = Parameter(np.ones(ns), "weight")
            self.bias = Parameter(np.zeros(ns), "bias")
        else:
            self.weight = None  # type: ignore[assignment]
            self.bias = None  # type: ignore[assignment]

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)

    def extra_repr(self) -> str:
        return (
            f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"
        )


class RMSNorm(Module):
    """RMSNorm sobre as últimas dimensões: escala aprendida, sem bias nem centralização."""

    def __init__(
        self,
        normalized_shape: Union[int, Sequence[int]],
        eps: float = 1e-6,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        ns = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.normalized_shape = ns
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight = Parameter(
            np.ones(ns), "weight"
        ) if elementwise_affine else None  # type: ignore[assignment]

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)

    def extra_repr(self) -> str:
        return (
            f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"
        )


class GroupNorm(Module):
    """Normaliza grupos de canais por amostra (independe do tamanho do lote)."""

    def __init__(
        self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True
    ) -> None:
        super().__init__()
        if num_groups < 1 or num_channels % num_groups:
            raise ValueError(
                f"num_groups ({num_groups}) deve dividir num_channels ({num_channels})"
            )
        self.num_groups, self.num_channels = num_groups, num_channels
        self.eps, self.affine = eps, affine
        if affine:
            self.weight = Parameter(np.ones(num_channels), "weight")
            self.bias = Parameter(np.zeros(num_channels), "bias")
        else:
            self.weight = None  # type: ignore[assignment]
            self.bias = None  # type: ignore[assignment]

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 2 or x.shape[1] != self.num_channels:
            raise ValueError(f"GroupNorm espera {self.num_channels} canais; recebeu {x.shape}")
        return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)

    def extra_repr(self) -> str:
        return f"{self.num_groups}, {self.num_channels}, eps={self.eps}, affine={self.affine}"


class InstanceNorm2d(Module):
    """Normaliza cada canal de cada imagem (transferência de estilo, GANs).

    Como no PyTorch, ``affine=False`` por padrão e sem estatísticas móveis.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False) -> None:
        super().__init__()
        if num_features < 1:
            raise ValueError(f"num_features deve ser >= 1; recebeu {num_features}")
        self.num_features, self.eps, self.affine = num_features, eps, affine
        if affine:
            self.weight = Parameter(np.ones(num_features), "weight")
            self.bias = Parameter(np.zeros(num_features), "bias")
        else:
            self.weight = None  # type: ignore[assignment]
            self.bias = None  # type: ignore[assignment]

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.num_features:
            raise ValueError(
                f"InstanceNorm2d espera (N, {self.num_features}, H, W); recebeu {x.shape}"
            )
        return F.instance_norm(x, self.weight, self.bias, self.eps)

    def extra_repr(self) -> str:
        return f"{self.num_features}, eps={self.eps}, affine={self.affine}"
