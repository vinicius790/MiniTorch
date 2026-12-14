"""Camadas de convolução (1D, 2D, transposta), pooling e redimensionamento."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np

from minitorch import functional as F
from minitorch.functional._utils import _pair
from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.tensor import Tensor, get_rng

IntPair = Union[int, Tuple[int, int]]


def _xavier(
    shape: Tuple[int, ...], fan_in: int, fan_out: int, rng: Optional[np.random.Generator]
) -> np.ndarray:
    lim = np.sqrt(6.0 / (fan_in + fan_out))
    g = rng if rng is not None else get_rng()
    return g.uniform(-lim, lim, size=shape)


def _check_groups(in_channels: int, out_channels: int, groups: int) -> None:
    if min(in_channels, out_channels, groups) < 1:
        raise ValueError("canais e groups devem ser >= 1")
    if in_channels % groups or out_channels % groups:
        raise ValueError(
            f"in_channels ({in_channels}) e out_channels ({out_channels}) "
            f"devem ser divisíveis por groups ({groups})"
        )


def _conv_repr(m: Module, kernel: Union[int, Tuple[int, ...]]) -> str:
    k = kernel if isinstance(kernel, int) or kernel[0] != kernel[1] else kernel[0]
    s = (
        f"{m.in_channels}, {m.out_channels}, kernel_size={k}, "
        f"stride={m.stride}, padding={m.padding!r}"
    )
    if getattr(m, "dilation", 1) not in (1, (1, 1)):
        s += f", dilation={m.dilation}"
    if getattr(m, "groups", 1) != 1:
        s += f", groups={m.groups}"
    return s + f", bias={m.bias is not None}"


class Conv1d(Module):
    """Convolução 1D sobre (N, C, L) — séries temporais, áudio, texto."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: Union[int, str] = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        _check_groups(in_channels, out_channels, groups)
        if min(kernel_size, stride, dilation) < 1:
            raise ValueError("Conv1d: kernel_size, stride e dilation devem ser >= 1")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.dilation, self.groups = dilation, groups
        cin, cout = in_channels // groups, out_channels // groups
        w = _xavier((out_channels, cin, kernel_size), cin * kernel_size, cout * kernel_size, rng)
        self.weight = Parameter(w, "weight")
        self.bias = Parameter(np.zeros(out_channels), "bias") if bias else None  # type: ignore

    def forward(self, x: Tensor) -> Tensor:
        return F.conv1d(
            x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups
        )

    def extra_repr(self) -> str:
        return _conv_repr(self, self.kernel_size)


class Conv2d(Module):
    """Convolução 2D NCHW via im2col + matmul (educacional).

    Suporta kernel retangular, stride/padding/dilation por eixo, ``padding="same"``
    e convolução agrupada (``groups``; ``groups = in_channels`` = depthwise).
    Inicialização Xavier uniforme com fan_in = C_in/g·kH·kW e fan_out = C_out/g·kH·kW.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: IntPair,
        stride: IntPair = 1,
        padding: Union[IntPair, str] = 0,
        dilation: IntPair = 1,
        groups: int = 1,
        bias: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        _check_groups(in_channels, out_channels, groups)
        kh, kw = _pair(kernel_size, "kernel_size")
        if min(kh, kw, *_pair(stride), *_pair(dilation)) < 1:
            raise ValueError("Conv2d: canais/kernel/stride devem ser >= 1 e padding >= 0")
        if not isinstance(padding, str) and min(_pair(padding)) < 0:
            raise ValueError("Conv2d: canais/kernel/stride devem ser >= 1 e padding >= 0")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.dilation, self.groups = dilation, groups
        cin, cout = in_channels // groups, out_channels // groups
        w = _xavier((out_channels, cin, kh, kw), cin * kh * kw, cout * kh * kw, rng)
        self.weight = Parameter(w, "weight")
        self.bias = Parameter(np.zeros(out_channels), "bias") if bias else None  # type: ignore

    def forward(self, x: Tensor) -> Tensor:
        return F.conv2d(
            x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups
        )

    def extra_repr(self) -> str:
        return _conv_repr(self, self.kernel_size)


class ConvTranspose2d(Module):
    """Convolução transposta 2D: aumenta a resolução (decoders, autoencoders, GANs).

    Saída: (H-1)·stride - 2·padding + kernel + output_padding. Pesos (C_in, C_out, kH, kW).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: IntPair,
        stride: IntPair = 1,
        padding: IntPair = 0,
        output_padding: IntPair = 0,
        bias: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        _check_groups(in_channels, out_channels, 1)
        kh, kw = _pair(kernel_size, "kernel_size")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.output_padding = output_padding
        w = _xavier((in_channels, out_channels, kh, kw), in_channels * kh * kw,
                    out_channels * kh * kw, rng)  # fmt: skip
        self.weight = Parameter(w, "weight")
        self.bias = Parameter(np.zeros(out_channels), "bias") if bias else None  # type: ignore

    def forward(self, x: Tensor) -> Tensor:
        return F.conv_transpose2d(
            x, self.weight, self.bias, self.stride, self.padding, self.output_padding
        )

    def extra_repr(self) -> str:
        s = _conv_repr(self, self.kernel_size)
        if self.output_padding not in (0, (0, 0)):
            s += f", output_padding={self.output_padding}"
        return s


class _Pool2d(Module):
    def __init__(
        self, kernel_size: IntPair, stride: Optional[IntPair] = None, padding: IntPair = 0
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def extra_repr(self) -> str:
        return f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}"


class MaxPool2d(_Pool2d):
    """Max pooling 2D sobre (N, C, H, W); ``stride`` padrão = ``kernel_size``."""

    def forward(self, x: Tensor) -> Tensor:
        return F.max_pool2d(x, self.kernel_size, self.stride, self.padding)


class AvgPool2d(_Pool2d):
    """Average pooling 2D sobre (N, C, H, W); o padding conta como zero."""

    def forward(self, x: Tensor) -> Tensor:
        return F.avg_pool2d(x, self.kernel_size, self.stride, self.padding)


class MaxPool1d(_Pool2d):
    """Max pooling 1D sobre (N, C, L)."""

    def forward(self, x: Tensor) -> Tensor:
        return F.max_pool1d(x, self.kernel_size, self.stride, self.padding)  # type: ignore


class AvgPool1d(_Pool2d):
    """Average pooling 1D sobre (N, C, L)."""

    def forward(self, x: Tensor) -> Tensor:
        return F.avg_pool1d(x, self.kernel_size, self.stride, self.padding)  # type: ignore


class _AdaptivePool2d(Module):
    """Base comum dos pooling adaptativos: guarda ``output_size``."""

    def __init__(self, output_size: IntPair) -> None:
        super().__init__()
        self.output_size = output_size

    def extra_repr(self) -> str:
        return f"output_size={self.output_size}"


class AdaptiveAvgPool2d(_AdaptivePool2d):
    """Average pooling com saída de tamanho fixo (``AdaptiveAvgPool2d(1)`` = global)."""

    def forward(self, x: Tensor) -> Tensor:
        return F.adaptive_avg_pool2d(x, self.output_size)


class AdaptiveMaxPool2d(_AdaptivePool2d):
    """Max pooling com tamanho de saída fixo ``output_size``."""

    def forward(self, x: Tensor) -> Tensor:
        return F.adaptive_max_pool2d(x, self.output_size)


class Upsample(Module):
    """Redimensiona (N, C, H, W) por ``size`` ou ``scale_factor`` ('nearest'/'bilinear')."""

    def __init__(
        self,
        size: Optional[IntPair] = None,
        scale_factor: Optional[Union[float, Sequence[float]]] = None,
        mode: str = "nearest",
        align_corners: bool = False,
    ) -> None:
        super().__init__()
        if mode not in ("nearest", "bilinear"):
            raise ValueError(f"mode deve ser 'nearest' ou 'bilinear'; recebeu {mode!r}")
        self.size, self.scale_factor = size, scale_factor
        self.mode, self.align_corners = mode, align_corners

    def forward(self, x: Tensor) -> Tensor:
        return F.interpolate(x, self.size, self.scale_factor, self.mode, self.align_corners)

    def extra_repr(self) -> str:
        what = f"size={self.size}" if self.size is not None else f"scale_factor={self.scale_factor}"
        return f"{what}, mode={self.mode!r}"


class PixelShuffle(Module):
    """Rearranja (N, C·r², H, W) em (N, C, H·r, W·r) (super-resolução)."""

    def __init__(self, upscale_factor: int) -> None:
        super().__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x: Tensor) -> Tensor:
        return F.pixel_shuffle(x, self.upscale_factor)

    def extra_repr(self) -> str:
        return f"upscale_factor={self.upscale_factor}"


class PixelUnshuffle(Module):
    """Inverso do ``PixelShuffle``: (N, C, H·r, W·r) → (N, C·r², H, W)."""

    def __init__(self, downscale_factor: int) -> None:
        super().__init__()
        self.downscale_factor = downscale_factor

    def forward(self, x: Tensor) -> Tensor:
        return F.pixel_unshuffle(x, self.downscale_factor)

    def extra_repr(self) -> str:
        return f"downscale_factor={self.downscale_factor}"
