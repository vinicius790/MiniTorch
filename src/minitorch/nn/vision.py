"""Blocos de visão computacional: patch embedding e stochastic depth."""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from minitorch.nn.activation import ReLU6
from minitorch.nn.container import Sequential
from minitorch.nn.conv import Conv2d
from minitorch.nn.module import Module
from minitorch.nn.normalization import BatchNorm2d
from minitorch.tensor import Tensor, get_rng

__all__ = ["PatchEmbedding", "StochasticDepth", "DepthwiseSeparableConv2d", "InvertedResidual"]


class PatchEmbedding(Module):
    """Converte uma imagem NCHW em uma sequência de tokens de patches.

    Uma convolução com kernel e stride iguais ao tamanho do patch implementa a
    projeção linear compartilhada entre patches, sem criar cópias intermediárias
    de janelas com ``unfold``.
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: Union[int, tuple[int, int]] = 16,
        bias: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if in_channels < 1 or embed_dim < 1:
            raise ValueError("in_channels e embed_dim devem ser >= 1")
        if isinstance(patch_size, int):
            patch = (patch_size, patch_size)
        else:
            patch = tuple(patch_size)
        if len(patch) != 2 or min(patch) < 1:
            raise ValueError("patch_size deve conter dois inteiros positivos")
        self.in_channels, self.embed_dim, self.patch_size = in_channels, embed_dim, patch
        self.projection = Conv2d(
            in_channels, embed_dim, kernel_size=patch, stride=patch, bias=bias, rng=rng
        )

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != self.in_channels:
            raise ValueError(
                f"PatchEmbedding espera (N, {self.in_channels}, H, W); recebeu {images.shape}"
            )
        if images.shape[-2] % self.patch_size[0] or images.shape[-1] % self.patch_size[1]:
            raise ValueError(
                f"H/W devem ser divisíveis por patch_size={self.patch_size}; recebeu {images.shape[-2:]}"
            )
        projected = self.projection(images)
        return projected.flatten(2).permute(0, 2, 1)

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, embed_dim={self.embed_dim}, patch_size={self.patch_size}"
        )


class StochasticDepth(Module):
    """DropPath por amostra para regularizar caminhos residuais.

    Durante treino, cada amostra mantém ou descarta o caminho inteiro; os valores
    mantidos são escalados por ``1 / (1 - p)`` para preservar a esperança.
    ``eval()`` é identidade. A máscara é compartilhada entre dimensões não-batch.
    """

    def __init__(self, p: float = 0.0, rng: Optional[np.random.Generator] = None) -> None:
        super().__init__()
        if not np.isfinite(p) or not 0.0 <= p < 1.0:
            raise ValueError("p deve estar em [0, 1)")
        self.p = float(p)
        self.rng = rng if rng is not None else get_rng()

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        if x.ndim == 0:
            raise ValueError("StochasticDepth exige dimensão de lote")
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        keep = (self.rng.random(shape) >= self.p).astype(x.data.dtype)
        return x * Tensor(keep / (1.0 - self.p), dtype=x.data.dtype)

    def extra_repr(self) -> str:
        return f"p={self.p}"


class DepthwiseSeparableConv2d(Module):
    """Convolução depthwise 2D espacial seguida de projeção pointwise 1×1.

    A primeira etapa usa ``groups=in_channels``; a segunda mistura canais. É uma
    alternativa de baixo custo a uma convolução densa quando o custo de FLOPs é
    mais importante que a quantidade de operações/lançamentos Python.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if min(in_channels, out_channels, kernel_size, stride) < 1 or padding < 0:
            raise ValueError("canais/kernel/stride devem ser positivos e padding não negativo")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.depthwise = Conv2d(
            in_channels, in_channels, kernel_size, stride, padding, groups=in_channels,
            bias=bias, rng=rng,
        )
        self.pointwise = Conv2d(in_channels, out_channels, 1, bias=bias, rng=rng)

    def forward(self, x: Tensor) -> Tensor:
        return self.pointwise(self.depthwise(x))

    def extra_repr(self) -> str:
        return f"in_channels={self.in_channels}, out_channels={self.out_channels}"


class InvertedResidual(Module):
    """Bloco MobileNetV2: expansão, depthwise e projeção linear com atalho opcional."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expansion: int = 6,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if min(in_channels, out_channels, stride, expansion) < 1 or stride not in (1, 2):
            raise ValueError("canais/expansion devem ser positivos e stride deve ser 1 ou 2")
        hidden = in_channels * expansion
        layers = []
        if expansion != 1:
            layers.extend([
                Conv2d(in_channels, hidden, 1, bias=False, rng=rng),
                BatchNorm2d(hidden),
                ReLU6(),
            ])
        layers.extend([
            Conv2d(hidden, hidden, 3, stride=stride, padding=1, groups=hidden, bias=False, rng=rng),
            BatchNorm2d(hidden),
            ReLU6(),
            Conv2d(hidden, out_channels, 1, bias=False, rng=rng),
            BatchNorm2d(out_channels),
        ])
        self.layers = Sequential(*layers)
        self.use_residual = stride == 1 and in_channels == out_channels
        self.in_channels, self.out_channels = in_channels, out_channels
        self.stride, self.expansion = stride, expansion

    def forward(self, x: Tensor) -> Tensor:
        output = self.layers(x)
        return x + output if self.use_residual else output

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"stride={self.stride}, expansion={self.expansion}, residual={self.use_residual}"
        )
