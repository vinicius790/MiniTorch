"""Blocos modernos de visão 2D: SE, CBAM, ConvNeXt e Feature Pyramid Neck (FPN)."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from minitorch import functional as F
from minitorch.nn.container import ModuleList, Sequential
from minitorch.nn.conv import Conv2d
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.nn.normalization import LayerNorm
from minitorch.nn.parameter import Parameter
from minitorch.nn.vision import StochasticDepth
from minitorch.tensor import Tensor, cat, get_default_dtype, get_rng

__all__ = [
    "SqueezeExcitation2d",
    "ChannelAttention2d",
    "SpatialAttention2d",
    "CBAM2d",
    "ConvNeXtBlock",
    "ConvNeXtTiny",
    "FeaturePyramidNeck",
]


class SqueezeExcitation2d(Module):
    """Bloco Squeeze-and-Excitation de atenção por canal para mapas NCHW."""

    def __init__(
        self, channels: int, reduction: int = 4, rng: Optional[np.random.Generator] = None
    ) -> None:
        super().__init__()
        if channels < 1 or reduction < 1:
            raise ValueError("channels e reduction devem ser >= 1")
        g = get_rng() if rng is None else rng
        hidden = max(1, channels // reduction)
        self.fc1 = Linear(channels, hidden, rng=g)
        self.fc2 = Linear(hidden, channels, rng=g)

    def forward(self, x: Tensor) -> Tensor:
        """Recalibra canais de ``x`` ``(N, C, H, W)``."""
        s = x.mean(axis=(2, 3))
        gate = F.sigmoid(self.fc2(F.silu(self.fc1(s)))).unsqueeze(-1).unsqueeze(-1)
        return x * gate


class ChannelAttention2d(Module):
    """Atenção por canal do CBAM combinando pooling médio e máximo globais."""

    def __init__(
        self, channels: int, reduction: int = 4, rng: Optional[np.random.Generator] = None
    ) -> None:
        super().__init__()
        if channels < 1 or reduction < 1:
            raise ValueError("channels e reduction devem ser >= 1")
        g = get_rng() if rng is None else rng
        hidden = max(1, channels // reduction)
        self.fc1 = Linear(channels, hidden, rng=g)
        self.fc2 = Linear(hidden, channels, rng=g)

    def forward(self, x: Tensor) -> Tensor:
        """Aplica atenção de canal a ``(N, C, H, W)``."""
        avg_out = self.fc2(F.relu(self.fc1(x.mean(axis=(2, 3)))))
        max_out = self.fc2(F.relu(self.fc1(x.max(axis=(2, 3)))))
        gate = F.sigmoid(avg_out + max_out).unsqueeze(-1).unsqueeze(-1)
        return x * gate


class SpatialAttention2d(Module):
    """Atenção espacial do CBAM usando média e máximo ao longo dos canais."""

    def __init__(
        self, kernel_size: int = 7, rng: Optional[np.random.Generator] = None
    ) -> None:
        super().__init__()
        if (
            isinstance(kernel_size, bool)
            or not isinstance(kernel_size, int)
            or kernel_size < 1
            or kernel_size % 2 == 0
        ):
            raise ValueError("kernel_size deve ser um inteiro ímpar >= 1")
        g = get_rng() if rng is None else rng
        self.conv = Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False, rng=g)

    def forward(self, x: Tensor) -> Tensor:
        """Aplica máscara espacial ``(N, 1, H, W)`` sobre ``x``."""
        avg_map = x.mean(axis=1, keepdims=True)
        max_map = x.max(axis=1, keepdims=True)
        gate = F.sigmoid(self.conv(cat([avg_map, max_map], axis=1)))
        return x * gate


class CBAM2d(Module):
    """Convolutional Block Attention Module (atenção de canal seguida de atenção espacial)."""

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
        spatial_kernel: int = 7,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        g = get_rng() if rng is None else rng
        self.channel = ChannelAttention2d(channels, reduction=reduction, rng=g)
        self.spatial = SpatialAttention2d(kernel_size=spatial_kernel, rng=g)

    def forward(self, x: Tensor) -> Tensor:
        """Refina ``x`` sequencialmente nos eixos de canal e espaço."""
        return self.spatial(self.channel(x))


class ConvNeXtBlock(Module):
    """Bloco ConvNeXt: conv depthwise larga, LayerNorm NHWC, gargalo invertido GELU e LayerScale."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        expansion: int = 4,
        layer_scale_init: float = 1e-6,
        drop_path: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if dim < 1 or expansion < 1:
            raise ValueError("dim e expansion devem ser >= 1")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size deve ser ímpar >= 1")
        g = get_rng() if rng is None else rng
        self.dwconv = Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim, rng=g)
        self.norm = LayerNorm(dim)
        self.pwconv1 = Linear(dim, expansion * dim, rng=g)
        self.pwconv2 = Linear(expansion * dim, dim, rng=g)
        if layer_scale_init > 0:
            self.gamma = Parameter(np.full(dim, float(layer_scale_init), dtype=get_default_dtype()))
        else:
            self.gamma = None
        self.drop_path = StochasticDepth(drop_path) if drop_path > 0.0 else None

    def forward(self, x: Tensor) -> Tensor:
        """Forward residual em mapas ``(N, C, H, W)``."""
        h = self.dwconv(x).permute(0, 2, 3, 1)
        h = self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))
        if self.gamma is not None:
            h = h * self.gamma
        h = h.permute(0, 3, 1, 2)
        if self.drop_path is not None:
            h = self.drop_path(h)
        return x + h


class ConvNeXtTiny(Module):
    """Classificador ConvNeXt configurável com extração de estágios multiescala."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        dims: Sequence[int] = (16, 32, 64),
        depths: Sequence[int] = (1, 1, 1),
        patch_size: int = 2,
        kernel_size: int = 5,
        drop_path_rate: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if len(dims) != len(depths) or not dims:
            raise ValueError("dims e depths devem ter o mesmo comprimento não vazio")
        if patch_size < 1 or in_channels < 1 or num_classes < 1:
            raise ValueError("parâmetros de entrada inválidos")
        g = get_rng() if rng is None else rng
        self.stem_conv = Conv2d(in_channels, dims[0], patch_size, stride=patch_size, rng=g)
        self.stem_norm = LayerNorm(dims[0])
        self.downsamples = ModuleList()
        self.stages = ModuleList()
        total_blocks = sum(depths)
        dp_rates = np.linspace(0.0, float(drop_path_rate), max(total_blocks, 1)).tolist()
        cursor = 0
        for s_idx, (dim, depth) in enumerate(zip(dims, depths)):
            if s_idx > 0:
                self.downsamples.append(
                    ModuleList(
                        [
                            LayerNorm(dims[s_idx - 1]),
                            Conv2d(dims[s_idx - 1], dim, 2, stride=2, rng=g),
                        ]
                    )
                )
            blocks = []
            for _ in range(depth):
                blocks.append(
                    ConvNeXtBlock(
                        dim, kernel_size=kernel_size, drop_path=dp_rates[cursor], rng=g
                    )
                )
                cursor += 1
            self.stages.append(Sequential(*blocks))
        self.head_norm = LayerNorm(dims[-1])
        self.head = Linear(dims[-1], num_classes, rng=g)

    def extract_stages(self, x: Tensor) -> List[Tensor]:
        """Devolve a lista de mapas de características NCHW de cada estágio."""
        h = self.stem_conv(x)
        h = self.stem_norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        outputs: List[Tensor] = []
        for idx, stage in enumerate(self.stages):
            if idx > 0:
                ln, conv = self.downsamples[idx - 1]
                h = conv(ln(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
            h = stage(h)
            outputs.append(h)
        return outputs

    def forward(self, x: Tensor) -> Tensor:
        """Retorna logits ``(N, num_classes)`` a partir de imagens NCHW."""
        last = self.extract_stages(x)[-1]
        pooled = last.mean(axis=(2, 3))
        return self.head(self.head_norm(pooled))


class FeaturePyramidNeck(Module):
    """Pirâmide de características (FPN) fundindo mapas multiescala por caminho top-down."""

    def __init__(
        self,
        in_channels_list: Sequence[int],
        out_channels: int,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if not in_channels_list or out_channels < 1:
            raise ValueError("in_channels_list deve ser não vazia e out_channels >= 1")
        g = get_rng() if rng is None else rng
        self.laterals = ModuleList([Conv2d(c, out_channels, 1, rng=g) for c in in_channels_list])
        self.smooths = ModuleList(
            [Conv2d(out_channels, out_channels, 3, padding=1, rng=g) for _ in in_channels_list]
        )

    def forward(self, features: Sequence[Tensor]) -> List[Tensor]:
        """Recebe mapas de alta para baixa resolução e devolve mapas com ``out_channels``."""
        if len(features) != len(self.laterals):
            raise ValueError(f"esperados {len(self.laterals)} mapas; recebeu {len(features)}")
        lats = [lat(f) for lat, f in zip(self.laterals, features)]
        for i in range(len(lats) - 2, -1, -1):
            target_hw = (lats[i].shape[2], lats[i].shape[3])
            up = F.interpolate(lats[i + 1], size=target_hw, mode="bilinear", align_corners=False)
            lats[i] = lats[i] + up
        return [smooth(f) for smooth, f in zip(self.smooths, lats)]
