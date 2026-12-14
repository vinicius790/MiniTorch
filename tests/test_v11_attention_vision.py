"""Testes dos blocos modernos de visão 2D: SE, CBAM, ConvNeXt e FPN."""

from __future__ import annotations

import numpy as np
import pytest

from minitorch import Tensor
from minitorch.autograd import gradcheck
from minitorch.nn.attention_vision import (
    CBAM2d,
    ChannelAttention2d,
    ConvNeXtBlock,
    ConvNeXtTiny,
    FeaturePyramidNeck,
    SpatialAttention2d,
    SqueezeExcitation2d,
)


def test_se_and_cbam_gradcheck():
    rng = np.random.default_rng(10)
    x = Tensor(rng.standard_normal((2, 4, 4, 4)) * 0.5 + 0.1, requires_grad=True)
    se = SqueezeExcitation2d(4, reduction=2, rng=rng)
    assert gradcheck(lambda t: se(t), [x])
    ca = ChannelAttention2d(4, reduction=2, rng=rng)
    assert gradcheck(lambda t: ca(t), [x])
    sa = SpatialAttention2d(kernel_size=3, rng=rng)
    assert gradcheck(lambda t: sa(t), [x])
    cbam = CBAM2d(4, reduction=2, spatial_kernel=3, rng=rng)
    assert gradcheck(lambda t: cbam(t), [x])


def test_convnext_block_gradcheck():
    rng = np.random.default_rng(11)
    blk = ConvNeXtBlock(dim=4, kernel_size=3, expansion=2, layer_scale_init=0.1, rng=rng)
    x = Tensor(rng.standard_normal((2, 4, 4, 4)), requires_grad=True)
    assert gradcheck(lambda t: blk(t), [x])


def test_convnext_tiny_and_fpn():
    rng = np.random.default_rng(12)
    net = ConvNeXtTiny(
        in_channels=1, num_classes=3, dims=(4, 8), depths=(1, 1), patch_size=2, kernel_size=3, rng=rng
    )
    x = Tensor(rng.standard_normal((2, 1, 8, 8)), requires_grad=True)
    stages = net.extract_stages(x)
    assert [s.shape for s in stages] == [(2, 4, 4, 4), (2, 8, 2, 2)]
    fpn = FeaturePyramidNeck([4, 8], out_channels=6, rng=rng)
    pyr = fpn(stages)
    assert [p.shape for p in pyr] == [(2, 6, 4, 4), (2, 6, 2, 2)]
    logits = net(x)
    assert logits.shape == (2, 3)
    logits.sum().backward()
    assert x.grad is not None and np.all(np.isfinite(x.grad))


def test_attention_vision_validation():
    with pytest.raises(ValueError):
        SpatialAttention2d(kernel_size=4)
    with pytest.raises(ValueError):
        ConvNeXtBlock(dim=4, kernel_size=2)
    with pytest.raises(ValueError):
        FeaturePyramidNeck([], out_channels=4)
