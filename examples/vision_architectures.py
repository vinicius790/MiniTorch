#!/usr/bin/env python3
"""Demonstra PatchEmbedding, VisionTransformer, U-Net e StochasticDepth."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import nn  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(7)
    images = mt.Tensor(rng.normal(size=(2, 1, 16, 16)))

    patch_layer = nn.PatchEmbedding(1, embed_dim=16, patch_size=4, rng=rng)
    tokens = patch_layer(images)
    assert tokens.shape == (2, 16, 16)

    classifier = mt.models.VisionTransformer(
        image_size=16, patch_size=4, in_channels=1, num_classes=3,
        embed_dim=16, depth=1, num_heads=4, rng=rng,
    )
    logits = classifier(images)
    assert logits.shape == (2, 3)
    logits.square().mean().backward()

    mobile = mt.models.MobileNetV2(
        in_channels=1, num_classes=3, width_mult=0.25, dropout=0.0, rng=rng
    )
    mobile_logits = mobile(images)
    assert mobile_logits.shape == (2, 3)
    mobile_logits.square().mean().backward()

    segmenter = mt.models.UNet(
        in_channels=1, num_classes=2, base_channels=4, depth=2, rng=rng
    )
    segmentation_logits = segmenter(images)
    assert segmentation_logits.shape == (2, 2, 16, 16)
    segmentation_logits.square().mean().backward()

    drop_path = nn.StochasticDepth(0.2, rng=rng)
    drop_path.eval()
    assert np.array_equal(drop_path(images).data, images.data)
    print("PatchEmbedding:", tokens.shape)
    print("VisionTransformer:", logits.shape)
    print("MobileNetV2:", mobile_logits.shape)
    print("U-Net:", segmentation_logits.shape)
    print("forward/backward: OK")


if __name__ == "__main__":
    main()
