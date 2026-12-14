#!/usr/bin/env python3
"""Demonstra MixUp/CutMix e perda ponderada no MiniTorch."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import nn  # noqa: E402
from minitorch.batch_augment import BatchCutMix, BatchMixup, mixed_loss  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(20)
    images = rng.normal(size=(8, 1, 16, 16))
    labels = np.arange(8) % 3
    model = nn.Sequential(nn.Flatten(), nn.Linear(16 * 16, 3))

    for augmenter in (
        BatchMixup(alpha=0.3, rng=np.random.default_rng(21)),
        BatchCutMix(alpha=1.0, rng=np.random.default_rng(22)),
    ):
        mixed, target_a, target_b, lam = augmenter(images, labels)
        logits = model(mt.Tensor(mixed))
        loss = mixed_loss(nn.CrossEntropyLoss(), logits, target_a, target_b, lam)
        model.zero_grad()
        loss.backward()
        print(type(augmenter).__name__, f"lambda={lam:.3f}", f"loss={loss.item():.4f}")
        assert np.isfinite(loss.item())


if __name__ == "__main__":
    main()
