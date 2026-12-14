#!/usr/bin/env python3
"""Autograd avançado: profiler por operação, checkpoint de gradiente e detecção de anomalias.

1. ``profiler.profile`` mede tempo e memória de cada operação de um passo de treino.
2. ``utils.checkpoint.checkpoint_sequential`` recalcula ativações no backward
   (menos memória) e produz **exatamente** os mesmos gradientes, mesmo com Dropout.
3. ``autograd.detect_anomaly`` aponta a operação que gerou um NaN no backward.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import nn, profiler  # noqa: E402
from minitorch.autograd import detect_anomaly  # noqa: E402
from minitorch.utils.checkpoint import checkpoint_sequential  # noqa: E402


def make_net() -> nn.Sequential:
    rng = np.random.default_rng(0)
    layers = []
    for _ in range(4):
        layers += [nn.Linear(64, 64, rng=rng), nn.GELU(), nn.Dropout(0.1)]
    return nn.Sequential(*layers, nn.Linear(64, 10, rng=rng))


def main() -> None:
    x = mt.Tensor(np.random.default_rng(1).normal(size=(256, 64)))
    y = np.arange(256) % 10

    net = make_net()
    with profiler.profile() as prof:
        mt.manual_seed(0)
        mt.F.cross_entropy(net(x), y).backward()
    print("Profiler (5 operações mais caras):")
    print(prof.table(row_limit=5))
    ref = [p.grad.copy() for p in net.parameters()]

    ckpt = make_net()
    mt.manual_seed(0)
    mt.F.cross_entropy(checkpoint_sequential(ckpt, 3, x), y).backward()
    diff = max(float(np.abs(a - p.grad).max()) for a, p in zip(ref, ckpt.parameters()))
    print(f"\ncheckpoint_sequential (3 segmentos): diferença máxima nos gradientes = {diff:.1e}")
    assert diff < 1e-12

    t = mt.Tensor(np.array([0.0, 1.0, 4.0]), requires_grad=True)
    try:
        with detect_anomaly():
            t.sqrt().sum().backward()  # derivada de sqrt em 0 é infinita
    except RuntimeError as err:
        first = str(err).splitlines()[0]
        print(f"\n{first}")
        assert "Sqrt" in first
    else:  # pragma: no cover
        raise AssertionError("a anomalia deveria ter sido detectada")


if __name__ == "__main__":
    main()
