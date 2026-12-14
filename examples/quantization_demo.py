#!/usr/bin/env python3
"""Quantização int8: dinâmica (pós-treino) e QAT, com aritmética inteira na inferência.

Treina uma MLP nas espirais, depois compara tamanho e acurácia de:
float64 original, quantização dinâmica (pesos int8 por canal) e QAT
(treino consciente de quantização + ``convert``).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import datasets, metrics, models, optim  # noqa: E402
from minitorch import quantization as Q  # noqa: E402


def train(model, X, y, steps: int, lr: float) -> None:
    opt = optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        mt.F.cross_entropy(model(mt.Tensor(X)), y).backward()
        opt.step()


def main() -> None:
    X, y = datasets.make_spirals(600, noise=0.1, seed=0)
    Xt, yt = datasets.make_spirals(600, noise=0.1, seed=1)
    model = models.MLP(2, [64, 64], 3, activation="tanh", rng=np.random.default_rng(0))
    train(model, X, y, 400, 0.01)
    model.eval()

    rows = [("float64", Q.model_size_bytes(model), metrics.accuracy(model(mt.Tensor(Xt)), yt))]
    dyn = Q.quantize_dynamic(copy.deepcopy(model))
    rows.append(
        ("int8 dinâmica", Q.model_size_bytes(dyn), metrics.accuracy(dyn(mt.Tensor(Xt)), yt))
    )

    qat = Q.prepare_qat(copy.deepcopy(model))
    train(qat, X, y, 60, 0.003)  # ajuste fino com fake-quant
    qat.eval()
    simulated = qat(mt.Tensor(Xt)).data
    Q.convert(qat)
    integer = qat(mt.Tensor(Xt)).data
    rows.append(("int8 QAT", Q.model_size_bytes(qat), metrics.accuracy(integer, yt)))

    print(f"{'modelo':<15} {'bytes':>8} {'acurácia':>9}")
    for name, size, acc in rows:
        print(f"{name:<15} {size:>8,} {acc:>9.3f}")
    gap = float(np.abs(simulated - integer).max())
    print(f"\nQAT simulado vs. inteiro: diferença máxima {gap:.1e} (mesma grade de quantização)")
    assert rows[1][1] < rows[0][1] / 4 and rows[1][2] > rows[0][2] - 0.03
    assert rows[2][2] > rows[0][2] - 0.03 and gap < 1e-3


if __name__ == "__main__":
    main()
