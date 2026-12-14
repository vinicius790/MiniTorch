#!/usr/bin/env python3
"""Poda (pruning): remove 80% dos pesos de uma MLP e recupera a acurácia com ajuste fino.

Mostra ``nn.prune.global_unstructured`` (limiar global por magnitude), a
máscara aplicada no forward (gradiente zero nos pesos podados), o ajuste fino e
``nn.prune.remove`` para tornar a poda permanente.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, metrics, nn, optim  # noqa: E402


def train(model: nn.Module, X: np.ndarray, y: np.ndarray, epochs: int, lr: float) -> None:
    opt = optim.Adam(model.parameters(), lr=lr)
    loader = data.DataLoader(data.TensorDataset(X, y), batch_size=32, shuffle=True, seed=0)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            mt.F.cross_entropy(model(xb), yb).backward()
            opt.step()


def accuracy(model: nn.Module, X: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    with mt.no_grad():
        return metrics.accuracy(model(mt.Tensor(X)), y)


def main() -> float:
    X, y = mt.datasets.make_spirals(n_samples=600, n_classes=3, noise=0.15, seed=0)
    g = np.random.default_rng(0)
    model = nn.Sequential(nn.Linear(2, 128, rng=g), nn.ReLU(), nn.Linear(128, 128, rng=g),
                          nn.ReLU(), nn.Linear(128, 3, rng=g))  # fmt: skip
    train(model, X, y, epochs=40, lr=0.01)
    dense = accuracy(model, X, y)

    layers = [m for m in model if isinstance(m, nn.Linear)]
    nn.prune.global_unstructured([(m, "weight") for m in layers], amount=0.8)
    pruned = accuracy(model, X, y)
    train(model, X, y, epochs=15, lr=0.005)  # ajuste fino: só os pesos vivos aprendem
    tuned = accuracy(model, X, y)
    for m in layers:
        nn.prune.remove(m, "weight")

    zeros = sum(int((m.weight.data == 0).sum()) for m in layers)
    total = sum(m.weight.data.size for m in layers)
    print(f"densa: {dense * 100:.1f}%  |  podada 80%: {pruned * 100:.1f}%  |  "
          f"após ajuste fino: {tuned * 100:.1f}%")  # fmt: skip
    print(f"pesos zerados: {zeros}/{total} ({zeros / total:.0%})")
    assert zeros / total >= 0.79 and tuned >= dense - 0.03
    return tuned


if __name__ == "__main__":
    main()
