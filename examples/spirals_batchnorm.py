#!/usr/bin/env python3
"""Três espirais entrelaçadas: BatchNorm1d + Dropout + AdamW + ReduceLROnPlateau.

Um problema que um modelo linear não resolve (~33%); a MLP com normalização
chega perto de 100%. Também mostra early stopping guardando o melhor
``state_dict``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, metrics, nn, optim  # noqa: E402


def build(rng: np.random.Generator) -> nn.Module:
    return nn.Sequential(
        nn.Linear(2, 64, rng=rng),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.Dropout(0.1, rng=rng),
        nn.Linear(64, 64, rng=rng),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.Linear(64, 3, rng=rng),
    )


def evaluate(model: nn.Module, X: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    with mt.no_grad():
        return metrics.accuracy(model(mt.Tensor(X)), y)


def main(epochs: int = 80) -> float:
    X, y = mt.datasets.make_spirals(n_samples=600, n_classes=3, noise=0.2, seed=0)
    train_ds, val_ds = data.random_split(data.TensorDataset(X, y), [0.8, 0.2], seed=1)
    X_val, y_val = X[val_ds.indices], y[val_ds.indices]
    loader = data.DataLoader(train_ds, batch_size=64, shuffle=True, seed=0)

    model = build(np.random.default_rng(0))
    opt = optim.AdamW(model.parameters(), lr=0.02, weight_decay=1e-4)
    plateau = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)

    best_acc, best_state = 0.0, model.state_dict()
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            mt.F.cross_entropy(model(xb), yb).backward()
            opt.step()
        val_acc = evaluate(model, X_val, y_val)
        plateau.step(val_acc)
        if val_acc > best_acc:
            best_acc, best_state = val_acc, model.state_dict()
        if epoch % 20 == 0:
            print(f"época {epoch:3d}  val_acc={val_acc * 100:.1f}%  lr={opt.lr:.4f}")

    model.load_state_dict(best_state)  # early stopping: volta ao melhor checkpoint
    final = evaluate(model, X_val, y_val)
    print(f"melhor acurácia de validação: {final * 100:.1f}%")
    assert final >= 0.95, f"acurácia baixa: {final:.3f}"
    return final


if __name__ == "__main__":
    main()
