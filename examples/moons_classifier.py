#!/usr/bin/env python3
"""Classificador não linear (duas meias-luas): MLP + Adam + cosine annealing + métricas.

Mostra o fluxo completo de treino com DataLoader, divisão treino/teste,
``model.train()/eval()``, ``no_grad`` na avaliação e métricas.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, metrics, nn, optim  # noqa: E402


def main(epochs: int = 60) -> float:
    X, y = mt.datasets.make_moons(n_samples=400, noise=0.15, seed=0)
    train_ds, test_ds = data.random_split(data.TensorDataset(X, y), [0.8, 0.2], seed=0)
    loader = data.DataLoader(train_ds, batch_size=32, shuffle=True, seed=0)

    rng = np.random.default_rng(0)
    model = nn.Sequential(
        nn.Linear(2, 32, rng=rng),
        nn.Tanh(),
        nn.Linear(32, 32, rng=rng),
        nn.Tanh(),
        nn.Linear(32, 2, rng=rng),
    )
    opt = optim.Adam(model.parameters(), lr=0.01)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * xb.shape[0]
        sched.step()
        if epoch % 20 == 0:
            print(f"época {epoch:3d}  loss={total / len(train_ds):.4f}  lr={opt.lr:.5f}")

    model.eval()
    X_test, y_test = X[test_ds.indices], y[test_ds.indices]
    with mt.no_grad():
        logits = model(mt.Tensor(X_test))
    acc = metrics.accuracy(logits, y_test)
    report = metrics.precision_recall_f1(logits, y_test)
    print(f"acurácia de teste: {acc * 100:.1f}%  |  F1 macro: {report['f1']:.3f}")
    print("matriz de confusão (linhas = verdade):")
    print(metrics.confusion_matrix(logits, y_test, num_classes=2))
    assert acc >= 0.95, f"acurácia baixa: {acc:.3f}"
    return acc


if __name__ == "__main__":
    main()
