#!/usr/bin/env python3
"""Regressão linear com SGD + momentum: recupera w e b de y = X·w + b + ruído."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import nn, optim  # noqa: E402


def main(epochs: int = 200) -> float:
    X, y, w_true, b_true = mt.datasets.make_regression(
        n_samples=200, n_features=3, noise=0.05, seed=0
    )
    model = nn.Linear(3, 1, rng=np.random.default_rng(0))
    opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    loss_fn = nn.MSELoss()
    xt, yt = mt.Tensor(X), mt.Tensor(y)

    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        opt.step()
        if epoch % 50 == 0:
            print(f"época {epoch:3d}  mse={loss.item():.5f}")

    w, b = model.weight.data.ravel(), model.bias.item()
    r2 = mt.metrics.r2_score(model(xt), y)
    print(f"w aprendido  = {np.round(w, 3)}   (verdadeiro {np.round(w_true, 3)})")
    print(f"b aprendido  = {b:.3f}            (verdadeiro {b_true:.3f})")
    print(f"R² = {r2:.4f}")
    assert np.allclose(w, w_true, atol=0.05) and abs(b - b_true) < 0.05, "não convergiu"
    return r2


if __name__ == "__main__":
    main()
