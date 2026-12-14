#!/usr/bin/env python3
"""Previsão de séries temporais: um LSTM aprende o próximo valor de senoides.

O laço sobre o tempo é Python puro; a retropropagação no tempo (BPTT) sai de
graça porque o grafo é construído durante o forward (define-by-run).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, nn, optim  # noqa: E402


class Forecaster(nn.Module):
    def __init__(self, hidden: int = 16, rng: np.random.Generator | None = None) -> None:
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True, rng=rng)
        self.head = nn.Linear(hidden, 1, rng=rng)

    def forward(self, x: mt.Tensor) -> mt.Tensor:
        _, (h_n, _) = self.lstm(x)  # h_n: (num_layers, N, H)
        return self.head(h_n[-1])  # estado oculto final da última camada resume a sequência


def main(epochs: int = 30) -> float:
    X, y = mt.datasets.make_sine_sequences(n_sequences=192, seq_len=12, seed=0)
    n_train = 160
    loader = data.DataLoader(
        data.TensorDataset(X[:n_train], y[:n_train]), batch_size=32, shuffle=True, seed=0
    )
    model = Forecaster(rng=np.random.default_rng(0))
    opt = optim.Adam(model.parameters(), lr=0.02)

    for epoch in range(1, epochs + 1):
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = mt.F.mse_loss(model(xb), yb)
            loss.backward()
            mt.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # estabiliza o BPTT
            opt.step()
            total += loss.item() * xb.shape[0]
        if epoch % 10 == 0:
            print(f"época {epoch:3d}  mse_treino={total / n_train:.5f}")

    with mt.no_grad():
        pred = model(mt.Tensor(X[n_train:]))
    mse = mt.metrics.mean_squared_error(pred, y[n_train:])
    naive = mt.metrics.mean_squared_error(X[n_train:, -1], y[n_train:])  # "repete o último"
    print(f"MSE teste: {mse:.5f}  |  baseline 'repete o último valor': {naive:.5f}")
    assert mse < naive, "o LSTM deveria superar o baseline ingênuo"
    return mse


if __name__ == "__main__":
    main()
