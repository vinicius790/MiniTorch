#!/usr/bin/env python3
"""Exemplo clássico: MLP resolve XOR com MiniTorch."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minitorch import functional as F
from minitorch import nn, optim
from minitorch.tensor import Tensor


def main() -> None:
    X = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]], requires_grad=False)
    y = Tensor([0, 1, 1, 0], requires_grad=False)  # classes 0/1

    rng = np.random.default_rng(0)  # init reprodutível: o exemplo sempre converge igual
    model = nn.Sequential(
        nn.Linear(2, 8, rng=rng),
        nn.ReLU(),
        nn.Linear(8, 2, rng=rng),
    )
    opt = optim.Adam(model.parameters(), lr=0.05)

    for epoch in range(400):
        opt.zero_grad()
        logits = model(X)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        if (epoch + 1) % 100 == 0:
            pred = logits.data.argmax(axis=1)
            acc = (pred == y.data).mean()
            print(f"epoch {epoch + 1:3d}  loss={loss.item():.4f}  acc={acc * 100:.0f}%")

    logits = model(X)
    pred = logits.data.argmax(axis=1)
    print("Predições XOR:", pred.tolist())
    print("Alvos:        ", y.data.astype(int).tolist())
    assert (pred == y.data).all(), "XOR não convergiu"
    print("OK — XOR resolvido.")


if __name__ == "__main__":
    main()
