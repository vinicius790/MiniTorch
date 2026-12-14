#!/usr/bin/env python3
"""Demonstra Adafactor e a economia de estado em parâmetros matriciais."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minitorch import optim  # noqa: E402
from minitorch.tensor import Tensor  # noqa: E402


def main(steps: int = 80) -> None:
    rng = np.random.default_rng(40)
    weight = Tensor(rng.normal(size=(32, 48)), requires_grad=True)
    optimizer = optim.Adafactor([weight], lr=0.03, scale_parameter=False, relative_step=False)
    target = np.full(weight.shape, 0.25)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = ((weight - target) ** 2).mean()
        loss.backward()
        optimizer.step()
    state = optimizer.state[0]
    factored_values = state["exp_avg_sq_row"].size + state["exp_avg_sq_col"].size
    dense_values = weight.data.size
    print("loss:", f"{loss.item():.6f}")
    print("segundo momento fatorado:", factored_values, "vs denso:", dense_values)
    assert np.isfinite(loss.item()) and factored_values < dense_values


if __name__ == "__main__":
    main()
