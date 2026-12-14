#!/usr/bin/env python3
"""Fluxo normalizador (RealNVP) aprendendo a densidade das "duas luas".

O fluxo é uma bijeção com log-determinante exato, então ``log_prob`` é a
log-verossimilhança **exata** dos dados — treinamos minimizando a NLL e depois
amostramos invertendo o fluxo a partir de ruído gaussiano.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import datasets, optim  # noqa: E402
from minitorch.flows import RealNVP  # noqa: E402


def ascii_density(points: np.ndarray, width: int = 40, height: int = 12) -> str:
    h, _, _ = np.histogram2d(
        points[:, 1], points[:, 0], bins=(height, width), range=[[-2.5, 2.5], [-2.5, 2.5]]
    )
    chars = " .:*#"
    levels = np.minimum(
        (h / max(h.max(), 1) * (len(chars) - 1)).round().astype(int), len(chars) - 1
    )
    return "\n".join("".join(chars[v] for v in row) for row in levels[::-1])


def main() -> None:
    X, _ = datasets.make_moons(512, noise=0.06, seed=0)
    X = (X - X.mean(0)) / X.std(0)
    flow = RealNVP(2, n_layers=6, hidden=32, rng=np.random.default_rng(0))
    opt = optim.Adam(flow.parameters(), lr=5e-3)
    data = mt.Tensor(X)
    start = -flow.log_prob(data).mean().item()
    for step in range(200):
        opt.zero_grad()
        nll = -flow.log_prob(data).mean()
        nll.backward()
        opt.step()
        if step % 50 == 0:
            print(f"passo {step:3d}  NLL = {nll.item():.3f}")
    print(f"NLL inicial {start:.3f} -> final {nll.item():.3f} nats")
    samples = flow.sample(1500, rng=np.random.default_rng(1))
    print("\namostras do fluxo:")
    print(ascii_density(samples))
    assert nll.item() < start - 0.7


if __name__ == "__main__":
    main()
