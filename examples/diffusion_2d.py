#!/usr/bin/env python3
"""Modelo de difusão (DDPM) gerando pontos 2-D, com amostragem DDPM e DDIM.

Uma ``TimeMLP`` aprende a prever o ruído adicionado aos dados em cada passo t;
a amostragem parte de ruído puro e remove o ruído passo a passo. O DDIM usa
poucos passos e é determinístico.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import datasets, optim  # noqa: E402
from minitorch.diffusion import GaussianDiffusion, TimeMLP  # noqa: E402


def mean_nearest_distance(samples: np.ndarray, data: np.ndarray) -> float:
    d = np.sqrt(((samples[:, None, :] - data[None, :, :]) ** 2).sum(-1))
    return float(d.min(axis=1).mean())


def main() -> None:
    X, _ = datasets.make_moons(1000, noise=0.04, seed=0)
    X = (X - X.mean(0)) / X.std(0)
    model = TimeMLP(2, hidden=96, time_dim=16, n_layers=3, rng=np.random.default_rng(0))
    diff = GaussianDiffusion(model, timesteps=50, schedule="cosine")
    opt = optim.Adam(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(0)
    for step in range(700):
        batch = X[rng.integers(0, len(X), size=256)]
        opt.zero_grad()
        loss = diff.loss(mt.Tensor(batch), rng=rng)
        loss.backward()
        opt.step()
        if step % 175 == 0:
            print(f"passo {step:3d}  perda = {loss.item():.4f}")
    ddpm = diff.sample(400, rng=np.random.default_rng(1))
    ddim = diff.ddim_sample(400, steps=20, rng=np.random.default_rng(2), clip_denoised=(-3.0, 3.0))
    noise = np.random.default_rng(3).standard_normal((400, 2))
    d_noise = mean_nearest_distance(noise, X)
    d_ddpm = mean_nearest_distance(ddpm, X)
    d_ddim = mean_nearest_distance(ddim, X)
    print("\ndistância média ao ponto de dados mais próximo:")
    print(f"  ruído gaussiano: {d_noise:.3f}")
    print(f"  DDPM (50 passos): {d_ddpm:.3f}")
    print(f"  DDIM (20 passos): {d_ddim:.3f}")
    assert d_ddpm < 0.5 * d_noise and d_ddim < 0.5 * d_noise


if __name__ == "__main__":
    main()
