#!/usr/bin/env python3
"""GAN em uma dimensão: o gerador aprende a imitar N(3, 0.5²) a partir de ruído.

Dois modelos competem: o discriminador D tenta separar amostras reais das
falsas; o gerador G tenta enganá-lo. Mostra ``detach()`` (não propagar o
gradiente de D para G no passo de D), dois otimizadores e BCE com logits.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import nn, optim  # noqa: E402

REAL_MEAN, REAL_STD, NOISE, BATCH = 3.0, 0.5, 4, 64


def main(steps: int = 1500) -> tuple:
    g = np.random.default_rng(2)
    G = nn.Sequential(nn.Linear(NOISE, 16, rng=g), nn.ReLU(), nn.Linear(16, 1, rng=g))
    D = nn.Sequential(nn.Linear(1, 16, rng=g), nn.LeakyReLU(0.2), nn.Linear(16, 1, rng=g))
    opt_g = optim.Adam(G.parameters(), lr=2e-3, betas=(0.5, 0.999))
    opt_d = optim.Adam(D.parameters(), lr=2e-3, betas=(0.5, 0.999))
    ones, zeros = np.ones((BATCH, 1)), np.zeros((BATCH, 1))
    bce = mt.F.binary_cross_entropy_with_logits

    for step in range(1, steps + 1):
        real = mt.Tensor(g.normal(REAL_MEAN, REAL_STD, (BATCH, 1)))
        fake = G(mt.Tensor(g.standard_normal((BATCH, NOISE))))
        # 1) discriminador: reais → 1, falsos → 0 (detach: não treina G aqui)
        opt_d.zero_grad()
        loss_d = bce(D(real), ones) + bce(D(fake.detach()), zeros)
        loss_d.backward()
        opt_d.step()
        # 2) gerador: quer que D diga 1 para os falsos
        opt_g.zero_grad()
        loss_g = bce(D(fake), ones)
        loss_g.backward()
        opt_g.step()
        if step % 500 == 0:
            print(f"passo {step:4d}  perda_D={loss_d.item():.3f}  perda_G={loss_g.item():.3f}")

    with mt.no_grad():
        samples = G(mt.Tensor(g.standard_normal((5000, NOISE)))).data.ravel()
    mean, std = float(samples.mean()), float(samples.std())
    print(f"gerado: média={mean:.3f} desvio={std:.3f}  (alvo: {REAL_MEAN}, {REAL_STD})")
    hist, edges = np.histogram(samples, bins=12, range=(1.0, 5.0))
    for count, left in zip(hist, edges):
        print(f"{left:4.1f} | {'#' * int(60 * count / hist.max())}")
    assert abs(mean - REAL_MEAN) < 0.25 and 0.2 < std < 1.0, "a GAN não convergiu"
    return mean, std


if __name__ == "__main__":
    main()
