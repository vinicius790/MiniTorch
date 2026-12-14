#!/usr/bin/env python3
"""Inferência variacional com o truque da reparametrização (``distributions``).

Modelo: μ ~ N(0, 2²) e dados x_i ~ N(μ, 1). A posterior exata é gaussiana
(conjugação), então dá para conferir o resultado. Ajustamos q(μ) = N(m, s²)
maximizando a ELBO = E_q[log p(x|μ)] − KL(q ‖ prior), estimada com amostras
``rsample`` (o gradiente atravessa a amostragem).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import distributions as D  # noqa: E402
from minitorch import optim  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(1.7, 1.0, size=40)
    prior = D.Normal(0.0, 2.0)

    # posterior exata: precisão = 1/4 + n, média = soma(x) / precisão
    prec = 1 / 4 + len(data)
    exact_mean, exact_std = data.sum() / prec, 1 / np.sqrt(prec)

    m = mt.Tensor(np.array(0.0), requires_grad=True)
    log_s = mt.Tensor(np.array(0.0), requires_grad=True)
    opt = optim.Adam([m, log_s], lr=0.05)
    x = mt.Tensor(data)
    for step in range(600):
        q = D.Normal(m, log_s.exp())
        mu = q.rsample((32,), rng=rng)  # (32,) amostras reparametrizadas
        loglik = D.Normal(mu.reshape(32, 1), 1.0).log_prob(x).sum(axis=1).mean()
        elbo = loglik - D.kl_divergence(q, prior)
        opt.zero_grad()
        (-elbo).backward()
        opt.step()
        if step % 150 == 0:
            print(f"passo {step:3d}  ELBO = {elbo.item():9.3f}")
    s = float(np.exp(log_s.item()))
    print(f"\nq(mu):     média {m.item():.4f}  desvio {s:.4f}")
    print(f"exata:     média {exact_mean:.4f}  desvio {exact_std:.4f}")
    assert abs(m.item() - exact_mean) < 0.03 and abs(s - exact_std) < 0.03


if __name__ == "__main__":
    main()
