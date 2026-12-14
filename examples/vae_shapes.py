#!/usr/bin/env python3
"""Autoencoder variacional nas formas sintéticas (quadrado, cruz, anel), em ASCII.

Treina um VAE (encoder → μ, log σ² → reparametrização → decoder) e mostra uma
imagem original, sua reconstrução e uma forma **gerada** do zero a partir de
z ~ N(0, I).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, models, optim  # noqa: E402

SIZE = 12


def ascii_image(img: np.ndarray) -> list:
    chars = " .:-=+*#%@"
    return ["".join(chars[min(int(v * 10), 9)] for v in row) for row in img.reshape(SIZE, SIZE)]


def main(epochs: int = 20) -> float:
    X, _ = mt.datasets.make_shapes(600, size=SIZE, seed=0)
    X = X.reshape(len(X), -1)
    vae = models.VAE(SIZE * SIZE, 64, 4, rng=np.random.default_rng(0))
    opt = optim.Adam(vae.parameters(), lr=3e-3)
    loader = data.DataLoader(data.TensorDataset(X), batch_size=64, shuffle=True, seed=0)

    history = []
    for epoch in range(1, epochs + 1):
        vae.train()
        total = 0.0
        for (xb,) in loader:
            opt.zero_grad()
            logits, mu, logvar = vae(xb)
            loss = models.VAE.loss(logits, xb.data, mu, logvar)
            loss.backward()
            opt.step()
            total += loss.item() * xb.shape[0]
        history.append(total / len(X))
        if epoch % 5 == 0:
            print(f"época {epoch:3d}  -ELBO por imagem={history[-1]:.2f}")

    vae.eval()
    with mt.no_grad():
        recon = vae.decode(vae.encode(mt.Tensor(X[:1]))[0]).data[0]
    generated = vae.sample(1, rng=np.random.default_rng(3))[0]
    print("\noriginal       reconstrução   gerada")
    for a, b, c in zip(ascii_image(X[0]), ascii_image(recon), ascii_image(generated)):
        print(f"{a}   {b}   {c}")
    assert history[-1] < 0.7 * history[0], "o VAE deveria reduzir bem a perda"
    return history[-1]


if __name__ == "__main__":
    main()
