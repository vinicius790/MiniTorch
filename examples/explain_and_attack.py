#!/usr/bin/env python3
"""Explicabilidade e robustez de uma CNN nas formas sintéticas.

* Grad-CAM mostra onde a rede "olha" (desenhado em ASCII ao lado da imagem).
* Integrated Gradients satisfaz a completude: soma das atribuições = f(x) − f(0).
* FGSM e PGD (perturbações de no máximo ε por pixel) derrubam a acurácia, e um
  pouco de treino adversarial recupera parte da robustez.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import adversarial, datasets, explain, nn, optim  # noqa: E402


def make_cnn() -> tuple:
    rng = np.random.default_rng(0)
    conv = nn.Conv2d(1, 8, 3, padding=1, rng=rng)
    net = nn.Sequential(
        conv, nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(8 * 36, 3, rng=rng)
    )
    return net, conv


def fit(net, X, y, steps: int, adv_eps: float = 0.0) -> None:
    opt = optim.Adam(net.parameters(), lr=0.01)
    rng = np.random.default_rng(0)
    for _ in range(steps):
        xb = X
        if adv_eps:
            xb = np.concatenate(
                [X, adversarial.pgd(net, X, y, adv_eps, steps=3, clip=(0, 1), rng=rng)]
            )
        yb = np.concatenate([y, y]) if adv_eps else y
        net.train()
        opt.zero_grad()
        mt.F.cross_entropy(net(mt.Tensor(xb)), yb).backward()
        opt.step()


def side_by_side(img: np.ndarray, cam: np.ndarray) -> str:
    shades = " .:-=+*#%@"
    rows = []
    for a, b in zip(img, cam):
        left = "".join("#" if v > 0.5 else "." for v in a)
        right = "".join(shades[min(int(v * (len(shades) - 1)), len(shades) - 1)] for v in b)
        rows.append(f"{left}   {right}")
    return "\n".join(rows)


def accuracy(net, X, y) -> float:
    net.eval()
    return float((net(mt.Tensor(X)).data.argmax(1) == y).mean())


def main() -> None:
    X, y = datasets.make_shapes(240, size=12, seed=0)
    Xt, yt = datasets.make_shapes(120, size=12, seed=1)
    net, conv = make_cnn()
    fit(net, X, y, 60)
    clean = accuracy(net, Xt, yt)
    print(f"acurácia limpa: {clean:.3f}")

    cam = explain.grad_cam(net, conv, Xt[:1])
    print(f"\nimagem (classe {datasets.SHAPE_CLASSES[yt[0]]})   Grad-CAM")
    print(side_by_side(Xt[0, 0], cam[0]))

    attr, delta = explain.integrated_gradients(net, Xt[:8], steps=400, return_delta=True)
    print(f"\nIntegrated Gradients: erro de completude máximo = {np.abs(delta).max():.2e}")

    eps = 0.15
    fgsm_acc = adversarial.adversarial_accuracy(net, Xt, yt, "fgsm", epsilon=eps, clip=(0, 1))
    pgd_acc = adversarial.adversarial_accuracy(
        net, Xt, yt, "pgd", epsilon=eps, steps=10, clip=(0, 1), rng=np.random.default_rng(0)
    )
    print(f"\nsob ataque (eps = {eps}): FGSM {fgsm_acc:.3f} | PGD {pgd_acc:.3f}")

    robust, _ = make_cnn()
    fit(robust, X, y, 60, adv_eps=eps)
    robust_pgd = adversarial.adversarial_accuracy(
        robust, Xt, yt, "pgd", epsilon=eps, steps=10, clip=(0, 1), rng=np.random.default_rng(0)
    )
    print(f"com treino adversarial: limpa {accuracy(robust, Xt, yt):.3f} | PGD {robust_pgd:.3f}")
    assert clean > 0.9 and pgd_acc <= fgsm_acc < clean and np.abs(delta).max() < 0.02
    assert robust_pgd > pgd_acc


if __name__ == "__main__":
    main()
