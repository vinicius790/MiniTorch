#!/usr/bin/env python3
"""Otimização além do Adam: LBFGS, SAM e médias de pesos (SWA/EMA).

1. Regressão logística com lote inteiro: LBFGS (quase-Newton) chega ao ótimo em
   poucas avaliações, enquanto o Adam precisa de centenas de passos.
2. SAM procura mínimos planos; Lookahead estabiliza o Adam.
3. ``AveragedModel`` (SWA) faz a média dos pesos do fim do treino.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import datasets, metrics, models, nn, optim  # noqa: E402
from minitorch.optim.swa_utils import SWALR, AveragedModel  # noqa: E402


def logistic_problem():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    w_true = np.array([1.5, -2.0, 0.5, 0.0, 1.0])
    y = (X @ w_true + 0.5 * rng.normal(size=400) > 0).astype(np.int64)
    return mt.Tensor(X), y


def fit(opt_name: str, X: mt.Tensor, y: np.ndarray) -> tuple:
    model = nn.Linear(5, 2, rng=np.random.default_rng(0))
    if opt_name == "lbfgs":
        opt = optim.LBFGS(model.parameters(), line_search_fn="armijo", max_iter=50)

        def closure():
            opt.zero_grad()
            loss = mt.F.cross_entropy(model(X), y)
            loss.backward()
            return loss

        for _ in range(3):
            opt.step(closure)
        return mt.F.cross_entropy(model(X), y).item(), opt.func_evals
    opt = optim.Adam(model.parameters(), lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        loss = mt.F.cross_entropy(model(X), y)
        loss.backward()
        opt.step()
    return loss.item(), 300


def train_classifier(kind: str) -> float:
    X, y = datasets.make_moons(300, noise=0.3, seed=1)
    Xt, yt = datasets.make_moons(1000, noise=0.3, seed=2)
    model = models.MLP(2, [64, 64], 2, rng=np.random.default_rng(0))
    X_t = mt.Tensor(X)

    def closure():
        opt.zero_grad()
        loss = mt.F.cross_entropy(model(X_t), y)
        loss.backward()
        return loss

    if kind == "sam":
        opt = optim.SAM(model.parameters(), optim.SGD, rho=0.05, lr=0.1, momentum=0.9)
        for _ in range(250):
            opt.step(closure)
        return metrics.accuracy(model(mt.Tensor(Xt)), yt)
    base = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    opt = optim.Lookahead(base, k=5, alpha=0.5) if kind == "lookahead" else base
    swa = AveragedModel(model)
    sched = SWALR(base, swa_lr=0.05, anneal_epochs=20)
    for step in range(250):
        if kind == "lookahead":
            opt.step(closure)
        else:
            closure()
            opt.step()
        if kind == "swa" and step >= 150:
            swa.update_parameters(model)
            sched.step()
    final = swa if kind == "swa" else model
    return metrics.accuracy(final(mt.Tensor(Xt)), yt)


def main() -> None:
    X, y = logistic_problem()
    for name in ("lbfgs", "adam"):
        loss, evals = fit(name, X, y)
        print(f"{name:>5}: perda {loss:.5f} com {evals} avaliações da função")
    loss_lbfgs, evals = fit("lbfgs", X, y)
    loss_adam, _ = fit("adam", X, y)
    assert loss_lbfgs <= loss_adam + 1e-4 and evals < 300

    print("\nAcurácia de teste nas luas ruidosas:")
    accs = {}
    for kind in ("sgd", "sam", "lookahead", "swa"):
        accs[kind] = train_classifier(kind)
        print(f"  {kind:>9}: {accs[kind]:.3f}")
    assert min(accs.values()) > 0.8


if __name__ == "__main__":
    main()
