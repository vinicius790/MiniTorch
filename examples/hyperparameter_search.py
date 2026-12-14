#!/usr/bin/env python3
"""Busca de hiperparâmetros: aleatória e successive halving (``minitorch.tune``).

O objetivo treina uma MLP nas espirais e devolve a acurácia de validação.
Successive halving começa com muitas configurações e poucas épocas, e só as
melhores recebem mais orçamento — gastando bem menos treino que avaliar todas.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import datasets, metrics, models, optim, tune  # noqa: E402

X, Y = datasets.make_spirals(300, noise=0.1, seed=0)
XV, YV = datasets.make_spirals(300, noise=0.1, seed=1)


def objective(cfg: dict, budget: float = 60) -> float:
    model = models.MLP(
        2, [cfg["hidden"]] * cfg["layers"], 3, activation=cfg["act"], rng=np.random.default_rng(0)
    )
    opt = optim.Adam(model.parameters(), lr=cfg["lr"])
    for _ in range(int(budget)):
        opt.zero_grad()
        mt.F.cross_entropy(model(mt.Tensor(X)), Y).backward()
        opt.step()
    model.eval()
    return metrics.accuracy(model(mt.Tensor(XV)), YV)


SPACE = {
    "lr": tune.LogUniform(1e-3, 1e-1),
    "hidden": tune.Choice([8, 16, 32, 64]),
    "layers": tune.IntUniform(1, 3),
    "act": ["relu", "tanh"],
}


def main() -> None:
    rand = tune.random_search(objective, SPACE, n_trials=12, seed=0, mode="max")
    print("Busca aleatória (12 configurações x 60 passos) — 5 melhores:")
    print(rand.table(5))

    sh = tune.successive_halving(
        objective, SPACE, n_configs=18, min_budget=10, max_budget=90, eta=3, seed=1, mode="max"
    )
    spent = sum(t.budget for t in sh.trials)
    print(
        f"\nSuccessive halving: rodadas {sh.extra['rungs']}, {spent:.0f} passos de treino no total"
    )
    print(f"melhor: {sh.best_config}  ->  acurácia {sh.best_score:.3f}")
    assert rand.best_score > 0.9 and sh.best_score > 0.9 and spent < 18 * 90


if __name__ == "__main__":
    main()
