#!/usr/bin/env python3
"""Exploração vs. aproveitamento: ε-guloso, UCB1 e amostragem de Thompson.

O arrependimento acumulado (quanto se perdeu por não puxar sempre o melhor
braço) cresce devagar nas boas estratégias.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minitorch import rl  # noqa: E402


def main() -> None:
    steps = 2000
    print(f"10 braços, {steps} rodadas (média de 5 bandits):")
    results = {}
    for strategy in ("epsilon", "ucb", "thompson"):
        regrets = [
            rl.run_bandit(rl.MultiArmedBandit(10, seed=s), steps, strategy, seed=s)["regret"][-1]
            for s in range(5)
        ]
        results[strategy] = float(np.mean(regrets))
    random_regret = float(
        np.mean(
            [
                steps * (b.means.max() - b.means.mean())
                for b in (rl.MultiArmedBandit(10, seed=s) for s in range(5))
            ]
        )
    )
    scale = 40 / random_regret
    for name, value in [("aleatório", random_regret)] + list(results.items()):
        print(f"  {name:>9}: {value:8.1f}  {'#' * max(1, int(value * scale))}")
    assert all(v < 0.25 * random_regret for v in results.values())


if __name__ == "__main__":
    main()
