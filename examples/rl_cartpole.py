#!/usr/bin/env python3
"""Equilibrando o CartPole com gradiente de política (REINFORCE) e A2C.

O ambiente é simulado em NumPy (equações do pêndulo invertido). A política
aleatória aguenta ~20 passos; os agentes aprendem a equilibrar por centenas.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minitorch import nn, rl  # noqa: E402


def mlp(n_in: int, n_out: int, seed: int) -> nn.Sequential:
    rng = np.random.default_rng(seed)
    return nn.Sequential(nn.Linear(n_in, 64, rng=rng), nn.Tanh(), nn.Linear(64, n_out, rng=rng))


def main() -> None:
    env = rl.CartPole()
    rand_rng = np.random.default_rng(0)
    random_mean, _ = rl.evaluate(env, lambda o: int(rand_rng.integers(2)), episodes=20, seed=0)
    print(f"política aleatória: {random_mean:.1f} passos em média")

    agent = rl.REINFORCE(
        mlp(4, 2, 0), baseline=mlp(4, 1, 1), lr=1e-2, gamma=0.99, rng=np.random.default_rng(0)
    )
    returns = agent.train(env, 200, seed=0)
    for start in range(0, 200, 50):
        print(
            f"REINFORCE episódios {start:3d}-{start + 49:3d}: média {np.mean(returns[start : start + 50]):6.1f}"
        )

    venv = rl.VectorEnv([lambda: rl.CartPole() for _ in range(8)])
    a2c = rl.A2C(mlp(4, 2, 2), mlp(4, 1, 3), lr=3e-3, n_steps=16, rng=np.random.default_rng(0))
    finished = a2c.train(venv, 250, seed=0)
    print(
        f"A2C (8 ambientes): {len(finished)} episódios; últimos 20 com média {np.mean(finished[-20:]):.1f}"
    )
    greedy, _ = rl.evaluate(env, lambda o: int(a2c.act(o, greedy=True)[0]), episodes=5, seed=100)
    print(f"A2C guloso: {greedy:.1f} passos em média")
    assert np.mean(returns[-20:]) > 4 * random_mean and np.mean(finished[-20:]) > 4 * random_mean


if __name__ == "__main__":
    main()
