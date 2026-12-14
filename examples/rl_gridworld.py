#!/usr/bin/env python3
"""Aprendizado por reforço tabular e profundo no GridWorld.

Q-learning (tabela) e DQN (rede + replay + rede-alvo + Double DQN) aprendem o
caminho mais curto até a meta desviando dos buracos. A política aprendida é
desenhada com setas.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minitorch import nn, rl  # noqa: E402

ARROWS = "^>v<"
PITS = [(1, 1), (1, 3), (3, 2)]


def draw(env: rl.GridWorld, action_of) -> str:
    rows = []
    for r in range(env.size):
        line = ""
        for c in range(env.size):
            cell = (r, c)
            if cell == env.goal:
                line += " G"
            elif cell in env.pits:
                line += " O"
            else:
                line += " " + ARROWS[action_of(r * env.size + c)]
        rows.append(line)
    return "\n".join(rows)


def main() -> None:
    env = rl.GridWorld(size=5, pits=PITS)
    q, returns = rl.q_learning(env, episodes=400, epsilon=0.2, seed=0)
    print("Q-learning (política gulosa):")
    print(draw(env, lambda s: int(np.argmax(q[s]))))
    mean, _ = rl.evaluate(env, rl.greedy_policy(q), episodes=5)
    print(f"retorno médio: {mean:.2f} (ótimo: {1 - 0.01 * (env.shortest_path_length() - 1):.2f})")

    onehot = rl.GridWorld(size=5, pits=PITS, obs_type="onehot", max_steps=40)
    rng = np.random.default_rng(0)
    net = nn.Sequential(nn.Linear(25, 64, rng=rng), nn.ReLU(), nn.Linear(64, 4, rng=rng))
    agent = rl.DQN(
        net,
        4,
        (25,),
        lr=3e-3,
        gamma=0.95,
        batch_size=32,
        learning_starts=200,
        target_update=150,
        epsilon=(1.0, 0.05, 3000),
        rng=rng,
    )
    agent.train(onehot, 4000, seed=0)
    eye = np.eye(25)
    print("\nDQN (política gulosa):")
    print(draw(onehot, lambda s: agent.act(eye[s], epsilon=0.0)))
    dqn_mean, _ = rl.evaluate(onehot, lambda o: agent.act(o, epsilon=0.0), episodes=5)
    print(f"retorno médio: {dqn_mean:.2f}")
    assert mean > 0.9 and dqn_mean > 0.9


if __name__ == "__main__":
    main()
