#!/usr/bin/env python3
"""Experimento reproduzível de Q-learning tabular em GridWorld."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from minitorch import rl  # noqa: E402
from minitorch.experiment import ExperimentRun  # noqa: E402


def _render(env: rl.GridWorld, q: np.ndarray) -> str:
    arrows = "^>v<"
    lines = []
    for row in range(env.size):
        cells = []
        for col in range(env.size):
            cell = (row, col)
            if cell == env.goal:
                cells.append("G")
            elif cell in env.pits:
                cells.append("X")
            else:
                cells.append(arrows[int(np.argmax(q[row * env.size + col]))])
        lines.append(" ".join(cells))
    return "\n".join(lines) + "\n"


def run(*, episodes: int = 500, seed: int = 31, output: Path | str = ROOT / "runs") -> dict:
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes deve ser um inteiro >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed deve ser um inteiro >= 0")
    env = rl.GridWorld(size=5, pits=[(1, 1), (1, 3), (3, 2)], max_steps=60)
    config = {"task": "q_learning_gridworld", "size": 5, "episodes": episodes, "seed": seed,
              "alpha": 0.45, "gamma": 0.96, "epsilon": 0.18,
              "pits": [[1, 1], [1, 3], [3, 2]], "max_steps": 60}
    with ExperimentRun(output, "q-learning-gridworld", config, seed=seed) as experiment:
        q, returns = rl.q_learning(env, episodes=episodes, alpha=0.45, gamma=0.96,
                                   epsilon=0.18, seed=seed)
        policy = rl.greedy_policy(q)
        mean_return, std_return = rl.evaluate(env, policy, episodes=30, seed=seed + episodes + 1)
        policy_text = _render(env, q)
        result = {"mean_eval_return": mean_return, "std_eval_return": std_return,
                  "mean_last_20_training_returns": float(np.mean(returns[-20:])),
                  "episodes": episodes, "states": int(q.shape[0]), "actions": int(q.shape[1]),
                  "policy": policy_text}
        np.savez_compressed(experiment.path_for("q_table.npz"), q_values=q)
        experiment.write_json(
            "metrics.json", {key: value for key, value in result.items() if key != "policy"}
        )
        experiment.path_for("policy.txt").write_text(policy_text, encoding="utf-8")
        experiment.write_json("training_returns.json", {"returns": returns})
        for artifact in ("q_table.npz", "metrics.json", "policy.txt", "training_returns.json"):
            experiment.record_artifact(artifact)
        return {"run_dir": str(experiment.path), **result}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args(argv)
    result = run(episodes=args.episodes, seed=args.seed, output=args.output)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "policy"},
            indent=2,
            ensure_ascii=False,
        )
    )
    print("\nPolítica aprendida:\n" + result["policy"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
