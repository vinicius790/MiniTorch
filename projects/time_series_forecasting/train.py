#!/usr/bin/env python3
"""Previsão de um passo à frente com LSTM e avaliação contra baseline ingênuo."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, metrics, nn, optim  # noqa: E402
from minitorch.experiment import ExperimentRun  # noqa: E402
from minitorch.reproducibility import seed_everything  # noqa: E402
from minitorch.training import EarlyStopping, JSONLLogger, Trainer, TrainingCheckpoint  # noqa: E402


class Forecaster(nn.Module):
    def __init__(self, hidden: int, seed: int) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        self.lstm = nn.LSTM(1, hidden, batch_first=True, rng=rng)
        self.head = nn.Linear(hidden, 1, rng=rng)

    def forward(self, x: mt.Tensor) -> mt.Tensor:
        _, (hidden, _) = self.lstm(x)
        return self.head(hidden[-1])


def run(*, epochs: int = 25, seed: int = 11, output: Path | str = ROOT / "runs") -> dict:
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs deve ser um inteiro >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed deve ser um inteiro >= 0")
    X, y = mt.datasets.make_sine_sequences(n_sequences=240, seq_len=16, noise=0.015, seed=seed)
    order = np.random.default_rng(seed).permutation(len(y))
    train_idx, val_idx, test_idx = order[:168], order[168:204], order[204:]
    train_loader = data.DataLoader(
        data.TensorDataset(X[train_idx], y[train_idx]), batch_size=24, shuffle=True, seed=seed
    )
    val_loader = data.DataLoader(data.TensorDataset(X[val_idx], y[val_idx]), batch_size=36)
    model = Forecaster(hidden=20, seed=seed)
    seed_everything(seed, model)
    config = {"task": "time_series_forecasting", "dataset": "make_sine_sequences", "seq_len": 16,
              "hidden_size": 20, "epochs": epochs, "seed": seed, "split": [168, 36, 36]}
    with ExperimentRun(output, "lstm-time-series", config, seed=seed) as experiment:
        trainer = Trainer(
            model, optim.Adam(model.parameters(), lr=0.012), mt.F.mse_loss,
            metrics={"mse": metrics.mean_squared_error},
            callbacks=[EarlyStopping("val_loss", patience=7),
                       JSONLLogger(experiment.path_for("metrics.jsonl"), "lstm-time-series"),
                       TrainingCheckpoint(experiment.path_for("checkpoint.npz"), every=epochs)],
            grad_clip_norm=1.0,
        )
        history = trainer.fit(train_loader, epochs=epochs, val_loader=val_loader)
        model.eval()
        with mt.no_grad():
            predictions = model(mt.Tensor(X[test_idx])).data
        target = y[test_idx]
        test_mse = float(metrics.mean_squared_error(predictions, target))
        naive_mse = float(metrics.mean_squared_error(X[test_idx, -1, :], target))
        result = {"test_mse": test_mse, "naive_last_value_mse": naive_mse,
                  "beats_naive_baseline": bool(test_mse < naive_mse),
                  "best_val_loss": float(min(history["val_loss"])),
                  "best_val_epoch": trainer.history.best("val_loss", "min")[0]}
        experiment.write_json("metrics.json", result)
        mt.save(model.state_dict(), experiment.path_for("model.npz"))
        for artifact in ("checkpoint.npz", "model.npz", "metrics.json", "metrics.jsonl"):
            experiment.record_artifact(artifact)
        return {"run_dir": str(experiment.path), **result}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args(argv)
    print(
        json.dumps(
            run(epochs=args.epochs, seed=args.seed, output=args.output),
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
