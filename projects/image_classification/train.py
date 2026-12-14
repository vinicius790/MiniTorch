#!/usr/bin/env python3
"""Classificação de pequenas imagens NCHW com Conv2d e pooling global."""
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


def build_model(seed: int) -> nn.Module:
    rng = np.random.default_rng(seed)
    return nn.Sequential(
        nn.Conv2d(1, 12, kernel_size=3, padding=1, rng=rng), nn.ReLU(),
        nn.Conv2d(12, 20, kernel_size=3, padding=1, rng=rng), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(20, 3, rng=rng),
    )


def run(*, epochs: int = 18, seed: int = 7, output: Path | str = ROOT / "runs") -> dict:
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs deve ser um inteiro >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed deve ser um inteiro >= 0")
    X, y = mt.datasets.make_shapes(n_samples=450, size=12, noise=0.04, seed=seed)
    indices = np.random.default_rng(seed).permutation(len(y))
    n_test, n_val = 68, 68
    test_idx, val_idx, train_idx = indices[:n_test], indices[n_test:n_test+n_val], indices[
        n_test+n_val:
    ]
    train_loader = data.DataLoader(
        data.TensorDataset(X[train_idx], y[train_idx]), batch_size=24, shuffle=True, seed=seed
    )
    val_loader = data.DataLoader(data.TensorDataset(X[val_idx], y[val_idx]), batch_size=48)
    test_loader = data.DataLoader(data.TensorDataset(X[test_idx], y[test_idx]), batch_size=48)
    model = build_model(seed)
    seed_everything(seed, model)
    config = {"task": "image_classification", "dataset": "make_shapes", "shape": [1, 12, 12],
              "classes": list(mt.datasets.SHAPE_CLASSES), "epochs": epochs, "seed": seed, "batch_size": 24}
    with ExperimentRun(output, "image-classification-cnn", config, seed=seed) as experiment:
        callbacks = [
            EarlyStopping("val_loss", patience=6),
            JSONLLogger(experiment.path_for("metrics.jsonl"), "image-classification-cnn"),
            TrainingCheckpoint(experiment.path_for("checkpoint.npz"), every=1,
                               extra={"classes": list(mt.datasets.SHAPE_CLASSES)}),
        ]
        trainer = Trainer(
            model,
            optim.Adam(model.parameters(), lr=0.006),
            nn.CrossEntropyLoss(),
            metrics={"accuracy": metrics.accuracy},
            callbacks=callbacks,
            grad_clip_norm=5.0,
        )
        history = trainer.fit(train_loader, epochs=epochs, val_loader=val_loader)
        model.eval()
        predictions, targets = [], []
        with mt.no_grad():
            for xb, yb in test_loader:
                predictions.append(model(mt.Tensor(xb)).data)
                targets.append(np.asarray(yb))
        logits, target = np.concatenate(predictions), np.concatenate(targets)
        report = metrics.precision_recall_f1(logits, target)
        result = {"test_accuracy": float(metrics.accuracy(logits, target)),
                  "macro_f1": float(report["f1"]),
                  "confusion_matrix": np.asarray(metrics.confusion_matrix(logits, target, num_classes=3)).tolist(),
                  "best_val_loss": float(min(history["val_loss"])),
                  "best_val_epoch": trainer.history.best("val_loss", "min")[0]}
        experiment.write_json("metrics.json", result)
        mt.save(model.state_dict(), experiment.path_for("model.npz"))
        for artifact in ("checkpoint.npz", "model.npz", "metrics.json", "metrics.jsonl"):
            experiment.record_artifact(artifact)
        return {"run_dir": str(experiment.path), **result}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--seed", type=int, default=7)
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
