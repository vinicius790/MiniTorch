#!/usr/bin/env python3
"""Train a small native MiniTorch model on one synthetic corpus task.

The defaults are intentionally bounded (2 epochs, 2,048 train examples) so this
is a demonstrator, not a performance or accuracy benchmark.  Use --samples 0 to
consume each complete split.  Runs are recorded with ExperimentRun manifests.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, metrics, nn, optim  # noqa: E402
from minitorch import functional as F  # noqa: E402
from minitorch.experiment import ExperimentRun  # noqa: E402
from minitorch.reproducibility import seed_everything  # noqa: E402
from minitorch.training import EarlyStopping, JSONLLogger, Trainer, TrainingCheckpoint  # noqa: E402

DEFAULT_CORPUS = ROOT / "benchmark_data" / "generated"


def _load_split(
    corpus: Path,
    dataset_name: str,
    split: str,
    sample_limit: int,
) -> tuple[np.ndarray, np.ndarray]:
    base = corpus / dataset_name
    X = np.load(base / f"{split}_X.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(base / f"{split}_y.npy", mmap_mode="r", allow_pickle=False)
    if len(X) != len(y):
        raise ValueError(f"X/y desalinhados no split {dataset_name}/{split}")
    count = len(X) if sample_limit == 0 else min(len(X), sample_limit)
    return X[:count], y[:count]


def build_task(
    dataset_name: str,
    seed: int,
    *,
    input_features: int,
    output_features: int,
    image_channels: int = 3,
    num_classes: int = 10,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    if dataset_name == "tabular_regression":
        model = nn.Sequential(
            nn.Linear(input_features, 96, rng=rng),
            nn.ReLU(),
            nn.Linear(96, output_features, rng=rng),
        )
        return model, F.mse_loss, {"mse": metrics.mean_squared_error}
    if dataset_name == "sequence_forecasting":
        model = nn.Sequential(
            nn.Linear(input_features, 128, rng=rng),
            nn.GELU(),
            nn.Linear(128, output_features, rng=rng),
        )
        return model, F.mse_loss, {"mse": metrics.mean_squared_error}
    if dataset_name == "vision_classification":
        model = nn.Sequential(
            nn.Conv2d(image_channels, 16, 3, padding=1, rng=rng),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, padding=1, rng=rng),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(24, num_classes, rng=rng),
        )
        return model, nn.CrossEntropyLoss(), {"accuracy": metrics.accuracy}
    raise ValueError(f"dataset desconhecido: {dataset_name}")


def train(
    corpus: Path = DEFAULT_CORPUS,
    *,
    dataset_name: str = "tabular_regression",
    epochs: int = 2,
    batch_size: int = 128,
    sample_limit: int = 2048,
    seed: int = 20261201,
    prefetch: int = 0,
    output: Path = ROOT / "runs",
) -> dict[str, Any]:
    for name, value in (("epochs", epochs), ("batch_size", batch_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} deve ser inteiro positivo")
    for name, value in (("sample_limit", sample_limit), ("prefetch", prefetch), ("seed", seed)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} deve ser inteiro não negativo")

    corpus = corpus.expanduser().resolve()
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("schema do corpus não suportado")
    X_train, y_train = _load_split(corpus, dataset_name, "train", sample_limit)
    X_val, y_val = _load_split(corpus, dataset_name, "validation", sample_limit)
    X_test, y_test = _load_split(corpus, dataset_name, "test", sample_limit)

    if dataset_name == "sequence_forecasting":
        X_train = X_train.reshape(len(X_train), -1)
        X_val = X_val.reshape(len(X_val), -1)
        X_test = X_test.reshape(len(X_test), -1)
        y_train = y_train.reshape(len(y_train), -1)
        y_val = y_val.reshape(len(y_val), -1)
        y_test = y_test.reshape(len(y_test), -1)
    if dataset_name == "vision_classification":
        X_train = np.asarray(X_train, dtype=np.float32) / np.float32(255.0)
        X_val = np.asarray(X_val, dtype=np.float32) / np.float32(255.0)
        X_test = np.asarray(X_test, dtype=np.float32) / np.float32(255.0)

    model, loss_fn, metric_fns = build_task(
        dataset_name,
        seed,
        input_features=int(np.prod(X_train.shape[1:])),
        output_features=int(np.prod(y_train.shape[1:])) if y_train.ndim > 1 else 1,
        image_channels=int(X_train.shape[1]) if dataset_name == "vision_classification" else 3,
        num_classes=10,
    )
    seed_everything(seed, model)
    train_loader = data.DataLoader(
        data.TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        prefetch=prefetch,
    )
    val_loader = data.DataLoader(
        data.TensorDataset(X_val, y_val), batch_size=max(batch_size, 128), prefetch=prefetch
    )
    test_loader = data.DataLoader(
        data.TensorDataset(X_test, y_test), batch_size=max(batch_size, 128)
    )
    config = {
        "dataset": dataset_name,
        "corpus_profile": manifest.get("profile"),
        "corpus_seed": manifest.get("seed"),
        "samples": {
            "train": len(X_train),
            "validation": len(X_val),
            "test": len(X_test),
        },
        "epochs": epochs,
        "batch_size": batch_size,
        "sample_limit_per_split": sample_limit,
        "seed": seed,
        "prefetch": prefetch,
        "model": type(model).__name__,
    }

    with ExperimentRun(output, f"benchmark-{dataset_name}", config, seed=seed) as run:
        checkpoint_path = run.path_for("checkpoint.npz")
        callbacks = [
            EarlyStopping("val_loss", patience=max(2, min(5, epochs)), restore_best_weights=True),
            JSONLLogger(run.path_for("metrics.jsonl"), f"benchmark-{dataset_name}"),
            TrainingCheckpoint(checkpoint_path, every=1),
        ]
        trainer = Trainer(
            model,
            optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4),
            loss_fn,
            metrics=metric_fns,
            callbacks=callbacks,
            grad_clip_norm=5.0,
        )
        history = trainer.fit(train_loader, epochs=epochs, val_loader=val_loader)
        test_metrics = trainer.evaluate(test_loader)
        mt.save(model.state_dict(), run.path_for("model.npz"))
        result = {
            "task": dataset_name,
            "best_validation_loss": float(min(history["val_loss"])),
            "test": {name: float(value) for name, value in test_metrics.items()},
            "epochs_completed": len(history["loss"]),
            "global_steps": trainer.global_step,
        }
        run.write_json("result.json", result)
        for name in ("checkpoint.npz", "model.npz", "metrics.jsonl", "result.json"):
            run.record_artifact(name)
        return {"run_dir": str(run.path), **result}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument(
        "--dataset",
        choices=("tabular_regression", "sequence_forecasting", "vision_classification"),
        default="tabular_regression",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--samples", type=int, default=2048, help="0 usa o split inteiro")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--prefetch", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    result = train(
        args.corpus,
        dataset_name=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        sample_limit=args.samples,
        seed=args.seed,
        prefetch=args.prefetch,
        output=args.output,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
