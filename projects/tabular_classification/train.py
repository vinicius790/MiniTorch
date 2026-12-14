#!/usr/bin/env python3
"""Pipeline reprodutível de classificação tabular, pronto para adaptação a CSVs."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, metrics, nn, optim  # noqa: E402
from minitorch.experiment import ExperimentRun  # noqa: E402
from minitorch.reproducibility import seed_everything  # noqa: E402
from minitorch.training import EarlyStopping, JSONLLogger, Trainer, TrainingCheckpoint  # noqa: E402


def load_numeric_csv(path: Path, target_column: int = -1) -> Tuple[np.ndarray, np.ndarray]:
    """Lê CSV numérico com cabeçalho; rejeita dados ausentes e colunas inválidas."""
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    if len(rows) < 3:
        raise ValueError("CSV precisa de cabeçalho e pelo menos duas linhas de dados")
    header, body = rows[0], rows[1:]
    width = len(header)
    if width < 2 or any(len(row) != width for row in body):
        raise ValueError("CSV deve ser retangular e conter ao menos uma feature e um alvo")
    column = target_column if target_column >= 0 else width + target_column
    if not 0 <= column < width:
        raise ValueError(f"target_column fora do intervalo: {target_column}")
    try:
        values = np.asarray([[float(cell) for cell in row] for row in body], dtype=np.float64)
    except ValueError as exc:
        raise ValueError("CSV deve conter somente valores numéricos e sem células vazias") from exc
    if not np.isfinite(values).all():
        raise ValueError("CSV contém NaN ou infinito; faça o tratamento explicitamente")
    labels_float = values[:, column]
    if not np.equal(labels_float, np.floor(labels_float)).all():
        raise ValueError("o alvo deve conter rótulos inteiros")
    y = labels_float.astype(np.int64)
    classes = np.unique(y)
    expected = np.arange(classes.size)
    if not np.array_equal(classes, expected):
        raise ValueError(
            f"rótulos devem ser consecutivos a partir de zero; encontrados {classes.tolist()}"
        )
    X = np.delete(values, column, axis=1)
    return X, y


def _split_indices(y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Divide por classe para que treino/validação/teste representem cada rótulo."""
    labels = np.unique(y)
    if len(y) < 15 or any(np.count_nonzero(y == label) < 3 for label in labels):
        raise ValueError("são necessárias ao menos 3 amostras por classe e 15 no total")
    rng = np.random.default_rng(seed)
    train_parts, val_parts, test_parts = [], [], []
    for label in labels:
        indices = rng.permutation(np.flatnonzero(y == label))
        n_test = max(1, int(round(len(indices) * 0.15)))
        n_val = max(1, int(round(len(indices) * 0.15)))
        if n_test + n_val >= len(indices):
            n_test, n_val = 1, 1
        test_parts.append(indices[:n_test])
        val_parts.append(indices[n_test : n_test + n_val])
        train_parts.append(indices[n_test + n_val :])
    train = rng.permutation(np.concatenate(train_parts))
    validation = rng.permutation(np.concatenate(val_parts))
    test = rng.permutation(np.concatenate(test_parts))
    return train, validation, test


def build_model(n_features: int, n_classes: int, seed: int) -> nn.Module:
    rng = np.random.default_rng(seed)
    return nn.Sequential(
        nn.Linear(n_features, 48, rng=rng), nn.Tanh(),
        nn.Linear(48, 32, rng=rng), nn.ReLU(),
        nn.Linear(32, n_classes, rng=rng),
    )


def run(
    *, epochs: int = 40, seed: int = 42, output: Path | str = ROOT / "runs",
    csv_path: Optional[Path | str] = None, target_column: int = -1, learning_rate: float = 0.01,
) -> dict:
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs deve ser um inteiro >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed deve ser um inteiro >= 0")
    if isinstance(target_column, bool) or not isinstance(target_column, int):
        raise ValueError("target_column deve ser um índice inteiro")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or learning_rate <= 0
        or not np.isfinite(learning_rate)
    ):
        raise ValueError("learning_rate deve ser positivo e finito")
    if csv_path is None:
        X, y = mt.datasets.make_moons(n_samples=600, noise=0.16, seed=seed)
        source = "make_moons synthetic"
    else:
        X, y = load_numeric_csv(Path(csv_path), target_column)
        source = str(Path(csv_path).resolve())
    train_idx, val_idx, test_idx = _split_indices(y, seed)
    mean, std = X[train_idx].mean(axis=0), X[train_idx].std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    X = ((X - mean) / std).astype(np.float64)
    n_classes = int(y.max()) + 1
    model = build_model(X.shape[1], n_classes, seed)
    seed_everything(seed, model)
    train_loader = data.DataLoader(
        data.TensorDataset(X[train_idx], y[train_idx]), batch_size=32, shuffle=True, seed=seed
    )
    val_loader = data.DataLoader(data.TensorDataset(X[val_idx], y[val_idx]), batch_size=64)
    test_loader = data.DataLoader(data.TensorDataset(X[test_idx], y[test_idx]), batch_size=64)
    config = {
        "task": "tabular_classification", "source": source, "samples": int(len(y)),
        "features": int(X.shape[1]), "classes": n_classes, "epochs": epochs,
        "seed": seed, "learning_rate": learning_rate, "batch_size": 32,
        "split": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
    }
    with ExperimentRun(output, "tabular-classification", config, seed=seed) as experiment:
        checkpoint = experiment.path_for("best-training.npz")
        callbacks = [
            EarlyStopping("val_loss", patience=8, restore_best_weights=True),
            JSONLLogger(experiment.path_for("metrics.jsonl"), "tabular-classification"),
            TrainingCheckpoint(
                checkpoint,
                every=1,
                extra={"normalization_mean": mean.tolist(), "normalization_std": std.tolist()},
            ),
        ]
        trainer = Trainer(
            model, optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4),
            nn.CrossEntropyLoss(), metrics={"accuracy": metrics.accuracy},
            callbacks=callbacks, grad_clip_norm=5.0,
        )
        history = trainer.fit(train_loader, epochs=epochs, val_loader=val_loader)
        model.eval()
        logits_parts, target_parts = [], []
        with mt.no_grad():
            for xb, yb in test_loader:
                logits_parts.append(model(mt.Tensor(xb)).data)
                target_parts.append(np.asarray(yb))
        logits, target = np.concatenate(logits_parts), np.concatenate(target_parts)
        report = metrics.precision_recall_f1(logits, target)
        result = {
            "test_accuracy": float(metrics.accuracy(logits, target)),
            "macro_precision": float(report["precision"]),
            "macro_recall": float(report["recall"]),
            "macro_f1": float(report["f1"]),
            "confusion_matrix": np.asarray(metrics.confusion_matrix(logits, target, num_classes=n_classes)).tolist(),
            "best_val_epoch": trainer.history.best("val_loss", "min")[0],
            "best_val_loss": float(min(history["val_loss"])),
        }
        experiment.write_json("metrics.json", result)
        mt.save(model.state_dict(), experiment.path_for("model.npz"))
        experiment.record_artifact("model.npz")
        experiment.record_artifact("best-training.npz")
        experiment.record_artifact("metrics.json")
        experiment.record_artifact("metrics.jsonl")
        return {"run_dir": str(experiment.path), **result}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--csv", type=Path, help="CSV numérico com cabeçalho; alvo na última coluna por padrão"
    )
    parser.add_argument("--target-column", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    args = parser.parse_args(argv)
    result = run(epochs=args.epochs, seed=args.seed, output=args.output, csv_path=args.csv,
                 target_column=args.target_column, learning_rate=args.learning_rate)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
