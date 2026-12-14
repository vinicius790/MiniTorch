#!/usr/bin/env python3
"""Pipeline reprodutível de detecção não supervisionada de anomalias com Autoencoder."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, metrics, models, optim  # noqa: E402
from minitorch.experiment import ExperimentRun  # noqa: E402
from minitorch.reproducibility import seed_everything  # noqa: E402


def make_anomaly_dataset(
    n_normal_train: int = 240,
    n_normal_val: int = 80,
    n_normal_test: int = 80,
    n_anomalies: int = 40,
    dim: int = 8,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gera variedade normal de baixa dimensão (rank 2) + anomalias fora do subespaço."""
    rng = np.random.default_rng(seed)
    basis = rng.normal(0.0, 1.0, size=(2, dim))

    def _sample_normal(n: int) -> np.ndarray:
        z = rng.normal(0.0, 1.0, size=(n, 2))
        raw = z @ basis + rng.normal(0.0, 0.08, size=(n, dim))
        return 1.0 / (1.0 + np.exp(-raw))

    x_train = _sample_normal(n_normal_train)
    x_val = _sample_normal(n_normal_val)
    x_test_norm = _sample_normal(n_normal_test)
    # Anomalias deslocadas na direção ortogonal ao subespaço normal, mapeadas em (0, 1)
    _, _, vt = np.linalg.svd(basis, full_matrices=True)
    ortho = vt[2:4]
    raw_anom = rng.normal(0.0, 1.0, size=(n_anomalies, 2)) @ ortho * 2.0
    x_anom = 1.0 / (1.0 + np.exp(-raw_anom))
    x_test = np.concatenate([x_test_norm, x_anom], axis=0)
    y_test = np.concatenate(
        [np.zeros(n_normal_test, dtype=np.int64), np.ones(n_anomalies, dtype=np.int64)]
    )
    return x_train, x_val, x_test, y_test


def _recon_error(model: models.Autoencoder, x: np.ndarray) -> np.ndarray:
    with mt.no_grad():
        rec = model(mt.Tensor(x)).data
    return np.mean((x - rec) ** 2, axis=1)


def run(
    *,
    epochs: int = 30,
    seed: int = 42,
    output: Path | str = ROOT / "runs",
    latent_dim: int = 2,
    learning_rate: float = 0.01,
    quantile: float = 0.95,
) -> dict:
    """Treina Autoencoder apenas em amostras normais e avalia ROC-AUC em teste misto."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs deve ser um inteiro >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed deve ser um inteiro >= 0")
    if isinstance(latent_dim, bool) or not isinstance(latent_dim, int) or latent_dim < 1:
        raise ValueError("latent_dim deve ser um inteiro >= 1")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or learning_rate <= 0
        or not np.isfinite(learning_rate)
    ):
        raise ValueError("learning_rate deve ser positivo e finito")
    if (
        isinstance(quantile, bool)
        or not isinstance(quantile, (int, float))
        or not (0.5 < float(quantile) < 1.0)
    ):
        raise ValueError("quantile deve estar estritamente em (0.5, 1.0)")

    x_train, x_val, x_test, y_test = make_anomaly_dataset(seed=seed)
    model = models.Autoencoder(
        in_features=x_train.shape[1],
        hidden=16,
        latent=latent_dim,
        rng=np.random.default_rng(seed),
    )
    seed_everything(seed, model)
    loader = data.DataLoader(data.TensorDataset(x_train), batch_size=32, shuffle=True, seed=seed)
    opt = optim.Adam(model.parameters(), lr=learning_rate)
    for _ in range(epochs):
        for (xb,) in loader:
            t = mt.Tensor(xb)
            opt.zero_grad()
            loss = mt.F.mse_loss(model(t), t)
            loss.backward()
            opt.step()

    model.eval()
    val_scores = _recon_error(model, x_val)
    threshold = float(np.quantile(val_scores, quantile))
    test_scores = _recon_error(model, x_test)
    preds = (test_scores > threshold).astype(np.int64)

    mean_vec = x_train.mean(axis=0)
    baseline_scores = np.linalg.norm(x_test - mean_vec, axis=1)
    roc_auc = float(metrics.roc_auc_score(y_test, test_scores))
    baseline_auc = float(metrics.roc_auc_score(y_test, baseline_scores))
    pr_f1 = metrics.precision_recall_f1(preds, y_test)
    config = {
        "task": "anomaly_autoencoder",
        "epochs": epochs,
        "seed": seed,
        "latent_dim": latent_dim,
        "learning_rate": learning_rate,
        "quantile": quantile,
    }
    with ExperimentRun(output, "anomaly-autoencoder", config, seed=seed) as experiment:
        result = {
            "roc_auc": roc_auc,
            "baseline_auc": baseline_auc,
            "beats_centroid_baseline": bool(roc_auc > baseline_auc),
            "threshold": threshold,
            "f1": float(pr_f1["f1"]),
        }
        experiment.write_json("metrics.json", result)
        mt.save(model.state_dict(), experiment.path_for("model.npz"))
        experiment.record_artifact("model.npz")
        experiment.record_artifact("metrics.json")
        return {"run_dir": str(experiment.path), **result}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--latent-dim", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--quantile", type=float, default=0.95)
    args = parser.parse_args(argv)
    res = run(
        epochs=args.epochs,
        seed=args.seed,
        output=args.output,
        latent_dim=args.latent_dim,
        learning_rate=args.learning_rate,
        quantile=args.quantile,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
