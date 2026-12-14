#!/usr/bin/env python3
"""Pipeline reprodutível de classificação semi-supervisionada de nós em grafo com GCN."""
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
from minitorch import functional as F  # noqa: E402
from minitorch import metrics, nn, optim  # noqa: E402
from minitorch.experiment import ExperimentRun  # noqa: E402
from minitorch.reproducibility import seed_everything  # noqa: E402


def make_community_graph(
    n_per_class: int = 30, n_classes: int = 3, feat_dim: int = 8, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gera grafo de blocos estocásticos sintético (features ruidosas + forte homofilia)."""
    rng = np.random.default_rng(seed)
    n_nodes = n_per_class * n_classes
    labels = np.repeat(np.arange(n_classes, dtype=np.int64), n_per_class)
    centers = rng.normal(0.0, 0.35, size=(n_classes, feat_dim))
    features = centers[labels] + rng.normal(0.0, 1.0, size=(n_nodes, feat_dim))
    src_list, dst_list = [], []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            p = 0.25 if labels[i] == labels[j] else 0.015
            if rng.random() < p:
                src_list.extend([i, j])
                dst_list.extend([j, i])
    edge_index = np.array([src_list, dst_list], dtype=np.int64)
    return features.astype(np.float64), edge_index, labels


class TwoLayerGCN(nn.Module):
    """Rede GCN de duas camadas para classificação de nós."""

    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, rng: np.random.Generator
    ) -> None:
        super().__init__()
        self.conv1 = nn.GCNConv(in_dim, hidden_dim, rng=rng)
        self.conv2 = nn.GCNConv(hidden_dim, out_dim, rng=rng)

    def forward(self, x: mt.Tensor, edge_index: np.ndarray) -> mt.Tensor:
        return self.conv2(F.relu(self.conv1(x, edge_index)), edge_index)


def run(
    *,
    epochs: int = 60,
    seed: int = 42,
    output: Path | str = ROOT / "runs",
    hidden_dim: int = 16,
    learning_rate: float = 0.02,
) -> dict:
    """Executa treino GCN vs baseline MLP e grava artefatos auditáveis."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs deve ser um inteiro >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed deve ser um inteiro >= 0")
    if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 4:
        raise ValueError("hidden_dim deve ser um inteiro >= 4")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or learning_rate <= 0
        or not np.isfinite(learning_rate)
    ):
        raise ValueError("learning_rate deve ser positivo e finito")

    X_np, edge_index, y_np = make_community_graph(seed=seed)
    n_classes = int(y_np.max()) + 1
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []
    for c in range(n_classes):
        idx = rng.permutation(np.flatnonzero(y_np == c))
        train_idx.append(idx[:5])
        val_idx.append(idx[5:10])
        test_idx.append(idx[10:])
    tr, va, te = np.concatenate(train_idx), np.concatenate(val_idx), np.concatenate(test_idx)

    X_t = mt.Tensor(X_np)
    gcn = TwoLayerGCN(X_np.shape[1], hidden_dim, n_classes, rng=np.random.default_rng(seed))
    mlp = nn.Sequential(
        nn.Linear(X_np.shape[1], hidden_dim, rng=np.random.default_rng(seed)),
        nn.ReLU(),
        nn.Linear(hidden_dim, n_classes, rng=np.random.default_rng(seed)),
    )
    seed_everything(seed, gcn)

    opt_gcn = optim.Adam(gcn.parameters(), lr=learning_rate, weight_decay=5e-4)
    opt_mlp = optim.Adam(mlp.parameters(), lr=learning_rate, weight_decay=5e-4)

    for _ in range(epochs):
        opt_gcn.zero_grad()
        loss_g = F.cross_entropy(gcn(X_t, edge_index)[tr], y_np[tr])
        loss_g.backward()
        opt_gcn.step()

        opt_mlp.zero_grad()
        loss_m = F.cross_entropy(mlp(X_t)[tr], y_np[tr])
        loss_m.backward()
        opt_mlp.step()

    gcn.eval()
    mlp.eval()
    with mt.no_grad():
        gcn_logits = gcn(X_t, edge_index).data
        mlp_logits = mlp(X_t).data

    gcn_acc = float(metrics.accuracy(gcn_logits[te], y_np[te]))
    mlp_acc = float(metrics.accuracy(mlp_logits[te], y_np[te]))
    val_acc = float(metrics.accuracy(gcn_logits[va], y_np[va]))
    config = {
        "task": "graph_node_classification",
        "epochs": epochs,
        "seed": seed,
        "hidden_dim": hidden_dim,
        "learning_rate": learning_rate,
        "nodes": int(len(y_np)),
        "edges": int(edge_index.shape[1]),
    }
    with ExperimentRun(output, "graph-node-classification", config, seed=seed) as experiment:
        result = {
            "test_accuracy": gcn_acc,
            "val_accuracy": val_acc,
            "mlp_baseline_accuracy": mlp_acc,
            "beats_mlp_baseline": bool(gcn_acc > mlp_acc),
        }
        experiment.write_json("metrics.json", result)
        mt.save(gcn.state_dict(), experiment.path_for("model.npz"))
        experiment.record_artifact("model.npz")
        experiment.record_artifact("metrics.json")
        return {"run_dir": str(experiment.path), **result}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    args = parser.parse_args(argv)
    res = run(
        epochs=args.epochs,
        seed=args.seed,
        output=args.output,
        hidden_dim=args.hidden_dim,
        learning_rate=args.learning_rate,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
