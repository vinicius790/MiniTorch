#!/usr/bin/env python3
"""Redes de grafos: detectar comunidades num grafo de blocos estocásticos.

Os atributos dos nós são muito ruidosos (uma MLP sozinha erra bastante), mas as
arestas ligam principalmente nós da mesma comunidade. GCN e GAT agregam os
vizinhos e recuperam as comunidades com só 10% dos rótulos.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import datasets, nn, optim  # noqa: E402


class GNN(nn.Module):
    def __init__(self, kind: str, rng: np.random.Generator) -> None:
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            self.l1, self.l2 = nn.Linear(8, 16, rng=rng), nn.Linear(16, 4, rng=rng)
        elif kind == "gcn":
            self.l1, self.l2 = nn.GCNConv(8, 16, rng=rng), nn.GCNConv(16, 4, rng=rng)
        else:
            self.l1, self.l2 = (
                nn.GATConv(8, 8, heads=2, rng=rng),
                nn.GATConv(16, 4, heads=1, rng=rng),
            )

    def forward(self, x: mt.Tensor, edge_index: np.ndarray) -> mt.Tensor:
        if self.kind == "mlp":
            return self.l2(mt.F.relu(self.l1(x)))
        return self.l2(mt.F.elu(self.l1(x, edge_index)), edge_index)


def main() -> None:
    X, ei, y = datasets.make_sbm((50, 50, 50, 50), p_in=0.15, p_out=0.01, feature_noise=2.5, seed=0)
    rng = np.random.default_rng(0)
    train = np.zeros(len(y), dtype=bool)
    for c in range(4):  # 5 nós rotulados por comunidade
        train[rng.choice(np.nonzero(y == c)[0], 5, replace=False)] = True
    print(f"nós: {len(y)} | arestas: {ei.shape[1] // 2} | rótulos de treino: {train.sum()}")
    accs = {}
    for kind in ("mlp", "gcn", "gat"):
        model = GNN(kind, np.random.default_rng(1))
        opt = optim.Adam(model.parameters(), lr=0.02, weight_decay=5e-4)
        idx = np.nonzero(train)[0]
        for _ in range(150):
            opt.zero_grad()
            mt.F.cross_entropy(model(mt.Tensor(X), ei)[idx], y[train]).backward()
            opt.step()
        pred = model(mt.Tensor(X), ei).data.argmax(1)
        accs[kind] = float((pred[~train] == y[~train]).mean())
        print(f"{kind.upper():>4}: acurácia nos nós não rotulados = {accs[kind]:.3f}")
    assert accs["gcn"] > accs["mlp"] + 0.2 and accs["gat"] > accs["mlp"] + 0.2


if __name__ == "__main__":
    main()
