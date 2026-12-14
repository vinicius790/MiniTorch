#!/usr/bin/env python3
"""Classificação de grafos inteiros com GIN e pooling global.

Ciclos, estrelas e caminhos de tamanhos variados, todos com o mesmo atributo
em cada nó: só a **estrutura** distingue as classes. Os grafos de um lote são
unidos num grafo desconexo (``batch_graphs``) e resumidos por média e máximo.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import datasets, nn, optim  # noqa: E402
from minitorch.nn.graph import batch_graphs, global_max_pool, global_mean_pool  # noqa: E402

NAMES = ("ciclo", "estrela", "caminho")


class GIN(nn.Module):
    def __init__(self, rng: np.random.Generator) -> None:
        super().__init__()
        self.c1 = nn.GINConv(
            nn.Sequential(nn.Linear(1, 32, rng=rng), nn.ReLU(), nn.Linear(32, 32, rng=rng))
        )
        self.c2 = nn.GINConv(nn.Sequential(nn.Linear(32, 32, rng=rng), nn.ReLU()))
        self.head = nn.Linear(64, 3, rng=rng)

    def forward(self, x: np.ndarray, ei: np.ndarray, batch: np.ndarray, n: int) -> mt.Tensor:
        h = self.c2(mt.F.relu(self.c1(mt.Tensor(x), ei)), ei)
        pooled = mt.cat([global_mean_pool(h, batch, n), global_max_pool(h, batch, n)], axis=1)
        return self.head(pooled)


def main() -> None:
    train_graphs, y = datasets.make_graph_classification(150, seed=0)
    test_graphs, yt = datasets.make_graph_classification(60, min_nodes=10, max_nodes=20, seed=1)
    x, ei, batch = batch_graphs(train_graphs)
    xt, eit, bt = batch_graphs(test_graphs)
    model = GIN(np.random.default_rng(0))
    opt = optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(100):
        opt.zero_grad()
        loss = mt.F.cross_entropy(model(x, ei, batch, len(y)), y)
        loss.backward()
        opt.step()
        if epoch % 25 == 0:
            print(f"época {epoch:3d}  perda = {loss.item():.4f}")
    pred = model(xt, eit, bt, len(yt)).data.argmax(1)
    acc = float((pred == yt).mean())
    print(f"acurácia em grafos MAIORES que os de treino (10-20 nós): {acc:.3f}")
    for c, name in enumerate(NAMES):
        print(f"  {name:>8}: {float((pred[yt == c] == c).mean()):.2f}")
    assert acc > 0.9


if __name__ == "__main__":
    main()
