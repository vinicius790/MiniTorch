#!/usr/bin/env python3
"""Transformer do zero: Embedding + codificação posicional + self-attention multi-cabeça.

Tarefa: dada uma sequência de inteiros, prever o **maior** deles. Cada posição
precisa "olhar" para todas as outras — exatamente o que a atenção faz. Um
encoder de uma camada chega a ~100% em poucas épocas.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, nn, optim  # noqa: E402

SEQ_LEN, VOCAB, D_MODEL = 6, 8, 32


def make_data(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    X = rng.integers(0, VOCAB, size=(n, SEQ_LEN))
    return X, X.max(axis=1)


class MaxTokenTransformer(nn.Module):
    def __init__(self, rng: np.random.Generator) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, D_MODEL, rng=rng)
        self.pos = nn.PositionalEncoding(D_MODEL, max_len=64, batch_first=True)
        self.encoder = nn.TransformerEncoderLayer(
            D_MODEL, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True, rng=rng
        )
        self.head = nn.Linear(D_MODEL, VOCAB, rng=rng)

    def forward(self, tokens: mt.Tensor) -> mt.Tensor:
        h = self.encoder(self.pos(self.embed(tokens)))  # (N, L, D)
        return self.head(h.mean(axis=1))  # média sobre a sequência → logits (N, VOCAB)


def main(epochs: int = 8) -> float:
    rng = np.random.default_rng(0)
    X_train, y_train = make_data(1200, rng)
    X_test, y_test = make_data(500, rng)
    loader = data.DataLoader(
        data.TensorDataset(X_train, y_train), batch_size=64, shuffle=True, seed=0
    )
    model = MaxTokenTransformer(np.random.default_rng(1))
    opt = optim.Adam(model.parameters(), lr=5e-3)
    print(f"parâmetros: {model.num_parameters():,}")

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = mt.F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        if epoch % 2 == 0:
            print(f"época {epoch}  loss={loss.item():.4f}")

    model.eval()
    with mt.no_grad():
        logits = model(mt.Tensor(X_test, dtype=np.int64))
    acc = mt.metrics.accuracy(logits, y_test)
    preds = logits.argmax(axis=1).tolist()
    for seq, pred in list(zip(X_test.tolist(), preds))[:3]:
        print(f"{seq} -> previsto {pred} (maior = {max(seq)})")
    print(f"acurácia de teste: {acc * 100:.1f}%")
    assert acc >= 0.95, f"acurácia baixa: {acc:.3f}"
    return acc


if __name__ == "__main__":
    main()
