#!/usr/bin/env python3
"""Checkpoint completo: salva modelo + otimizador em .npz, recarrega e retoma o treino.

O arquivo é um ZIP de arrays NumPy (sem pickle): seguro de carregar.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import nn, optim  # noqa: E402


def make_model() -> nn.Module:
    rng = np.random.default_rng(0)
    return nn.Sequential(nn.Linear(2, 16, rng=rng), nn.ReLU(), nn.Linear(16, 4, rng=rng))


def train_steps(model: nn.Module, opt: optim.Optimizer, X: mt.Tensor, y: np.ndarray, n: int):
    for _ in range(n):
        opt.zero_grad()
        mt.F.cross_entropy(model(X), y).backward()
        opt.step()


def main() -> bool:
    X_np, y = mt.datasets.make_blobs(n_samples=200, centers=4, seed=0)
    X = mt.Tensor(X_np)
    model = make_model()
    opt = optim.Adam(model.parameters(), lr=0.01)
    train_steps(model, opt, X, y, 20)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = {f"model.{k}": v for k, v in model.state_dict().items()}
        ckpt.update({f"optim.{k}": v for k, v in opt.state_dict().items()})
        path = mt.save(ckpt, Path(tmp) / "checkpoint.npz")
        print(f"checkpoint salvo: {path.name} ({path.stat().st_size} bytes, {len(ckpt)} arrays)")
        loaded = mt.load(path)

    restored = make_model()
    restored.load_state_dict({k[6:]: v for k, v in loaded.items() if k.startswith("model.")})
    opt2 = optim.Adam(restored.parameters(), lr=0.01)
    opt2.load_state_dict({k[6:]: v for k, v in loaded.items() if k.startswith("optim.")})

    with mt.no_grad():
        same_output = np.allclose(model(X).data, restored(X).data)
    # retomar o treino nos dois deve produzir exatamente os mesmos pesos
    train_steps(model, opt, X, y, 5)
    train_steps(restored, opt2, X, y, 5)
    same_resume = all(
        np.allclose(a.data, b.data) for a, b in zip(model.parameters(), restored.parameters())
    )
    print(f"saídas idênticas após carregar: {same_output}")
    print(f"treino retomado idêntico:        {same_resume}")
    print(f"acurácia: {mt.metrics.accuracy(restored(X), y) * 100:.1f}%")
    assert same_output and same_resume
    return True


if __name__ == "__main__":
    main()
