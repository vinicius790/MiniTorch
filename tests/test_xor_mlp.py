"""Teste obrigatório de CI: MLP resolve XOR (rápido, sem MNIST)."""

from __future__ import annotations

import numpy as np

from minitorch import functional as F
from minitorch import nn, optim
from minitorch.data import DataLoader, TensorDataset
from minitorch.tensor import Tensor


def test_xor_converges():
    rng = np.random.default_rng(0)
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])

    model = nn.Sequential(
        nn.Linear(2, 16),
        nn.ReLU(),
        nn.Linear(16, 2),
    )
    # Seed weights
    for p in model.parameters():
        if p.ndim >= 2:
            lim = np.sqrt(6.0 / (p.shape[0] + p.shape[1]))
            p.data = rng.uniform(-lim, lim, size=p.shape)
        else:
            p.data = np.zeros_like(p.data)

    opt = optim.Adam(model.parameters(), lr=0.05)
    xt = Tensor(X)
    yt = Tensor(y)

    for _ in range(500):
        opt.zero_grad()
        logits = model(xt)
        loss = F.cross_entropy(logits, yt)
        loss.backward()
        opt.step()

    pred = model(xt).data.argmax(axis=1)
    acc = float((pred == y).mean())
    assert acc == 1.0, f"XOR acc={acc}, pred={pred.tolist()}"


def test_dataloader_batches():
    X = np.arange(20).reshape(10, 2).astype(np.float64)
    y = np.arange(10)
    ds = TensorDataset(X, y)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    batches = list(loader)
    assert len(batches) == 3
    assert batches[0][0].shape == (4, 2)
    assert batches[2][0].shape == (2, 2)


def test_sgd_reduces_loss():
    rng = np.random.default_rng(1)
    model = nn.Sequential(nn.Linear(4, 1))
    for p in model.parameters():
        p.data = rng.standard_normal(p.shape) * 0.1

    X = Tensor(rng.standard_normal((16, 4)))
    y = Tensor(rng.standard_normal((16, 1)))
    opt = optim.SGD(model.parameters(), lr=0.1)

    losses = []
    for _ in range(30):
        opt.zero_grad()
        pred = model(X)
        loss = F.mse_loss(pred, y)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]


def test_adam_step():
    p = nn.Parameter(np.array([1.0, 2.0]))
    p.grad = np.array([0.5, -0.5])
    opt = optim.Adam([p], lr=0.1)
    before = p.data.copy()
    opt.step()
    assert not np.allclose(p.data, before)


def test_module_parameters():
    m = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    params = list(m.parameters())
    assert len(params) == 4  # 2 weights + 2 biases
    total = sum(p.data.size for p in params)
    assert total == 3 * 4 + 4 + 4 * 2 + 2
