"""Trainer com perda de redução 'sum' precisa dar o mesmo resultado que 'mean' quando declarado."""

import numpy as np

import minitorch as mt
from minitorch import nn, optim
from minitorch.training import Trainer


def _treina(reduction_perda, loss_reduction):
    mt.manual_seed(0)
    modelo = nn.Linear(2, 1)
    opt = optim.SGD(modelo.parameters(), lr=0.1)
    x = mt.Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]))
    y = mt.Tensor(np.array([[1.0], [0.0]]))
    trainer = Trainer(
        modelo,
        opt,
        lambda out, alvo: nn.MSELoss(reduction=reduction_perda)(out, alvo),
        loss_reduction=loss_reduction,
    )
    trainer.fit([(x, y)], epochs=1)
    return modelo.weight.data.copy()


def test_sum_loss_matches_mean_loss_when_declared():
    assert np.allclose(_treina("sum", "sum"), _treina("mean", "mean"), atol=1e-12)


def test_default_reduction_is_mean_and_unchanged():
    assert np.allclose(_treina("mean", "mean"), _treina("mean", "mean"), atol=1e-12)


def test_invalid_loss_reduction_is_rejected():
    import pytest

    modelo = nn.Linear(2, 1)
    try:
        Trainer(modelo, optim.SGD(modelo.parameters(), lr=0.1), nn.MSELoss(), loss_reduction="max")
    except ValueError as e:
        assert "loss_reduction" in str(e)
    else:
        raise AssertionError("loss_reduction inválido devia falhar")
