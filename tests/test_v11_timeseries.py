"""Testes de RevIN, decomposição, NLinear, DLinear, PatchTST e métricas de séries."""

from __future__ import annotations

import numpy as np
import pytest

from minitorch import Tensor
from minitorch.autograd import gradcheck
from minitorch.timeseries import (
    DLinear,
    MovingAvgDecomposition,
    NLinear,
    PatchTST,
    RevIN,
    mase,
    pinball_loss,
    smape,
)


def test_revin_and_decomposition_identities():
    rng = np.random.default_rng(0)
    x = Tensor(rng.standard_normal((3, 12, 2)) * 4.0 + 10.0, requires_grad=True)
    revin = RevIN(num_features=2)
    normed = revin(x, mode="norm")
    restored = revin(normed, mode="denorm")
    assert np.allclose(restored.data, x.data, atol=1e-5)

    decomp = MovingAvgDecomposition(kernel_size=5)
    seasonal, trend = decomp(x)
    assert np.allclose((seasonal + trend).data, x.data, atol=1e-12)


def test_timeseries_models_gradcheck():
    rng = np.random.default_rng(1)
    x = Tensor(rng.standard_normal((2, 8, 2)) + 0.5, requires_grad=True)
    revin = RevIN(2)
    assert gradcheck(lambda t: revin(revin(t, "norm"), "denorm"), [x])
    decomp = MovingAvgDecomposition(3)
    assert gradcheck(lambda t: decomp(t)[0], [x])
    nl = NLinear(seq_len=8, pred_len=4, channels=2, individual=True, rng=rng)
    assert gradcheck(lambda t: nl(t), [x])
    dl = DLinear(seq_len=8, pred_len=4, kernel_size=3, channels=2, rng=rng)
    assert gradcheck(lambda t: dl(t), [x])
    ptst = PatchTST(seq_len=8, pred_len=4, channels=2, patch_len=4, stride=2, d_model=8, n_heads=2, n_layers=1, rng=rng)
    assert gradcheck(lambda t: ptst(t), [x])


def test_pinball_smape_mase():
    p = Tensor(np.array([1.5, 2.8, 4.2]), requires_grad=True)
    y = Tensor(np.array([1.0, 3.0, 4.0]))
    assert gradcheck(lambda t: pinball_loss(t, y, quantiles=0.25), [p])

    p_multi = Tensor(np.array([[1.2, 1.8], [2.5, 3.5]]), requires_grad=True)
    y_multi = Tensor(np.array([1.0, 3.0]))
    assert gradcheck(lambda t: pinball_loss(t, y_multi, quantiles=[0.1, 0.9]), [p_multi])

    assert np.isclose(smape([2.0, 4.0], [2.0, 4.0]), 0.0)
    assert np.isclose(smape([0.0, 0.0], [0.0, 0.0]), 0.0)
    # insample=[1, 2, 4, 7] diffs=[1, 2, 3] mean=2; mae(|[8, 10]-[7, 8]|)=1.5 -> mase=0.75
    assert np.isclose(mase([8.0, 10.0], [7.0, 8.0], [1.0, 2.0, 4.0, 7.0], seasonality=1), 0.75)

    with pytest.raises(ValueError):
        MovingAvgDecomposition(kernel_size=4)
    with pytest.raises(ValueError):
        pinball_loss(p, y, quantiles=1.0)
