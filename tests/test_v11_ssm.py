"""Testes de SelectiveSSM e SparseMoE."""

from __future__ import annotations

import numpy as np
import pytest

from minitorch import Tensor
from minitorch.autograd import gradcheck
from minitorch.nn.ssm import SelectiveSSM, SparseMoE


def test_selective_ssm_causality_and_step_equivalence():
    rng = np.random.default_rng(7)
    ssm = SelectiveSSM(d_model=4, d_state=3, expand=2, rng=rng)
    x_np = rng.standard_normal((2, 5, 4))
    y_full = ssm(Tensor(x_np)).data

    # Mudar futuro (t >= 3) não afeta passado (t < 3)
    x_mod = x_np.copy()
    x_mod[:, 3:, :] += 5.0
    y_mod = ssm(Tensor(x_mod)).data
    assert np.allclose(y_full[:, :3, :], y_mod[:, :3, :], atol=1e-10)

    # Equivalência exata entre forward completo e inferência passo a passo
    state = None
    step_outs = []
    for t in range(x_np.shape[1]):
        yt, state = ssm.step(Tensor(x_np[:, t, :]), state)
        step_outs.append(yt.data)
    y_step = np.stack(step_outs, axis=1)
    assert np.allclose(y_full, y_step, atol=1e-10)


def test_selective_ssm_gradcheck():
    rng = np.random.default_rng(1)
    ssm = SelectiveSSM(d_model=3, d_state=2, expand=2, rng=rng)
    x = Tensor(rng.standard_normal((2, 3, 3)), requires_grad=True)
    assert gradcheck(lambda t: ssm(t), [x])


def test_sparse_moe_forward_aux_loss_and_grad():
    rng = np.random.default_rng(3)
    moe = SparseMoE(d_model=4, d_ff=8, num_experts=3, top_k=2, shared_expert=True, rng=rng)
    x = Tensor(rng.standard_normal((2, 3, 4)), requires_grad=True)
    out = moe(x)
    assert out.shape == (2, 3, 4)
    assert moe.last_aux_loss is not None
    assert moe.last_expert_counts is not None and moe.last_expert_counts.sum() == 12
    loss = (out * out).mean() + moe.last_aux_loss
    loss.backward()
    assert x.grad is not None and np.all(np.isfinite(x.grad))


def test_ssm_and_moe_validation():
    with pytest.raises(ValueError):
        SelectiveSSM(d_model=0)
    with pytest.raises(ValueError):
        SparseMoE(d_model=4, d_ff=8, num_experts=2, top_k=3)
