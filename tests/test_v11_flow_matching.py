"""Testes de odeint, NeuralODEBlock, VelocityMLP e ConditionalFlowMatching."""

from __future__ import annotations

import math

import numpy as np
import pytest

from minitorch import Tensor, optim
from minitorch.autograd import gradcheck
from minitorch.flow_matching import (
    ConditionalFlowMatching,
    NeuralODEBlock,
    VelocityMLP,
    odeint,
    odeint_trajectory,
)
from minitorch.nn.linear import Linear


def test_odeint_accuracy_order():
    y0 = Tensor(np.array([1.0, 0.0]))
    exact = np.array([math.cos(1.0), -math.sin(1.0)])

    def osc(_t: Tensor, y: Tensor) -> Tensor:
        return Tensor(np.array([[0.0, 1.0], [-1.0, 0.0]])) @ y

    err_euler = float(np.linalg.norm(odeint(osc, y0, (0.0, 1.0), steps=10, method="euler").data - exact))
    err_mid = float(np.linalg.norm(odeint(osc, y0, (0.0, 1.0), steps=10, method="midpoint").data - exact))
    err_rk4 = float(np.linalg.norm(odeint(osc, y0, (0.0, 1.0), steps=10, method="rk4").data - exact))
    assert err_rk4 < 1e-6
    assert err_rk4 < err_mid < err_euler

    traj = odeint_trajectory(osc, y0, [0.0, 0.5, 1.0], method="rk4")
    assert traj.shape == (3, 2)


def test_odeint_and_neural_ode_gradcheck():
    rng = np.random.default_rng(5)
    lin = Linear(3, 3, rng=rng)
    block = NeuralODEBlock(lin, t_span=(0.0, 0.5), steps=3, method="rk4", autonomous=True)
    x = Tensor(rng.standard_normal((2, 3)), requires_grad=True)
    assert gradcheck(lambda t: block(t), [x])


def test_conditional_flow_matching_analytic_and_training():
    cfm = ConditionalFlowMatching(sigma_min=0.0)
    mu = np.array([3.0, -2.0])
    const_field = lambda x, _t: Tensor(np.broadcast_to(mu, x.shape).copy(), dtype=x.data.dtype)
    samples = cfm.sample(const_field, (200, 2), steps=10, method="midpoint", rng=np.random.default_rng(0))
    assert np.allclose(samples.data.mean(axis=0), mu, atol=0.25)
    inv = cfm.encode(const_field, samples, steps=10, method="midpoint")
    assert np.allclose(inv.data + mu, samples.data, atol=1e-6)

    rng = np.random.default_rng(2)
    model = VelocityMLP(dim=2, hidden_dim=16, depth=2, rng=rng)
    opt = optim.Adam(model.parameters(), lr=2e-2)
    x1 = Tensor(rng.normal(2.0, 0.2, size=(32, 2)))
    losses = []
    for step in range(25):
        opt.zero_grad()
        loss = cfm.loss(model, x1, rng=np.random.default_rng(step))
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]


def test_flow_matching_validation():
    with pytest.raises(ValueError):
        odeint(lambda _t, y: y, Tensor([1.0]), method="invalido")
    with pytest.raises(ValueError):
        ConditionalFlowMatching(sigma_min=1.0)
