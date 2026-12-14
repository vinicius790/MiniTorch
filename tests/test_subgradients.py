"""Contrato explícito de subgradientes em pontos não diferenciáveis."""

from __future__ import annotations

import numpy as np

from minitorch.tensor import Tensor


def _grad(fn, values):
    x = Tensor(np.asarray(values, dtype=np.float64), requires_grad=True)
    fn(x).sum().backward()
    return x.grad


def test_relu_and_abs_choose_zero_subgradient_at_zero():
    values = np.array([-2.0, 0.0, 3.0])
    assert np.array_equal(_grad(lambda x: x.relu(), values), [0.0, 0.0, 1.0])
    assert np.array_equal(_grad(lambda x: x.abs(), values), [-1.0, 0.0, 1.0])


def test_clamp_passes_gradient_including_boundaries():
    values = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    expected = np.array([0.0, 1.0, 1.0, 1.0, 0.0])
    assert np.array_equal(_grad(lambda x: x.clamp(-1.0, 1.0), values), expected)


def test_reduction_max_and_min_split_ties_equally():
    values = np.array([4.0, 4.0, 1.0, -2.0])
    maximum = Tensor(values, requires_grad=True)
    maximum.max().backward()
    assert np.array_equal(maximum.grad, [0.5, 0.5, 0.0, 0.0])

    minimum = Tensor(values, requires_grad=True)
    minimum.min().backward()
    assert np.array_equal(minimum.grad, [0.0, 0.0, 0.0, 1.0])


def test_elementwise_maximum_and_minimum_split_ties_between_operands():
    a = Tensor([2.0, 2.0, 1.0], requires_grad=True)
    b = Tensor([2.0, 1.0, 2.0], requires_grad=True)
    a.maximum(b).sum().backward()
    assert np.array_equal(a.grad, [0.5, 1.0, 0.0])
    assert np.array_equal(b.grad, [0.5, 0.0, 1.0])

    c = Tensor([2.0, 2.0, 1.0], requires_grad=True)
    d = Tensor([2.0, 1.0, 2.0], requires_grad=True)
    c.minimum(d).sum().backward()
    assert np.array_equal(c.grad, [0.5, 0.0, 1.0])
    assert np.array_equal(d.grad, [0.5, 1.0, 0.0])
