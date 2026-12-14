"""Testes unitários de operações de Tensor."""

from __future__ import annotations

import numpy as np

from minitorch import functional as F
from minitorch import nn, optim
from minitorch.tensor import Tensor


def test_shapes_and_ops():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    assert (a + b).shape == (2, 2)
    assert (a @ b).shape == (2, 2)
    neg = Tensor([[-1.0, 2.0]])
    assert np.array_equal(neg.relu().data, [[0.0, 2.0]])
    assert a.T.shape == (2, 2)


def test_softmax_sums_to_one():
    x = Tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    s = x.softmax(axis=-1)
    assert np.allclose(s.data.sum(axis=1), 1.0)


def test_backward_scalar():
    x = Tensor([2.0], requires_grad=True)
    y = (x * x).sum()
    y.backward()
    assert np.allclose(x.grad, [4.0])


def test_no_grad_leaf():
    x = Tensor([1.0, 2.0], requires_grad=False)
    y = (x * 3).sum()
    y.backward()  # no-op / não exige grad
    assert x.grad is None


def test_reshape_transpose():
    x = Tensor(np.arange(12.0).reshape(3, 4), requires_grad=True)
    z = x.reshape(2, 6).transpose().sum()
    z.backward()
    assert x.grad is not None
    assert x.grad.shape == (3, 4)


def test_conv2d_forward_shape():
    x = Tensor(np.random.randn(2, 3, 8, 8))
    w = Tensor(np.random.randn(4, 3, 3, 3), requires_grad=True)
    b = Tensor(np.zeros(4), requires_grad=True)
    out = F.conv2d(x, w, b, stride=1, padding=1)
    assert out.shape == (2, 4, 8, 8)


def test_conv2d_module():
    m = nn.Conv2d(1, 2, kernel_size=3, padding=1)
    x = Tensor(np.random.randn(1, 1, 5, 5))
    out = m(x)
    assert out.shape == (1, 2, 5, 5)
    out.sum().backward()
    assert m.weight.grad is not None


def test_flatten():
    m = nn.Flatten()
    x = Tensor(np.zeros((4, 3, 2, 2)))
    assert m(x).shape == (4, 12)


def test_slice_backward_repeated_index():
    # Índice repetido deve somar gradientes (out[key] = grad perderia um deles)
    x = Tensor(np.array([1.0, 2.0, 3.0]), requires_grad=True)
    x[[0, 0]].sum().backward()
    assert np.allclose(x.grad, [2.0, 0.0, 0.0])


def test_grad_accumulates_until_zero_grad():
    # backward() acumula em .grad; sem zero_grad() o segundo passo soma ao primeiro
    m = nn.Linear(2, 1)
    opt = optim.SGD(m.parameters(), lr=0.0)
    x = Tensor(np.ones((4, 2)))
    m(x).sum().backward()
    g1 = m.weight.grad.copy()
    m(x).sum().backward()
    assert np.allclose(m.weight.grad, 2 * g1)
    opt.zero_grad()
    assert m.weight.grad is None
