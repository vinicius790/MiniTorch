"""Regressões das correções da versão 1.0.1 (cross_entropy, kl_div, rótulos inteiros)."""

import numpy as np
import pytest

from minitorch import autograd
from minitorch import functional as F
from minitorch.tensor import Tensor


def _lp(x):
    shift = x - x.max(axis=1, keepdims=True)
    return shift - np.log(np.exp(shift).sum(axis=1, keepdims=True))


def test_cross_entropy_soft_labels_match_formula():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 4))
    p = rng.dirichlet(np.ones(4), size=5)
    eps = 0.1
    q = (1 - eps) * p + eps / 4
    expected = -(q * _lp(x)).sum(axis=1).mean()
    got = F.cross_entropy(Tensor(x), p, label_smoothing=eps).item()
    assert got == pytest.approx(expected)


def test_cross_entropy_soft_labels_gradients():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 3))
    p = rng.dirichlet(np.ones(3), size=4)
    assert autograd.gradcheck(
        lambda z: F.cross_entropy(z, p, label_smoothing=0.2), [Tensor(x, requires_grad=True)]
    )
    assert autograd.gradcheck(
        lambda z: F.cross_entropy(z, p, reduction="sum"), [Tensor(x, requires_grad=True)]
    )
    pt = Tensor(p, requires_grad=True)
    assert autograd.gradcheck(lambda t: F.cross_entropy(Tensor(x), t, reduction="sum"), [pt])


def test_cross_entropy_soft_label_shape_and_values_are_validated():
    x = Tensor(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="probabilidades"):
        F.cross_entropy(x, np.ones((2, 2)) / 2)
    with pytest.raises(ValueError, match="não negativas"):
        F.cross_entropy(x, np.array([[1.5, -0.5, 0.0], [0.0, 1.0, 0.0]]))


def test_non_integer_labels_are_rejected_not_truncated():
    x = Tensor(np.zeros((2, 3)))
    # antes, 0.7 virava 0 em silêncio e o resultado estava errado
    with pytest.raises(ValueError, match="inteiros"):
        F.cross_entropy(x, np.array([0.7, 1.0]))
    with pytest.raises(ValueError, match="inteiros"):
        F.nll_loss(F.log_softmax(x, axis=1), np.array([0.5, 2.0]))
    # rótulos inteiros em float (1.0, 2.0) continuam válidos
    assert np.isfinite(F.cross_entropy(x, np.array([1.0, 2.0])).item())


def test_kl_div_gradient_wrt_target_is_correct():
    lq = Tensor(np.log(np.full((2, 3), 0.3)))
    t = Tensor(np.array([[0.2, 0.5, 0.3], [0.1, 0.6, 0.3]]), requires_grad=True)
    assert autograd.gradcheck(lambda tt: F.kl_div(lq, tt, reduction="sum"), [t])


def test_kl_div_zero_target_entries_are_finite():
    lq = Tensor(np.log(np.full((1, 3), 0.3)), requires_grad=True)
    t = Tensor(np.array([[0.0, 0.6, 0.4]]), requires_grad=True)
    F.kl_div(lq, t, reduction="sum").backward()
    assert np.all(np.isfinite(t.grad)) and np.all(np.isfinite(lq.grad))
    # na coluna com t = 0 o termo t·log t contribui 0 (convenção do PyTorch/xlogy)
    assert t.grad[0, 0] == pytest.approx(-np.log(0.3))


def test_kl_div_integer_target_still_works():
    lq = Tensor(np.log(np.full((1, 2), 0.5)))
    val = F.kl_div(lq, np.array([[1, 0]]), "sum").item()
    assert val == pytest.approx(-np.log(0.5))
