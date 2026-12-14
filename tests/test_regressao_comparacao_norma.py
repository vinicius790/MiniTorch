"""Comparações com escalar float em tensor inteiro, e gradiente da norma no vetor zero."""

import numpy as np

from minitorch.tensor import Tensor


def _inteiros():
    return Tensor(np.array([1, 2, 3]), dtype=np.int64)


def test_comparison_with_fractional_scalar_is_exact():
    t = _inteiros()
    assert np.array_equal((t < 2.5).data, [True, True, False])
    assert np.array_equal((t <= 2.5).data, [True, True, False])
    assert np.array_equal((t > 1.5).data, [False, True, True])
    assert np.array_equal((t >= 1.5).data, [False, True, True])


def test_equality_with_fractional_scalar_is_exact():
    t = _inteiros()
    assert np.array_equal(t.eq(2.5).data, [False, False, False])
    assert np.array_equal(t.eq(2.0).data, [False, True, False])
    assert np.array_equal(t.ne(2.5).data, [True, True, True])


def test_comparison_with_integer_scalar_still_works():
    assert np.array_equal(_inteiros().eq(2).data, [False, True, False])


def test_norm_gradient_at_zero_vector_is_zero():
    z = Tensor(np.zeros(3), requires_grad=True)
    z.norm().backward()
    assert np.array_equal(z.grad, [0.0, 0.0, 0.0])


def test_norm_gradient_away_from_zero_is_unchanged():
    x = Tensor(np.array([3.0, 4.0]), requires_grad=True)
    x.norm().backward()
    assert np.allclose(x.grad, [0.6, 0.8])


def test_general_p_norm_gradient_at_zero_is_zero():
    z = Tensor(np.zeros(3), requires_grad=True)
    z.norm(ord=3).backward()
    assert np.array_equal(z.grad, [0.0, 0.0, 0.0])
