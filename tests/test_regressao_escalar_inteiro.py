"""Escalar float com tensor de inteiros não pode ser truncado (int64 * 2.5 dava 2 * t)."""

import numpy as np

from minitorch.tensor import Tensor


def _inteiros():
    return Tensor(np.array([1, 2, 3]), dtype=np.int64)


def test_float_scalar_times_int_tensor_is_not_truncated():
    r = _inteiros() * 2.5
    assert r.dtype == np.float64
    assert np.allclose(r.data, [2.5, 5.0, 7.5])


def test_float_scalar_plus_int_tensor_is_not_truncated():
    assert np.allclose((_inteiros() + 0.7).data, [1.7, 2.7, 3.7])


def test_reflected_float_scalar_with_int_tensor():
    assert np.allclose((2.5 * _inteiros()).data, [2.5, 5.0, 7.5])


def test_int_scalar_values_are_exact():
    # a aritmética com inteiros promove para float64 neste projeto; o que importa é não truncar
    r = _inteiros() * 2
    assert np.array_equal(r.data, [2.0, 4.0, 6.0])


def test_float32_tensor_keeps_float32_with_float_scalar():
    t = Tensor(np.array([1.0, 2.0]), dtype=np.float32)
    assert (t * 2.5).dtype == np.float32
