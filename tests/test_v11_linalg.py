"""Testes de minitorch.linalg."""
import numpy as np
import pytest

from minitorch.autograd import gradcheck
from minitorch.linalg import inv, logdet, matrix_power, solve, trace
from minitorch.tensor import Tensor


def _spd(n=3, seed=0):
    m = np.random.default_rng(seed).normal(size=(n, n))
    return m @ m.T + 3 * np.eye(n)


def _t(x):
    return Tensor(np.array(x, dtype=np.float64), requires_grad=True)


def test_trace():
    assert gradcheck(trace, [_t(_spd())])


def test_solve_matriz_e_vetor():
    rng = np.random.default_rng(1)
    assert gradcheck(solve, [_t(_spd()), _t(rng.normal(size=(3, 2)))])
    assert gradcheck(solve, [_t(_spd()), _t(rng.normal(size=3))])


def test_inv():
    assert gradcheck(inv, [_t(_spd())])


def test_logdet():
    assert gradcheck(logdet, [_t(_spd())])


def test_matrix_power():
    assert gradcheck(lambda a: matrix_power(a, 3), [_t(_spd() / 5)])
    assert np.allclose(matrix_power(_t(_spd()), 0).data, np.eye(3))


def test_nao_quadrada():
    x = _t(np.ones((2, 3)))
    for f in (trace, inv, logdet):
        with pytest.raises(ValueError):
            f(x)
    with pytest.raises(ValueError):
        solve(x, _t(np.ones(2)))
