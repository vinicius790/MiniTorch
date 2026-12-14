"""RMSprop centrado com gradiente constante não pode gerar NaN (v − ḡ² saía ligeiramente negativo)."""

import numpy as np
import pytest

from minitorch.optim import RMSprop
from minitorch.tensor import Tensor


@pytest.mark.parametrize("g, alpha", [(0.1, 0.99), (1e-3, 0.99)])
def test_centered_rmsprop_constant_grad_stays_finite(g, alpha):
    p = Tensor(np.array([1.0, -2.0, 0.5]), requires_grad=True)
    opt = RMSprop([p], lr=1e-2, alpha=alpha, centered=True)
    for _ in range(5000):
        p.grad = np.full(3, g)
        opt.step()
    assert np.all(np.isfinite(p.data))


def test_centered_rmsprop_still_moves_downhill():
    p = Tensor(np.array([1.0]), requires_grad=True)
    opt = RMSprop([p], lr=1e-2, alpha=0.9, centered=True)
    for _ in range(50):
        p.grad = np.array([1.0])
        opt.step()
    assert p.data[0] < 1.0
