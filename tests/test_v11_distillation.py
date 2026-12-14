"""Testes de minitorch.distillation."""

import numpy as np
import pytest

from minitorch import Tensor
from minitorch.autograd import gradcheck
from minitorch.distillation import distillation_loss, info_nce_loss


def _t(shape, seed):
    rng = np.random.default_rng(seed)
    return Tensor(rng.normal(size=shape), requires_grad=True)


def test_info_nce_gradcheck():
    q, k = _t((4, 3), 0), _t((4, 3), 1)
    assert gradcheck(lambda a, b: info_nce_loss(a, b, temperature=0.5), [q, k])


def test_distillation_gradcheck():
    s, t = _t((4, 5), 2), _t((4, 5), 3)
    y = np.array([0, 1, 2, 3])
    assert gradcheck(lambda a: distillation_loss(a, t, y), [s])
    assert gradcheck(lambda a: distillation_loss(a, t), [s])


def test_kl_zero_when_equal():
    s = _t((4, 5), 4)
    out = distillation_loss(s, Tensor(s.data.copy()))
    assert abs(float(out.data)) < 1e-10


def test_validation():
    s, t = _t((2, 3), 5), _t((2, 3), 6)
    with pytest.raises(ValueError):
        distillation_loss(s, t, temperature=0)
    with pytest.raises(ValueError):
        distillation_loss(s, t, alpha=1.5)
    with pytest.raises(ValueError):
        info_nce_loss(s, t, temperature=-1)
