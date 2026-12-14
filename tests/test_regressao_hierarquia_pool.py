"""AdaptiveMaxPool2d não é um AdaptiveAvgPool2d; as duas mantêm o mesmo comportamento."""

import numpy as np

from minitorch import nn
from minitorch.tensor import Tensor


def test_max_pool_is_not_an_avg_pool():
    assert not isinstance(nn.AdaptiveMaxPool2d(2), nn.AdaptiveAvgPool2d)


def test_both_share_the_adaptive_base():
    assert isinstance(nn.AdaptiveMaxPool2d(2), nn.Module)
    assert isinstance(nn.AdaptiveAvgPool2d(2), nn.Module)


def test_behaviour_unchanged():
    x = Tensor(np.arange(16.0).reshape(1, 1, 4, 4))
    assert np.array_equal(nn.AdaptiveMaxPool2d(2)(x).data[0, 0], [[5, 7], [13, 15]])
    assert np.allclose(nn.AdaptiveAvgPool2d(2)(x).data[0, 0], [[2.5, 4.5], [10.5, 12.5]])
