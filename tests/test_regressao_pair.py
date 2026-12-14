"""Pares de kernel/stride/padding com valor fracionário são erro (antes eram truncados)."""

import pytest

from minitorch.functional._utils import _pair


def test_fractional_pair_is_rejected():
    with pytest.raises(ValueError, match="inteiros"):
        _pair((2.7, 3), "kernel_size")


def test_integral_values_still_work():
    assert _pair((2, 3)) == (2, 3)
    assert _pair(3) == (3, 3)
    assert _pair((2.0, 3.0)) == (2, 3)


def test_wrong_length_rejected():
    with pytest.raises(ValueError):
        _pair((1, 2, 3))
