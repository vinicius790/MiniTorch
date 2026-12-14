"""scatter_chart: class_names que não cobrem os rótulos dá ValueError claro (antes IndexError)."""

import pytest

from minitorch.plot import scatter_chart


def test_class_names_too_short_raises():
    with pytest.raises(ValueError, match="class_names"):
        scatter_chart([[0, 0], [1, 1], [2, 2]], labels=[0, 1, 2], class_names=["a", "b"])


def test_negative_label_raises():
    with pytest.raises(ValueError, match="class_names"):
        scatter_chart([[0, 0], [1, 1]], labels=[-1, 0], class_names=["a", "b"])


def test_valid_class_names_work():
    svg = scatter_chart([[0, 0], [1, 1]], labels=[0, 1], class_names=["a", "b"])
    assert svg.startswith("<svg") and ">a<" in svg and ">b<" in svg
