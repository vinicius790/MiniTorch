"""Rótulos inteiros do DataLoader continuam inteiros (antes viravam float64 em silêncio)."""

import numpy as np

from minitorch.data import DataLoader, TensorDataset


def _x_y():
    return np.arange(12, dtype=np.float64).reshape(6, 2), np.array([0, 1, 2, 0, 1, 2])


def test_vectorized_path_keeps_integer_labels():
    x, y = _x_y()
    _, yb = next(iter(DataLoader(TensorDataset(x, y), batch_size=3)))
    assert yb.data.dtype == np.int64
    assert np.array_equal(yb.data, [0, 1, 2])


def test_vectorized_path_keeps_float_features_as_float():
    x, y = _x_y()
    xb, _ = next(iter(DataLoader(TensorDataset(x, y), batch_size=3)))
    assert xb.data.dtype == np.float64


class _DS:
    def __init__(self):
        self.x, self.y = _x_y()

    def __len__(self):
        return 6

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def test_collate_path_keeps_integer_labels():
    _, yb = next(iter(DataLoader(_DS(), batch_size=3)))
    assert yb.data.dtype == np.int64
