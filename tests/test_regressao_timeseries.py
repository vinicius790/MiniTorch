"""TimeSeriesSplit nunca gera janela de teste vazia (antes gerava com poucas amostras)."""

import numpy as np
import pytest

from minitorch.model_selection import TimeSeriesSplit


def test_too_few_samples_raises_instead_of_empty_test():
    with pytest.raises(ValueError, match="test_size"):
        list(TimeSeriesSplit(n_splits=5).split(np.arange(5)))


def test_explicit_test_size_still_works():
    folds = list(TimeSeriesSplit(n_splits=3, test_size=2).split(np.arange(12)))
    assert all(len(te) == 2 for _, te in folds)
    assert all(tr.max() < te.min() for tr, te in folds)
