"""GroupedQueryAttention: sequência totalmente mascarada falha com erro claro (antes gerava NaN)."""

import numpy as np
import pytest

from minitorch.nn.llm import GroupedQueryAttention
from minitorch.tensor import Tensor


def _gqa():
    return GroupedQueryAttention(8, 2, n_kv_heads=1, rng=np.random.default_rng(0))


def _x():
    return Tensor(np.random.default_rng(1).standard_normal((2, 4, 8)))


def test_fully_padded_sequence_raises_with_cause():
    kpm = np.array([[False] * 4, [True] * 4])
    with pytest.raises(ValueError, match="sem chave permitida"):
        _gqa()(_x(), key_padding_mask=kpm)


def test_partial_padding_is_finite():
    kpm = np.array([[False, False, True, True], [False] * 4])
    out = _gqa()(_x(), key_padding_mask=kpm)
    assert not np.isnan(out.data).any()


def test_causal_only_is_finite():
    out = _gqa()(_x())
    assert not np.isnan(out.data).any()
