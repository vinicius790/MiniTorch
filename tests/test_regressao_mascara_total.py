"""Sequência totalmente mascarada falha com erro claro (antes produzia NaN silencioso)."""

import numpy as np
import pytest

from minitorch.nn.transformer import MultiheadAttention
from minitorch.tensor import Tensor


def _mha():
    return MultiheadAttention(8, 2, batch_first=True, rng=np.random.default_rng(0))


def _x(seed=1):
    return Tensor(np.random.default_rng(seed).standard_normal((2, 4, 8)))


def test_fully_masked_key_padding_raises_with_cause():
    kpm = np.array([[False] * 4, [True] * 4])
    with pytest.raises(ValueError, match="sem chave permitida"):
        _mha()(_x(), _x(), _x(), key_padding_mask=kpm)


def test_fully_blocked_additive_mask_raises():
    am = np.zeros((4, 4))
    am[1, :] = -np.inf
    with pytest.raises(ValueError, match="sem chave permitida"):
        _mha()(_x(), _x(), _x(), attn_mask=am)


def test_partial_padding_still_works_without_nan():
    kpm = np.array([[False, False, True, True], [False, False, False, False]])
    out, pesos = _mha()(_x(), _x(), _x(), key_padding_mask=kpm)
    assert not np.isnan(out.data).any()
    assert np.allclose(pesos.data[0, :, 2:], 0.0)


def test_causal_mask_unaffected():
    am = np.triu(np.full((4, 4), -np.inf), k=1)
    out, _ = _mha()(_x(), _x(), _x(), attn_mask=am)
    assert not np.isnan(out.data).any()
