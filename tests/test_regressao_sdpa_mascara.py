"""scaled_dot_product_attention: linha totalmente mascarada falha com erro explícito (não NaN)."""

import numpy as np
import pytest

from minitorch.functional import scaled_dot_product_attention
from minitorch.tensor import Tensor


def _qkv(seed=0):
    rng = np.random.default_rng(seed)
    return (Tensor(rng.standard_normal((1, 3, 4))) for _ in range(3))


def test_fully_masked_row_raises():
    q, k, v = _qkv()
    mask = np.array([[True, True, True], [False, False, False], [True, True, True]])
    with pytest.raises(ValueError, match="sem chave permitida"):
        scaled_dot_product_attention(q, k, v, attn_mask=mask)


def test_fully_blocked_additive_mask_raises():
    q, k, v = _qkv()
    add = np.zeros((3, 3))
    add[1, :] = -np.inf
    with pytest.raises(ValueError, match="sem chave permitida"):
        scaled_dot_product_attention(q, k, v, attn_mask=add)


def test_partial_mask_and_causal_are_finite():
    q, k, v = _qkv()
    mask = np.array([[True, True, False], [True, False, True], [True, True, True]])
    assert not np.isnan(scaled_dot_product_attention(q, k, v, attn_mask=mask).data).any()
    assert not np.isnan(scaled_dot_product_attention(q, k, v, is_causal=True).data).any()
