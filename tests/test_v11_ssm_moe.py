"""Testes de LayerScale, ALiBi e TopKRouter."""

from __future__ import annotations

import numpy as np
import pytest

from minitorch.autograd import gradcheck
from minitorch.nn.ssm_moe import ALiBiPositionalBias, LayerScale, TopKRouter
from minitorch.tensor import Tensor


def _x(*shape, seed=0):
    """Tensor aleatório com gradiente."""
    return Tensor(np.random.default_rng(seed).normal(size=shape), requires_grad=True)


def test_layerscale_gradcheck():
    """Gradiente de LayerScale em relação à entrada."""
    ls = LayerScale(4, init_values=0.5)
    assert gradcheck(lambda t: ls(t), [_x(3, 4)])


def test_alibi_shape_and_causal():
    """Forma (1,H,L,L), -inf no futuro e inclinações corretas."""
    a = ALiBiPositionalBias(4)
    b = a(5).data
    assert b.shape == (1, 4, 5, 5)
    assert np.all(np.isinf(b[0, :, 0, 1:])) and np.all(b[0, :, 0, 0] == 0)
    assert np.isclose(b[0, 0, 3, 1], -(2 ** -2) * 2)


def test_router_gradcheck_and_outputs():
    """Pesos somam 1, índices válidos e gradiente dos pesos correto."""
    r = TopKRouter(4, 5, top_k=2)
    x = _x(3, 4)
    w, idx, aux = r(x)
    assert w.shape == (3, 2) and idx.shape == (3, 2)
    assert np.allclose(w.data.sum(-1), 1.0)
    assert float(aux.data) > 0
    assert gradcheck(lambda t: r(t)[0], [x])


def test_router_topk_invalid():
    """top_k maior que o número de especialistas é erro."""
    with pytest.raises(ValueError):
        TopKRouter(4, 2, top_k=3)
