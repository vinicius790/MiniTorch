"""Atenção, Transformer, RNNs multicamada/bidirecionais e as operações de tensor novas."""

from __future__ import annotations

import math

import numpy as np
import pytest

import minitorch as mt
from minitorch import nn
from minitorch.autograd import gradcheck
from minitorch.tensor import Tensor


def rng(seed=0):
    return np.random.default_rng(seed)


def T(*shape, seed=0):
    return Tensor(rng(seed).standard_normal(shape), requires_grad=True)


# ------------------------------------------------------------ novas operações
def test_prod_gradients_including_zeros():
    x = Tensor(np.array([[2.0, 0.0, 3.0], [1.5, -2.0, 0.5]]), requires_grad=True)
    x.prod(axis=1).sum().backward()
    # d/dx_i prod = produto dos outros (exato mesmo com o zero)
    assert np.allclose(x.grad, [[0.0, 6.0, 0.0], [-1.0, 0.75, -3.0]])
    for fn in (
        lambda t: t.prod(),
        lambda t: t.prod(axis=0, keepdims=True),
        lambda t: t.prod(axis=-1),
    ):
        assert gradcheck(fn, [T(3, 4, seed=1)])
    z = Tensor(np.array([0.0, 0.0, 2.0]), requires_grad=True)
    z.prod().backward()
    assert np.allclose(z.grad, 0.0)  # dois zeros: todos os gradientes são 0


def test_cumsum_norm_split_chunk():
    x = T(3, 4, seed=2)
    assert np.allclose(x.cumsum(axis=1).data, np.cumsum(x.data, axis=1))
    assert gradcheck(lambda t: t.cumsum(axis=0), [x])
    assert gradcheck(lambda t: t.cumsum(axis=-1), [x])
    assert np.isclose(x.norm().item(), np.linalg.norm(x.data))
    assert np.allclose(x.norm(ord=1, axis=1).data, np.abs(x.data).sum(axis=1))
    assert np.isclose(x.norm(ord=np.inf).item(), np.abs(x.data).max())
    assert np.isclose(x.norm(ord=3).item(), (np.abs(x.data) ** 3).sum() ** (1 / 3))
    assert gradcheck(lambda t: t.norm(axis=1), [x])
    with pytest.raises(ValueError):
        x.norm(ord=0)
    parts = x.split(3, axis=1)
    assert [p.shape for p in parts] == [(3, 3), (3, 1)]
    assert [p.shape for p in x.split([1, 2], axis=0)] == [(1, 4), (2, 4)]
    assert [p.shape for p in x.chunk(2, axis=0)] == [(2, 4), (1, 4)]
    a, b = x.split(2, axis=1)
    (a * 2 + b * 3).sum().backward()
    assert np.allclose(x.grad, [[2, 2, 3, 3]] * 3)
    with pytest.raises(ValueError):
        x.split([1, 1], axis=0)
    with pytest.raises(ValueError):
        x.chunk(0)


def test_tril_triu_masked_fill():
    x = T(3, 3, seed=3)
    assert np.allclose(x.tril().data, np.tril(x.data))
    assert np.allclose(x.triu(1).data, np.triu(x.data, 1))
    mask = np.eye(3, dtype=bool)
    y = x.masked_fill(mask, -5.0)
    assert np.allclose(np.diag(y.data), -5.0)
    y.sum().backward()
    assert np.allclose(x.grad, 1 - np.eye(3))  # sem gradiente nas posições preenchidas
    assert gradcheck(lambda t: t.tril(-1) + t.triu(), [T(2, 3, 3, seed=4)])


# ------------------------------------------------------------------- atenção
def _ref_attention(q, k, v, allowed=None):
    s = q @ np.swapaxes(k, -1, -2) / math.sqrt(q.shape[-1])
    if allowed is not None:
        s = np.where(allowed, s, -np.inf)
    s = s - s.max(axis=-1, keepdims=True)
    w = np.exp(s)
    w /= w.sum(axis=-1, keepdims=True)
    return w @ v


def test_sdpa_matches_reference_and_masks():
    q, k, v = T(2, 4, 3, seed=5), T(2, 5, 3, seed=6), T(2, 5, 2, seed=7)
    out = mt.F.scaled_dot_product_attention(q, k, v)
    assert np.allclose(out.data, _ref_attention(q.data, k.data, v.data))
    allowed = rng(8).random((4, 5)) > 0.3
    allowed[:, 0] = True  # nenhuma linha totalmente mascarada
    out = mt.F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    assert np.allclose(out.data, _ref_attention(q.data, k.data, v.data, allowed))
    add = np.where(allowed, 0.0, -1e9)
    out2 = mt.F.scaled_dot_product_attention(q, k, v, attn_mask=add)
    assert np.allclose(out.data, out2.data)
    assert gradcheck(lambda q, k, v: mt.F.scaled_dot_product_attention(q, k, v), [q, k, v])
    with pytest.raises(ValueError):
        mt.F.scaled_dot_product_attention(q, T(2, 5, 4), v)


def test_causal_attention_ignores_the_future():
    q, k = T(1, 4, 3, seed=9), T(1, 4, 3, seed=10)
    v = Tensor(rng(11).standard_normal((1, 4, 2)))
    base = mt.F.scaled_dot_product_attention(q, k, v, is_causal=True).data
    v2 = v.data.copy()
    v2[:, 3] += 100.0  # muda só o último passo
    changed = mt.F.scaled_dot_product_attention(q, k, Tensor(v2), is_causal=True).data
    assert np.allclose(base[:, :3], changed[:, :3]) and not np.allclose(base[:, 3], changed[:, 3])
    assert gradcheck(
        lambda q, k: mt.F.scaled_dot_product_attention(q, k, v, is_causal=True), [q, k]
    )


@pytest.mark.parametrize("batch_first", [True, False])
def test_multihead_attention(batch_first):
    mha = nn.MultiheadAttention(8, 2, batch_first=batch_first, rng=rng())
    x = Tensor(rng(1).standard_normal((3, 5, 8) if batch_first else (5, 3, 8)))
    out, w = mha(x, x, x)
    assert out.shape == x.shape and w.shape == (3, 5, 5)
    assert np.allclose(w.data.sum(axis=-1), 1.0)
    pad = np.zeros((3, 5), dtype=bool)
    pad[:, 3:] = True  # duas últimas posições são padding
    _, w = mha(x, x, x, key_padding_mask=pad)
    assert np.allclose(w.data[:, :, 3:], 0.0)
    blocked = np.triu(np.ones((5, 5), dtype=bool), 1)  # True = bloqueado (convenção nn.MHA)
    _, wc = mha(x, x, x, attn_mask=blocked)
    _, wc2 = mha(x, x, x, is_causal=True)
    assert np.allclose(wc.data, wc2.data) and np.allclose(np.triu(wc.data, 1), 0.0)
    _, none = mha(x, x, x, need_weights=False)
    assert none is None
    with pytest.raises(ValueError):
        nn.MultiheadAttention(10, 3)
    with pytest.raises(ValueError):
        mha(x, x, x, key_padding_mask=np.zeros((2, 5), dtype=bool))
    with pytest.raises(ValueError):
        mha(x, x, x, attn_mask=np.zeros((4, 4), dtype=bool))


def test_multihead_attention_gradcheck_and_cross_attention():
    mha = nn.MultiheadAttention(4, 2, batch_first=True, rng=rng(2))
    q, kv = T(2, 3, 4, seed=12), T(2, 5, 4, seed=13)
    assert gradcheck(lambda q, kv: mha(q, kv, kv, need_weights=False)[0], [q, kv])
    assert gradcheck(lambda w: mha(q.detach(), kv.detach(), kv.detach())[0], [mha.q_proj.weight])
    out, w = mha(q, kv, kv)
    assert out.shape == (2, 3, 4) and w.shape == (2, 3, 5)


def test_transformer_encoder_layer_variants():
    x = T(2, 6, 8, seed=14)
    for norm_first in (False, True):
        for act in ("relu", "gelu"):
            layer = nn.TransformerEncoderLayer(
                8, 2, 16, dropout=0.0, activation=act, batch_first=True, norm_first=norm_first,
                rng=rng(3),
            )  # fmt: skip
            assert layer(x).shape == (2, 6, 8)
    layer = nn.TransformerEncoderLayer(8, 2, 16, dropout=0.0, batch_first=True, rng=rng(4))
    assert gradcheck(lambda t: layer(t, is_causal=True), [x])
    with pytest.raises(ValueError):
        nn.TransformerEncoderLayer(8, 2, activation="tanh")


def test_transformer_encoder_stack_is_independent():
    layer = nn.TransformerEncoderLayer(8, 2, 16, dropout=0.0, batch_first=True, rng=rng(5))
    enc = nn.TransformerEncoder(layer, num_layers=3, norm=nn.LayerNorm(8))
    assert enc.num_parameters() == 3 * layer.num_parameters() + 16
    a, b = enc.layers[0].linear1.weight, enc.layers[1].linear1.weight
    assert a is not b and np.allclose(a.data, b.data)  # cópias independentes
    out = enc(Tensor(rng(6).standard_normal((2, 4, 8))))
    # (sum puro após LayerNorm é constante — gradiente zero; usa pesos aleatórios)
    (out * Tensor(rng(7).standard_normal(out.shape))).sum().backward()
    assert a.grad is not None and not np.allclose(a.grad, b.grad)
    with pytest.raises(ValueError):
        nn.TransformerEncoder(layer, 0)


def test_dropout_in_attention_only_in_training():
    mha = nn.MultiheadAttention(4, 1, dropout=0.5, batch_first=True, rng=rng(7))
    x = Tensor(rng(8).standard_normal((1, 6, 4)))
    mha.eval()
    a, _ = mha(x, x, x)
    b, _ = mha(x, x, x)
    assert np.allclose(a.data, b.data)
    mha.train()
    c, _ = mha(x, x, x)
    assert not np.allclose(a.data, c.data)


def test_positional_encoding():
    pe = nn.PositionalEncoding(6, max_len=10)
    assert np.allclose(pe.pe[0], [0, 1, 0, 1, 0, 1])
    assert np.isclose(pe.pe[1, 0], math.sin(1.0)) and np.isclose(pe.pe[1, 1], math.cos(1.0))
    x = Tensor(np.zeros((4, 2, 6)))  # (T, N, E)
    assert np.allclose(pe(x).data[:, 0], pe.pe[:4])
    pe_bf = nn.PositionalEncoding(5, max_len=10, batch_first=True)  # d ímpar
    assert pe_bf(Tensor(np.zeros((2, 3, 5)))).shape == (2, 3, 5)
    assert "pe" in pe.state_dict()
    with pytest.raises(ValueError):
        pe(Tensor(np.zeros((11, 1, 6))))


# ------------------------------------------------------------ RNNs avançadas
@pytest.mark.parametrize("cls", [nn.RNN, nn.LSTM, nn.GRU])
def test_multilayer_bidirectional_shapes(cls):
    m = cls(3, 4, num_layers=2, bidirectional=True, batch_first=True, rng=rng())
    x = Tensor(rng(1).standard_normal((5, 6, 3)))  # (N, T, D)
    out, state = m(x)
    h = state[0] if isinstance(state, tuple) else state
    assert out.shape == (5, 6, 8) and h.shape == (4, 5, 4)
    # ida termina no último passo; volta termina no primeiro
    assert np.allclose(out.data[:, -1, :4], h.data[2]) and np.allclose(
        out.data[:, 0, 4:], h.data[3]
    )
    assert len(m.cells) == 4 and m.cells[2].input_size == 8
    assert "bidirectional=True" in repr(m)


def test_initial_state_is_used_and_validated():
    gru = nn.GRU(2, 3, num_layers=2, rng=rng())
    x = Tensor(rng(2).standard_normal((4, 1, 2)))
    h0 = Tensor(rng(3).standard_normal((2, 1, 3)), requires_grad=True)
    out_a, _ = gru(x)
    out_b, _ = gru(x, h0)
    assert not np.allclose(out_a.data, out_b.data)
    out_b.sum().backward()
    assert h0.grad is not None and h0.grad.shape == (2, 1, 3)
    lstm = nn.LSTM(2, 3)
    with pytest.raises(ValueError):
        lstm(x, (Tensor(np.zeros((2, 1, 3))), Tensor(np.zeros((2, 1, 3)))))
    with pytest.raises(ValueError):
        nn.LSTM(2, 3, num_layers=0)
    with pytest.raises(ValueError):
        nn.GRU(2, 3, dropout=1.0)


def test_bidirectional_gru_gradcheck():
    gru = nn.GRU(2, 3, num_layers=2, bidirectional=True, rng=rng(4))
    x = T(3, 2, 2, seed=15)
    assert gradcheck(lambda t: gru(t)[0], [x])
    lstm = nn.LSTM(2, 2, num_layers=2, bidirectional=True, rng=rng(5))
    assert gradcheck(lambda t: lstm(t)[1][1], [T(3, 1, 2, seed=16)])


def test_dropout_between_layers_only_in_training():
    m = nn.LSTM(3, 4, num_layers=2, dropout=0.5, rng=rng(6))
    x = Tensor(rng(7).standard_normal((5, 2, 3)))
    m.eval()
    a, _ = m(x)
    b, _ = m(x)
    assert np.allclose(a.data, b.data)
    m.train()
    c, _ = m(x)
    assert not np.allclose(a.data, c.data)
