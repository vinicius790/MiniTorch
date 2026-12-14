"""gradcheck (analítico vs diferenças centrais) para todas as operações diferenciáveis."""

from __future__ import annotations

import numpy as np
import pytest

import minitorch as mt
from minitorch import functional as F
from minitorch.autograd import gradcheck
from minitorch.tensor import Tensor


def T(*shape, seed=0, positive=False, avoid_zero=False):
    """Tensor float64 aleatório com requires_grad (longe de pontos não diferenciáveis)."""
    g = np.random.default_rng(seed)
    x = g.standard_normal(shape)
    if positive:
        x = np.abs(x) + 0.5
    if avoid_zero:
        x = np.where(np.abs(x) < 0.1, 0.3, x)
    return Tensor(x, requires_grad=True)


UNARY = {
    "neg": lambda x: -x,
    "exp": lambda x: x.exp(),
    "tanh": lambda x: x.tanh(),
    "sigmoid": lambda x: x.sigmoid(),
    "relu": lambda x: x.relu(),
    "abs": lambda x: x.abs(),
    "square": lambda x: x.square(),
    "clamp": lambda x: x.clamp(-0.5, 0.7),
    "softmax": lambda x: x.softmax(axis=-1),
    "log_softmax": lambda x: x.log_softmax(axis=0),
    "leaky_relu": lambda x: F.leaky_relu(x, 0.1),
    "elu": lambda x: F.elu(x, 0.7),
    "gelu": lambda x: F.gelu(x),
    "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"),
    "silu": lambda x: F.silu(x),
    "softplus": lambda x: F.softplus(x, beta=2.0),
    "pow_scalar": lambda x: x**3,
    "rpow": lambda x: 2.0**x,
    "clone": lambda x: x.clone(),
    "transpose": lambda x: x.T,
    "permute": lambda x: x.permute(1, 0),
    "reshape": lambda x: x.reshape(-1),
    "flatten": lambda x: x.flatten(),
    "unsqueeze": lambda x: x.unsqueeze(1),
    "expand": lambda x: x.unsqueeze(0).expand(2, -1, -1),
    "slice": lambda x: x[1:, ::2],
    "fancy_index": lambda x: x[[0, 0, 2]],
    "bool_mask": lambda x: x[x.data > 0],
    "pad": lambda x: F.pad(x, ((1, 0), (2, 1)), value=0.3),
}


@pytest.mark.parametrize("name", sorted(UNARY))
def test_unary(name):
    x = T(3, 4, seed=sum(map(ord, name)), avoid_zero=True)  # seed determinística por nome
    if name == "clamp":  # longe das bordas -0.5 e 0.7
        x.data = np.where(np.abs(x.data + 0.5) < 0.05, -0.2, x.data)
        x.data = np.where(np.abs(x.data - 0.7) < 0.05, 0.2, x.data)
    assert gradcheck(UNARY[name], [x])


POSITIVE = {
    "log": lambda x: x.log(),
    "sqrt": lambda x: x.sqrt(),
    "pow_frac": lambda x: x**0.5,
    "rtruediv": lambda x: 1.0 / x,
}


@pytest.mark.parametrize("name", sorted(POSITIVE))
def test_positive_domain(name):
    assert gradcheck(POSITIVE[name], [T(3, 4, positive=True)])


REDUCTIONS = {
    "sum_all": lambda x: x.sum(),
    "sum_axis": lambda x: x.sum(axis=1),
    "sum_neg_tuple": lambda x: x.sum(axis=(-1, 0), keepdims=True),
    "mean_axis": lambda x: x.mean(axis=0),
    "max_all": lambda x: x.max(),
    "max_axis": lambda x: x.max(axis=-1),
    "min_axis": lambda x: x.min(axis=1, keepdims=True),
    "var": lambda x: x.var(axis=1),
    "var_ddof": lambda x: x.var(ddof=1),
    "std": lambda x: x.std(axis=0),
    "logsumexp_all": lambda x: x.logsumexp(),
    "logsumexp_axis": lambda x: x.logsumexp(axis=-1, keepdims=True),
}


@pytest.mark.parametrize("name", sorted(REDUCTIONS))
def test_reductions(name):
    assert gradcheck(REDUCTIONS[name], [T(3, 4, 2, seed=7)])


BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / (b.abs() + 1.0),
    "maximum": lambda a, b: mt.maximum(a, b),
    "minimum": lambda a, b: mt.minimum(a, b),
    "where": lambda a, b: mt.where(a.data > 0, a, b),
    "pow_tensor": lambda a, b: (a.abs() + 0.5) ** b,
    "cat0": lambda a, b: mt.cat([a, b], axis=0),
    "cat_neg": lambda a, b: mt.cat([a, b], axis=-1),
    "stack": lambda a, b: mt.stack([a, b], axis=1),
    "cosine": lambda a, b: F.cosine_similarity(a, b, axis=1),
}


@pytest.mark.parametrize("name", sorted(BINARY))
def test_binary(name):
    a, b = T(3, 4, seed=1), T(3, 4, seed=2)
    assert gradcheck(BINARY[name], [a, b])


def test_broadcast_binary():
    a, b = T(3, 4, seed=3), T(4, seed=4)
    c = T(3, 1, seed=5)
    assert gradcheck(lambda a, b, c: a * b + c / (b.abs() + 1), [a, b, c])


@pytest.mark.parametrize(
    "sa,sb",
    [((3, 4), (4, 2)), ((4,), (4, 2)), ((3, 4), (4,)), ((4,), (4,)), ((2, 3, 4), (4, 5)),
     ((2, 3, 4), (2, 4, 5)), ((5,), (2, 5, 3))],
)  # fmt: skip
def test_matmul_shapes(sa, sb):
    a, b = T(*sa, seed=1), T(*sb, seed=2)
    assert gradcheck(lambda a, b: a @ b, [a, b])


def test_matmul_only_one_side_requires_grad():
    a = T(3, 4)
    b = Tensor(np.random.default_rng(1).standard_normal((4, 2)))
    assert gradcheck(lambda a: a @ b, [a])


# ------------------------------------------------------------------- perdas
def test_cross_entropy_variants():
    x = T(5, 4, seed=11)
    y = np.array([0, 3, 1, 1, 2])
    for red in ("mean", "sum", "none"):
        assert gradcheck(lambda x, red=red: F.cross_entropy(x, y, reduction=red), [x])
    assert gradcheck(lambda x: F.cross_entropy(x, y, label_smoothing=0.2), [x])


def test_nll_and_log_softmax_match_cross_entropy():
    x = T(5, 4, seed=12)
    y = np.array([0, 3, 1, 1, 2])
    ce = F.cross_entropy(x, y)
    nll = F.nll_loss(x.log_softmax(axis=1), y)
    assert np.isclose(ce.item(), nll.item())
    assert gradcheck(lambda x: F.nll_loss(x.log_softmax(axis=1), y), [x])


def test_label_smoothing_value():
    x = T(4, 3, seed=13)
    y = np.array([0, 2, 1, 1])
    eps = 0.1
    logp = x.data - np.log(np.exp(x.data).sum(axis=1, keepdims=True))
    q = np.full((4, 3), eps / 3)
    q[np.arange(4), y] += 1 - eps
    expected = -(q * logp).sum(axis=1).mean()
    assert np.isclose(F.cross_entropy(x, y, label_smoothing=eps).item(), expected)


def test_bce_family():
    p = Tensor(np.random.default_rng(14).uniform(0.05, 0.95, (4, 3)), requires_grad=True)
    t = Tensor(np.random.default_rng(15).integers(0, 2, (4, 3)).astype(float))
    for red in ("mean", "sum", "none"):
        assert gradcheck(lambda p, red=red: F.binary_cross_entropy(p, t, reduction=red), [p])
    x = T(4, 3, seed=16)
    pw = np.array([1.0, 2.0, 0.5])
    assert gradcheck(lambda x: F.binary_cross_entropy_with_logits(x, t), [x])
    assert gradcheck(lambda x: F.binary_cross_entropy_with_logits(x, t, pos_weight=pw), [x])
    # com logits, BCE = BCE(sigmoid(x))
    a = F.binary_cross_entropy_with_logits(x, t).item()
    b = F.binary_cross_entropy(x.sigmoid(), t).item()
    assert np.isclose(a, b)


def test_bce_targets_gradient():
    x = T(3, 2, seed=17)
    t = Tensor(np.random.default_rng(18).uniform(0.1, 0.9, (3, 2)), requires_grad=True)
    assert gradcheck(lambda x, t: F.binary_cross_entropy_with_logits(x, t), [x, t])
    p = Tensor(np.random.default_rng(19).uniform(0.1, 0.9, (3, 2)), requires_grad=True)
    assert gradcheck(lambda p, t: F.binary_cross_entropy(p, t), [p, t])


@pytest.mark.parametrize("loss", ["mse", "l1", "smooth_l1", "huber"])
def test_regression_losses(loss):
    pred = T(6, 2, seed=20)
    target = np.random.default_rng(21).standard_normal((6, 2))
    # evita |d| exatamente nas quinas (0 e delta/beta)
    fns = {
        "mse": lambda p: F.mse_loss(p, target),
        "l1": lambda p: F.l1_loss(p, target),
        "smooth_l1": lambda p: F.smooth_l1_loss(p, target, beta=0.5),
        "huber": lambda p: F.huber_loss(p, target, delta=0.8),
    }
    assert gradcheck(fns[loss], [pred])


def test_kl_div():
    logq = T(3, 4, seed=22).log_softmax(axis=1).detach().requires_grad_()
    p = np.random.default_rng(23).dirichlet(np.ones(4), size=3)
    assert gradcheck(lambda lq: F.kl_div(lq, p), [logq])
    # KL(p‖p) = 0
    assert np.isclose(F.kl_div(Tensor(np.log(p)), p).item(), 0.0)


# ------------------------------------------------------- camadas funcionais
@pytest.mark.parametrize("stride,padding", [(1, 0), (1, 1), (2, 1), (2, 0)])
def test_conv2d(stride, padding):
    x, w, b = T(2, 2, 5, 5, seed=30), T(3, 2, 3, 3, seed=31), T(3, seed=32)
    assert gradcheck(lambda x, w, b: F.conv2d(x, w, b, stride, padding), [x, w, b])


def test_conv2d_without_bias():
    x, w = T(1, 1, 4, 4, seed=33), T(2, 1, 2, 2, seed=34)
    assert gradcheck(lambda x, w: F.conv2d(x, w), [x, w])


@pytest.mark.parametrize("k,s,p", [(2, 2, 0), (3, 1, 1), (3, 2, 1)])
def test_pools(k, s, p):
    x = Tensor(
        np.random.default_rng(35).permutation(2 * 2 * 6 * 6).reshape(2, 2, 6, 6) / 7.0,
        requires_grad=True,
    )  # fmt: skip  (valores distintos: sem empates no max)
    assert gradcheck(lambda x: F.max_pool2d(x, k, s, p), [x])
    assert gradcheck(lambda x: F.avg_pool2d(x, k, s, p), [x])


def test_embedding_and_padding_idx():
    w = T(5, 3, seed=36)
    idx = np.array([[0, 2, 2], [4, 1, 0]])
    assert gradcheck(lambda w: F.embedding(idx, w), [w])
    out = F.embedding(idx, w, padding_idx=2)
    out.sum().backward()
    assert np.allclose(w.grad[2], 0.0)  # linha de padding não recebe gradiente
    assert np.allclose(w.grad[0], 2.0)  # índice 0 aparece duas vezes


def test_layer_norm_and_batch_norm():
    x = T(4, 3, 5, seed=37)
    g, b = T(5, seed=38), T(5, seed=39)
    assert gradcheck(lambda x, g, b: F.layer_norm(x, 5, g, b), [x, g, b])
    w, bias = T(3, seed=40), T(3, seed=41)
    rm, rv = np.zeros(3), np.ones(3)
    assert gradcheck(
        lambda x, w, bias: F.batch_norm(x, None, None, w, bias, training=True), [x, w, bias]
    )
    assert gradcheck(lambda x: F.batch_norm(x, rm, rv, training=False), [x])


def test_lstm_and_gru_cells_through_time():
    rng = np.random.default_rng(42)
    lstm = mt.nn.LSTMCell(3, 4, rng=rng)
    gru = mt.nn.GRUCell(3, 4, rng=rng)
    rnn = mt.nn.RNNCell(3, 4, rng=rng)
    xs = T(5, 2, 3, seed=43)

    def run_lstm(xs, w):
        lstm.weight_hh.data = w.data  # w é o próprio parâmetro (mesmo array)
        state = None
        for t in range(xs.shape[0]):
            state = lstm(xs[t], state)
        return state[0] + state[1]

    assert gradcheck(lambda xs: run_lstm(xs, lstm.weight_hh), [xs])
    assert gradcheck(lambda w: run_lstm(xs.detach(), w), [lstm.weight_hh])

    def run(cell, xs):
        h = None
        for t in range(xs.shape[0]):
            h = cell(xs[t], h)
        return h

    assert gradcheck(lambda xs: run(gru, xs), [xs])
    assert gradcheck(lambda xs: run(rnn, xs), [xs])
    assert gradcheck(lambda b: run(gru, xs.detach()), [gru.bias_hh])
