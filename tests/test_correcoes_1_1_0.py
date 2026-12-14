"""Regressões da versão 1.1.0: índices float, pow, backward estrito e einsum completo."""

import threading
import time

import numpy as np
import pytest

import minitorch as mt
from minitorch import autograd
from minitorch import functional as F
from minitorch import metrics
from minitorch.distributions import Categorical
from minitorch.functional.graph import _index
from minitorch.tensor import Tensor


# ------------------------------------------------ índices: nunca truncar em silêncio
def test_getitem_rejects_non_integer_float_index():
    t = Tensor(np.arange(6.0).reshape(3, 2))
    with pytest.raises(IndexError, match="inteiros"):
        _ = t[Tensor([0.7])]


def test_getitem_accepts_integral_float_index():
    t = Tensor(np.arange(6.0).reshape(3, 2))
    assert np.array_equal(t[Tensor([1.0, 2.0])].data, t.data[[1, 2]])


def test_metrics_reject_fractional_labels():
    with pytest.raises(ValueError, match="inteiros"):
        metrics.accuracy(np.array([0, 1]), np.array([0.7, 1.0]))
    assert metrics.accuracy(np.array([0, 1]), np.array([0.0, 1.0])) == 1.0


def test_categorical_log_prob_rejects_fractional_values():
    d = Categorical(logits=Tensor(np.zeros((1, 3))))
    with pytest.raises(ValueError, match="inteiros"):
        d.log_prob(np.array([[0.5]]))


def test_graph_index_rejects_fractional_index():
    with pytest.raises(ValueError, match="inteiros"):
        _index(np.array([0.2, 1.0]), 2)
    assert _index(np.array([0.0, 1.0]), 2).dtype == np.int64


# ----------------------------------------------------------- pow (gradiente no expoente)
def test_pow_exponent_gradient_is_nan_for_negative_base():
    e = Tensor(np.array([2.0]), requires_grad=True)
    (Tensor(np.array([-2.0])) ** e).sum().backward()
    assert np.isnan(e.grad).all()  # log de base negativa é indefinido


def test_pow_exponent_gradient_is_zero_at_zero_base_for_nonnegative_exponent():
    e = Tensor(np.array([2.0]), requires_grad=True)
    (Tensor(np.array([0.0])) ** e).sum().backward()
    assert np.array_equal(e.grad, [0.0])


def test_pow_gradients_positive_base():
    base = Tensor(np.array([0.5, 1.5]), requires_grad=True)
    expo = Tensor(np.array([0.7, 2.0]), requires_grad=True)
    assert autograd.gradcheck(lambda x, y: x**y, [base, expo])


# -------------------------------------------------------------- backward: shape exato
def test_backward_rejects_broadcastable_but_wrong_gradient_shape():
    x = Tensor(np.ones((2, 3)), requires_grad=True)
    y = x * 2
    with pytest.raises(ValueError, match="não bate"):
        y.backward(np.ones(3))
    with pytest.raises(ValueError, match="não bate"):
        y.backward(np.ones((2, 1)))


def test_backward_accepts_exact_and_scalar_gradient_shapes():
    x = Tensor(np.array([3.0]), requires_grad=True)
    (x * 2).backward(np.array([1.0]))
    assert np.array_equal(x.grad, [2.0])
    z = Tensor(np.array(3.0), requires_grad=True)
    (z * 2).backward(np.array([1.0]))  # saída escalar aceita grad de shape (1,)
    assert np.isclose(z.grad, 2.0)


# ------------------------------------------------------------------- einsum completo
def _cmp(spec, *arrs):
    ts = [Tensor(a.copy(), requires_grad=True) for a in arrs]
    out = mt.einsum(spec, *ts)
    assert np.allclose(out.data, np.einsum(spec, *arrs)), spec
    assert autograd.gradcheck(lambda *xs: mt.einsum(spec, *xs), ts), spec


def test_einsum_trace_and_diagonal():
    a = np.random.default_rng(0).normal(size=(4, 4))
    _cmp("ii->", a)
    _cmp("ii->i", a)


def test_einsum_batched_diagonal():
    _cmp("bii->bi", np.random.default_rng(1).normal(size=(2, 3, 3)))


def test_einsum_ellipsis_batch_matmul():
    rng = np.random.default_rng(2)
    _cmp("...ij,...jk->...ik", rng.normal(size=(2, 3, 4)), rng.normal(size=(2, 4, 5)))


def test_einsum_ellipsis_broadcasts_batch_dims():
    rng = np.random.default_rng(3)
    # batch 1 contra 3: broadcasting das reticências, com gradiente reduzido ao shape original
    _cmp("...i,...i->...", rng.normal(size=(1, 4)), rng.normal(size=(3, 4)))


def test_einsum_ellipsis_implicit_output_and_middle_position():
    rng = np.random.default_rng(4)
    _cmp("...i,...i", rng.normal(size=(2, 4)), rng.normal(size=(2, 4)))
    _cmp("a...b->b...a", rng.normal(size=(2, 3, 4)))


def test_einsum_rejects_invalid_specs():
    a = Tensor(np.ones((2, 2)))
    with pytest.raises(ValueError):
        mt.einsum("ij->ik", a)  # 'k' ausente nas entradas
    with pytest.raises(ValueError):
        mt.einsum("i...j...->i", a)  # reticências duas vezes
    with pytest.raises(ValueError):
        mt.einsum("ij,jk->ik", Tensor(np.ones((2, 3))), Tensor(np.ones((4, 2))))  # j: 3 vs 4


def test_grad_outputs_shape_is_strict():
    x = Tensor(np.ones((2, 3)), requires_grad=True)
    y = x * 2
    with pytest.raises(ValueError, match="não bate"):
        autograd.grad(y, [x], grad_outputs=np.ones(3))


# ------------------------------------------------------ RNN: estado inicial explícito
@pytest.mark.parametrize("bidirectional", [False, True])
def test_lstm_explicit_zero_state_equals_default(bidirectional):
    mt.manual_seed(0)
    lstm = mt.nn.LSTM(3, 4, num_layers=2, bidirectional=bidirectional)
    x = Tensor(np.random.default_rng(1).normal(size=(5, 2, 3)))
    dirs = 2 if bidirectional else 1
    z = Tensor(np.zeros((2 * dirs, 2, 4)))
    assert np.allclose(lstm(x)[0].data, lstm(x, (z, z))[0].data)


@pytest.mark.parametrize("bidirectional", [False, True])
def test_lstm_gradient_wrt_initial_states(bidirectional):
    mt.manual_seed(0)
    lstm = mt.nn.LSTM(3, 4, num_layers=2, bidirectional=bidirectional)
    x = Tensor(np.random.default_rng(1).normal(size=(5, 2, 3)))
    dirs = 2 if bidirectional else 1
    h = Tensor(np.random.default_rng(2).normal(size=(2 * dirs, 2, 4)), requires_grad=True)
    c = Tensor(np.random.default_rng(3).normal(size=(2 * dirs, 2, 4)), requires_grad=True)
    assert autograd.gradcheck(lambda hh, cc: lstm(x, (hh, cc))[0], [h, c])


def test_gru_gradient_wrt_initial_state():
    gru = mt.nn.GRU(3, 4)
    x = Tensor(np.random.default_rng(4).normal(size=(4, 2, 3)))
    h = Tensor(np.random.default_rng(5).normal(size=(1, 2, 4)), requires_grad=True)
    assert autograd.gradcheck(lambda hh: gru(x, hh)[0], [h])


# ------------------------------------------------------------- DataLoader: prefetch
def _values(dl):
    return [np.asarray(b[0].data if hasattr(b[0], "data") else b[0]).tolist() for b in dl]


def test_prefetch_gives_identical_batches_and_order():
    X = np.arange(40.0).reshape(20, 2)
    y = np.arange(20)
    base = mt.data.DataLoader(mt.data.TensorDataset(X, y), batch_size=3, shuffle=True, seed=7)
    pre = mt.data.DataLoader(
        mt.data.TensorDataset(X, y), batch_size=3, shuffle=True, seed=7, prefetch=3
    )
    assert _values(base) == _values(pre)


def test_prefetch_keeps_random_transform_draws_in_order():
    """Augmentation aleatória com RNG próprio: o prefetch não pode mudar a sequência de sorteios."""
    from minitorch import transforms as T

    class Items(mt.data.Dataset):
        def __len__(self):
            return 12

        def __getitem__(self, i):
            return np.ones((1, 4, 4)) * i

    def loader(prefetch):
        flip = T.RandomHorizontalFlip(p=0.5, rng=np.random.default_rng(3))
        aug = mt.data.TransformDataset(Items(), flip)
        return mt.data.DataLoader(aug, batch_size=4, prefetch=prefetch)

    a = [b.data.copy() for b in loader(0)]
    b = [x.data.copy() for x in loader(2)]
    assert all(np.array_equal(p, q) for p, q in zip(a, b))


def test_prefetch_early_break_stops_background_thread():
    before = threading.active_count()
    X = np.arange(200.0).reshape(100, 2)
    dl = mt.data.DataLoader(mt.data.TensorDataset(X), batch_size=2, prefetch=2)
    it = iter(dl)
    next(it)
    it.close()  # o consumidor desiste no meio
    deadline = time.time() + 5
    while threading.active_count() > before and time.time() < deadline:
        time.sleep(0.01)
    assert threading.active_count() == before


def test_prefetch_propagates_dataset_errors():
    class Broken(mt.data.Dataset):
        def __len__(self):
            return 5

        def __getitem__(self, i):
            if i == 3:
                raise RuntimeError("falha de leitura")
            return np.zeros(2)

    dl = mt.data.DataLoader(Broken(), batch_size=1, prefetch=2)
    with pytest.raises(RuntimeError, match="falha de leitura"):
        list(dl)


def test_prefetch_argument_is_validated():
    with pytest.raises(ValueError):
        mt.data.DataLoader(mt.data.TensorDataset(np.zeros((4, 2))), prefetch=-1)


def test_positional_encoding_validates_input_shape():
    pe = mt.nn.PositionalEncoding(8, max_len=10)
    with pytest.raises(ValueError, match="PositionalEncoding"):
        pe(Tensor(np.zeros((3,))))
    with pytest.raises(ValueError, match="PositionalEncoding"):
        pe(Tensor(np.zeros((3, 2, 4))))  # d_model errado
    assert pe(Tensor(np.zeros((3, 2, 8)))).shape == (3, 2, 8)


def test_positional_encoding_odd_d_model_is_correct():
    pe = np.asarray(mt.nn.PositionalEncoding(5, max_len=6).pe)
    pos = np.arange(6)[:, None]
    div = np.exp(np.arange(0, 5, 2) * (-np.log(10000.0) / 5))
    assert np.allclose(pe[:, 0::2], np.sin(pos * div))
    assert np.allclose(pe[:, 1::2], np.cos(pos * div)[:, :2])
