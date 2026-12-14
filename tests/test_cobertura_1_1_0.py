"""Testes dos caminhos ainda não exercitados (validações, reprs, inicializações, prefetch)."""

import inspect
import math
import threading
import time

import numpy as np
import pytest

import minitorch as mt
from minitorch.functional._utils import _pair
from minitorch.nn import init
from minitorch.tensor import Tensor
from minitorch.utils.checkpoint import checkpoint


# ----------------------------------------------------------------- nn.init
@pytest.mark.parametrize(
    "name,expected",
    [
        ("linear", 1.0),
        ("conv2d", 1.0),
        ("sigmoid", 1.0),
        ("identity", 1.0),
        ("tanh", 5.0 / 3.0),
        ("relu", math.sqrt(2.0)),
        ("selu", 0.75),
    ],
)
def test_calculate_gain_table(name, expected):
    assert init.calculate_gain(name) == pytest.approx(expected)


def test_calculate_gain_leaky_relu_and_unknown():
    assert init.calculate_gain("leaky_relu") == pytest.approx(math.sqrt(2.0 / (1 + 0.01**2)))
    assert init.calculate_gain("leaky_relu", 0.2) == pytest.approx(math.sqrt(2.0 / (1 + 0.04)))
    with pytest.raises(ValueError, match="desconhecida"):
        init.calculate_gain("swish")


@pytest.mark.parametrize("shape", [(3, 7), (7, 3), (4, 4)])
def test_orthogonal_rows_and_columns_are_orthonormal(shape):
    w = Tensor(np.zeros(shape))
    init.orthogonal_(w, gain=2.0, rng=np.random.default_rng(0))
    m = w.data / 2.0
    if shape[0] <= shape[1]:
        assert np.allclose(m @ m.T, np.eye(shape[0]), atol=1e-10)
    else:
        assert np.allclose(m.T @ m, np.eye(shape[1]), atol=1e-10)


def test_orthogonal_and_eye_validate_input():
    with pytest.raises(ValueError, match="pelo menos 2 dimensões"):
        init.orthogonal_(Tensor(np.zeros(4)))
    with pytest.raises(ValueError, match="2D"):
        init.eye_(Tensor(np.zeros((2, 2, 2))))


def test_fan_mode_is_validated():
    with pytest.raises(ValueError, match="fan_in"):
        init.kaiming_uniform_(Tensor(np.zeros((3, 4))), mode="fan_middle")


# ----------------------------------------------------------- conv / pooling
def test_conv_constructor_validation():
    with pytest.raises(ValueError, match="kernel_size"):
        mt.nn.Conv1d(2, 3, kernel_size=0)
    with pytest.raises(ValueError, match="canais"):
        mt.nn.Conv2d(0, 3, 2)
    with pytest.raises(ValueError, match="canais"):
        mt.nn.Conv2d(2, 3, 2, padding=-1)
    with pytest.raises(ValueError, match="divisíveis"):
        mt.nn.Conv2d(3, 4, 2, groups=2)


def test_pair_validation():
    assert _pair(3) == (3, 3)
    with pytest.raises(ValueError, match="int ou um par"):
        _pair((1, 2, 3), "kernel")


def test_adaptive_max_pool2d_matches_blockwise_max():
    x = np.arange(16.0).reshape(1, 1, 4, 4)
    out = mt.nn.AdaptiveMaxPool2d(2)(Tensor(x)).data
    expected = x.reshape(1, 1, 2, 2, 2, 2).max(axis=(3, 5))
    assert np.array_equal(out, expected)


def test_upsample_and_pixelshuffle_reprs():
    assert "scale_factor=2" in repr(mt.nn.Upsample(scale_factor=2, mode="bilinear"))
    assert "mode='bilinear'" in repr(mt.nn.Upsample(scale_factor=2, mode="bilinear"))
    assert "upscale_factor=2" in repr(mt.nn.PixelShuffle(2))
    assert "downscale_factor=2" in repr(mt.nn.PixelUnshuffle(2))


def test_every_nn_module_has_a_working_repr():
    """Smoke test: toda camada que se constrói sem argumentos tem repr com o próprio nome."""
    built = 0
    for name, cls in inspect.getmembers(mt.nn, inspect.isclass):
        if not issubclass(cls, mt.nn.Module) or cls is mt.nn.Module:
            continue
        try:
            module = cls()
        except TypeError:
            continue  # precisa de argumentos obrigatórios; coberto em outros testes
        built += 1
        assert name in repr(module)
    assert built > 30


# --------------------------------------------------------- containers e clipping
def test_module_list_indexing_and_iteration():
    ml = mt.nn.ModuleList([mt.nn.Linear(2, 2), mt.nn.ReLU(), mt.nn.Linear(2, 1)])
    sub = ml[0:2]
    assert isinstance(sub, mt.nn.ModuleList) and len(sub) == 2
    assert isinstance(ml[-1], mt.nn.Linear)
    with pytest.raises(IndexError):
        _ = ml[5]  # indexação nativa de lista
    with pytest.raises(IndexError, match="fora do intervalo"):
        ml[5] = mt.nn.ReLU()  # validação própria do __setitem__
    with pytest.raises(NotImplementedError, match="não tem forward"):
        ml(Tensor(np.zeros((1, 2))))


def test_module_dict_access():
    md = mt.nn.ModuleDict({"a": mt.nn.Linear(2, 2), "b": mt.nn.ReLU()})
    assert isinstance(md["a"], mt.nn.Linear)
    assert list(md.keys()) == ["a", "b"]
    assert len(list(md.values())) == 2
    assert [k for k, _ in md.items()] == ["a", "b"]
    assert list(md) == ["a", "b"]
    with pytest.raises(NotImplementedError, match="chave"):
        md(Tensor(np.zeros((1, 2))))


def test_clip_gradients_validate_limits():
    p = mt.nn.Parameter(np.ones(3))
    with pytest.raises(ValueError, match="max_norm"):
        mt.nn.utils.clip_grad_norm_([p], -1.0)
    with pytest.raises(ValueError, match="clip_value"):
        mt.nn.utils.clip_grad_value_([p], -1.0)


# ------------------------------------------------------------- dados e prefetch
def test_random_split_fractions_distribute_rounding():
    ds = mt.data.TensorDataset(np.arange(10.0))
    parts = mt.data.random_split(ds, [0.33, 0.33, 0.34], seed=0)
    assert sum(len(p) for p in parts) == 10


def test_weighted_sampler_validation():
    with pytest.raises(ValueError, match="sem reposição"):
        list(mt.data.WeightedRandomSampler([1.0, 0.0, 0.0], num_samples=2, replacement=False))


def test_prefetch_full_queue_and_early_stop_do_not_leak():
    before = threading.active_count()
    X = np.arange(40.0).reshape(20, 2)
    dl = mt.data.DataLoader(mt.data.TensorDataset(X), batch_size=2, prefetch=1)
    seen = [b[0].data.tolist() for b in dl]  # consumidor lento força fila cheia
    assert len(seen) == 10
    it = iter(dl)
    next(it)
    time.sleep(0.05)  # produtor bloqueado em put() com a fila cheia
    it.close()
    deadline = time.time() + 5
    while threading.active_count() > before and time.time() < deadline:
        time.sleep(0.01)
    assert threading.active_count() == before


# --------------------------------------------------------------- tune e checkpoint
def test_tune_distribution_reprs():
    assert repr(mt.tune.Uniform(0.0, 1.0)) == "Uniform(0.0, 1.0)"
    assert repr(mt.tune.IntUniform(1, 5)) == "IntUniform(1, 5)"


def test_checkpoint_detects_nondeterministic_recomputation():
    calls = []

    def fn(x):
        calls.append(1)
        return x * 2.0 if len(calls) == 1 else x[:1] * 2.0  # recomputação muda o shape

    x = Tensor(np.arange(3.0), requires_grad=True)
    y = checkpoint(fn, x)
    with pytest.raises(RuntimeError, match="recomputação"):
        y.sum().backward()


def test_sam_rejects_negative_rho():
    w = mt.nn.Parameter(np.ones(2))
    with pytest.raises(ValueError, match="rho"):
        mt.optim.SAM([w], mt.optim.SGD, lr=0.1, rho=-1.0)
