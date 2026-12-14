"""Pendências finais: cross_entropy com pesos e ignore_index, ModuleDict, top_k e interpolate."""

import numpy as np
import pytest

from minitorch import functional as F
from minitorch.autograd import gradcheck
from minitorch.nn import CrossEntropyLoss, ModuleDict, ReLU
from minitorch.tensor import Tensor

RNG = np.random.default_rng(0)
Y = np.array([0, -100, 1, 3, 2])  # -100 = ignore_index padrão
W = np.array([0.5, 2.0, 1.0, 3.0])


def _logits():
    return Tensor(RNG.standard_normal((5, 4)), requires_grad=True)


@pytest.mark.parametrize("red", ["mean", "sum", "none"])
def test_gradcheck_weight_and_ignore_index(red):
    gradcheck(lambda l: F.cross_entropy(l, Y, red, 0.0, W), [_logits()])


def test_gradcheck_soft_labels_with_weight_and_smoothing():
    t = Tensor(RNG.uniform(0.1, 1.0, (5, 4)), requires_grad=True)
    gradcheck(lambda l, tt: F.cross_entropy(l, tt, "mean", 0.1, W), [_logits(), t])


def test_unit_weight_equals_no_weight():
    l = _logits()
    a = F.cross_entropy(l, Y, "mean").data
    b = F.cross_entropy(l, Y, "mean", 0.0, np.ones(4)).data
    assert np.allclose(a, b)


def test_ignored_rows_equal_dropped_rows():
    l = _logits()
    keep = Y != -100
    a = F.cross_entropy(l, Y, "mean", 0.0, W).data
    b = F.cross_entropy(Tensor(l.data[keep]), Y[keep], "mean", 0.0, W).data
    assert np.allclose(a, b)


def test_weighted_mean_matches_formula():
    l = _logits()
    logp = l.data - np.log(np.exp(l.data).sum(axis=1, keepdims=True))
    keep = Y != -100
    nll = -logp[np.arange(5)[keep], Y[keep]]
    wy = W[Y[keep]]
    expected = (wy * nll).sum() / wy.sum()
    assert np.isclose(float(F.cross_entropy(l, Y, "mean", 0.0, W).data), expected)


def test_all_ignored_mean_is_nan():
    out = F.cross_entropy(_logits(), np.full(5, -100))
    assert np.isnan(float(out.data))


def test_invalid_weight_shape_rejected():
    with pytest.raises(ValueError, match="weight"):
        F.cross_entropy(_logits(), Y, weight=np.ones(3))


def test_module_matches_functional():
    l = _logits()
    mod = CrossEntropyLoss(weight=W, ignore_index=-100)
    assert np.allclose(mod(l, Y).data, F.cross_entropy(l, Y, "mean", 0.0, W, -100).data)


def test_moduledict_delete_missing_key_raises_keyerror():
    md = ModuleDict({"a": ReLU()})
    with pytest.raises(KeyError):
        del md["x"]
    del md["a"]
    assert "a" not in md


def test_top_k_rejects_nonpositive_k():
    from minitorch.metrics import top_k_accuracy

    with pytest.raises(ValueError, match="k"):
        top_k_accuracy(np.eye(3), np.arange(3), k=0)


def test_interpolate_nearest_scale_factor_uses_inverse_ratio():
    x = np.arange(25.0).reshape(1, 1, 5, 5)
    out = F.interpolate(Tensor(x), scale_factor=1.5, mode="nearest").data[0, 0]
    idx = np.array([0, 0, 1, 2, 2, 3, 4])  # floor(i / 1.5) como no PyTorch
    assert out.shape == (7, 7)
    assert np.array_equal(out, x[0, 0][np.ix_(idx, idx)])
