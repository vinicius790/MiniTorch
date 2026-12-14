import numpy as np
import pytest

from minitorch.autograd import gradcheck
from minitorch.nn.linear import Linear
from minitorch.nn.peft import BottleneckAdapter, IA3Linear, trainable_parameter_summary
from minitorch.tensor import Tensor


@pytest.mark.parametrize("ff", [False, True])
def test_ia3_gradcheck(ff):
    m = IA3Linear(Linear(4, 3), is_feedforward=ff)
    m.ia3_l.data = np.random.default_rng(0).normal(1, 0.3, m.ia3_l.data.shape)
    x = Tensor(np.random.default_rng(1).normal(size=(2, 4)), requires_grad=True)
    assert gradcheck(lambda x, l: m(x), [x, m.ia3_l])


@pytest.mark.parametrize("ff", [False, True])
def test_ia3_merge(ff):
    m = IA3Linear(Linear(4, 3), is_feedforward=ff)
    m.ia3_l.data = np.random.default_rng(0).normal(1, 0.3, m.ia3_l.data.shape)
    x = Tensor(np.random.default_rng(1).normal(size=(2, 4)))
    ref = m(x).data.copy()
    w0 = m.base.weight.data.copy()
    m.merge()
    np.testing.assert_allclose(m(x).data, ref, atol=1e-10)
    m.unmerge()
    np.testing.assert_allclose(m.base.weight.data, w0, atol=1e-12)
    np.testing.assert_allclose(m(x).data, ref, atol=1e-10)


def test_ia3_dtype_float32():
    base = Linear(4, 3)
    base.weight.data = base.weight.data.astype(np.float32)
    if base.bias is not None:
        base.bias.data = base.bias.data.astype(np.float32)
    m = IA3Linear(base)
    assert m.ia3_l.data.dtype == np.float32
    m.merge()
    assert m.base.weight.data.dtype == np.float32
    m.unmerge()
    assert m.base.weight.data.dtype == np.float32


def test_adapter_identity_and_grad():
    a = BottleneckAdapter(4, 3)
    x = Tensor(np.random.default_rng(2).normal(size=(2, 4)), requires_grad=True)
    np.testing.assert_allclose(a(x).data, x.data)
    a.up.weight.data = np.random.default_rng(3).normal(size=a.up.weight.data.shape)
    assert gradcheck(lambda x: a(x), [x])


def test_summary():
    m = IA3Linear(Linear(4, 3))
    s = trainable_parameter_summary(m)
    assert s["trainable_params"] == 3 and s["all_params"] == 18
    assert s["trainable_pct"] == pytest.approx(100 * 3 / 18)
