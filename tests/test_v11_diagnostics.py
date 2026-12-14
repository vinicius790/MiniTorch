import numpy as np
import pytest

from minitorch import nn
from minitorch.diagnostics import activation_stats, gradient_flow_report
from minitorch.tensor import Tensor


def _model():
    return nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))


def test_gradient_status():
    m = _model()
    ps = dict(m.named_parameters())
    names = list(ps)
    ps[names[0]].grad = np.ones_like(ps[names[0]].data)
    ps[names[1]].grad = np.full_like(ps[names[1]].data, 1e-12)
    rep = {r["name"]: r for r in gradient_flow_report(m)}
    assert rep[names[0]]["status"] == "ok"
    assert rep[names[1]]["status"] == "vanishing"
    assert rep[names[2]]["status"] == "no_grad"


def test_activation_stats():
    m = _model()
    x = Tensor(np.random.randn(5, 3))
    st = activation_stats(m, x)
    assert [s["type"] for s in st] == ["Linear", "ReLU", "Linear"]
    assert st[0]["shape"] == (5, 4)
    assert all(s["is_finite"] for s in st)
    assert 0.0 <= st[1]["zero_fraction"] <= 1.0
    assert not m._forward_hooks


def test_mode_restored_on_exception():
    m = _model()
    m.eval()
    m[0].train()
    before = [mod.training for mod in m.modules()]
    with pytest.raises(Exception):
        activation_stats(m, Tensor(np.zeros((2, 7))))
    assert [mod.training for mod in m.modules()] == before
