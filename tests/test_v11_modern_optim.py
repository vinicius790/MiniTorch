import warnings

import numpy as np
import pytest

from minitorch.optim.modern import Muon, SignSGD, SophiaG, newton_schulz_orthogonalize
from minitorch.tensor import Tensor


def _param(shape):
    rng = np.random.default_rng(0)
    t = Tensor(rng.standard_normal(shape))
    t.data = t.data.astype(np.float32)
    return t


def _loss(p):
    return float(np.sum(p.data.astype(np.float64) ** 2))


@pytest.mark.parametrize(
    "make",
    [
        lambda ps: SignSGD(ps, lr=1e-2),
        lambda ps: SophiaG(ps, lr=1e-2),
        lambda ps: Muon(ps, lr=1e-2),
    ],
)
def test_reduces_quadratic(make):
    p = _param((4, 3))
    opt = make([p])
    start = _loss(p)
    for _ in range(30):
        p.grad = 2 * p.data
        opt.step()
    assert _loss(p) < start
    assert p.data.dtype == np.float32


def test_muon_1d_and_zero_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = newton_schulz_orthogonalize(np.zeros((3, 5), dtype=np.float32))
        assert not np.any(out)
        p = _param((4,))
        opt = Muon([p])
        p.grad = np.ones(4, dtype=np.float32)
        opt.step()
        q = _param((2, 2))
        opt = Muon([q])
        q.grad = np.zeros((2, 2), dtype=np.float32)
        opt.step()
    assert p.data.dtype == np.float32


@pytest.mark.parametrize(
    "cls,kw",
    [
        (SignSGD, dict(momentum=1.5)),
        (SignSGD, dict(weight_decay=-1)),
        (SophiaG, dict(betas=(1.0, 0.9))),
        (SophiaG, dict(rho=0)),
        (Muon, dict(ns_steps=0)),
        (Muon, dict(lr=-1)),
    ],
)
def test_invalid(cls, kw):
    with pytest.raises(ValueError):
        cls([_param((2, 2))], **kw)
