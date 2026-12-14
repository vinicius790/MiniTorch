"""Quantização afim, observers, fake-quant (STE), quantização dinâmica e QAT."""

from __future__ import annotations

import numpy as np
import pytest

from minitorch import datasets, models, nn, optim
from minitorch import functional as F
from minitorch import quantization as Q
from minitorch.tensor import Tensor


def test_qrange_and_qparams():
    assert Q.qrange("int8") == (-128, 127)
    assert Q.qrange("int8", symmetric=True) == (-127, 127)
    assert Q.qrange("uint8") == (0, 255)
    with pytest.raises(ValueError):
        Q.qrange("int4")
    s, z = Q.calculate_qparams(-1.0, 3.0, "uint8")
    assert s == pytest.approx(4.0 / 255) and z == 64  # 0 → round(1/s) = 64
    s, z = Q.calculate_qparams(-2.0, 1.0, "int8", symmetric=True)
    assert s == pytest.approx(2.0 / 127) and z == 0
    s, z = Q.calculate_qparams(0.5, 2.0, "uint8")  # intervalo estendido até 0
    assert z == 0 and s == pytest.approx(2.0 / 255)
    s, z = Q.calculate_qparams(np.array([-1.0, -4.0]), np.array([1.0, 2.0]), symmetric=True)
    np.testing.assert_allclose(s, [1 / 127, 4 / 127])


@pytest.mark.parametrize("dtype,sym", [("int8", False), ("int8", True), ("uint8", False)])
def test_round_trip_error_is_at_most_half_a_step(dtype, sym):
    x = np.random.default_rng(0).uniform(-3, 5, size=1000)
    qt = Q.quantize_tensor(x, dtype, sym)
    assert qt.int_repr.dtype == (np.int8 if dtype == "int8" else np.uint8)
    err = np.abs(qt.dequantize() - x)
    assert err.max() <= qt.scale / 2 + 1e-12
    zero = Q.dequantize(
        Q.quantize(np.zeros(1), qt.scale, qt.zero_point, dtype, symmetric=sym),
        qt.scale,
        qt.zero_point,
    )
    assert zero[0] == 0.0  # o zero é representado exatamente
    assert qt.nbytes < x.nbytes / 7 and qt.shape == (1000,)


def test_per_channel_quantization():
    w = np.random.default_rng(1).normal(size=(4, 10)) * np.array([[0.01], [0.1], [1.0], [10.0]])
    qt = Q.quantize_tensor(w, symmetric=True, axis=0)
    assert qt.scale.shape == (4,)
    rel = np.abs(qt.dequantize() - w).max(axis=1) / np.abs(w).max(axis=1)
    assert rel.max() < 1 / 127  # cada canal usa toda a faixa
    per_tensor = Q.quantize_tensor(w, symmetric=True)
    assert np.abs(per_tensor.dequantize() - w)[0].max() > np.abs(qt.dequantize() - w)[0].max()
    assert Q.quantize_tensor(w.T, symmetric=True, axis=-1).axis == 1


def test_observers():
    mm = Q.MinMaxObserver()
    with pytest.raises(RuntimeError):
        mm.calculate_qparams()
    mm(np.array([1.0, -2.0]))
    mm(Tensor(np.array([3.0])))
    assert (mm.min_val, mm.max_val) == (-2.0, 3.0)
    ma = Q.MovingAverageMinMaxObserver(averaging_constant=0.5)
    ma(np.array([0.0, 4.0]))
    ma(np.array([0.0, 2.0]))
    assert ma.max_val == pytest.approx(3.0)
    pc = Q.PerChannelMinMaxObserver(axis=1)
    pc(np.array([[1.0, -5.0], [2.0, 3.0]]))
    np.testing.assert_allclose(pc.max_val, [2.0, 3.0])
    assert "MinMaxObserver" in repr(mm)
    with pytest.raises(ValueError):
        Q.MovingAverageMinMaxObserver(averaging_constant=0.0)


def test_fake_quantize_straight_through_gradient():
    x = Tensor(np.array([-3.0, -0.4, 0.26, 0.9, 5.0]), requires_grad=True)
    y = Q.fake_quantize(x, 1 / 127, 0, symmetric=True)  # faixa representável ±1
    np.testing.assert_allclose(y.data[1:4], np.round(x.data[1:4] * 127) / 127)
    assert y.data[0] == pytest.approx(-1.0) and y.data[-1] == pytest.approx(1.0)
    y.sum().backward()
    np.testing.assert_array_equal(x.grad, [0, 1, 1, 1, 0])


def test_fake_quantize_module_modes():
    fq = Q.FakeQuantize(Q.MinMaxObserver())
    x = Tensor(np.linspace(-1, 1, 11))
    out = fq(x)
    assert fq.observer.initialized and np.abs(out.data - x.data).max() <= 1 / 255 + 1e-12
    fq.eval()
    fq(Tensor(np.array([100.0])))
    assert fq.observer.max_val == 1.0  # congelado em eval
    fq.fake_quant_enabled = False
    assert fq(x) is x
    assert "MinMaxObserver" in repr(fq)


def _trained_mlp():
    X, y = datasets.make_spirals(300, noise=0.1, seed=0)
    model = models.MLP(2, [32, 32], 3, activation="tanh", rng=np.random.default_rng(0))
    opt = optim.Adam(model.parameters(), lr=0.02)
    for _ in range(300):
        opt.zero_grad()
        F.cross_entropy(model(Tensor(X)), y).backward()
        opt.step()
    model.eval()
    return model, X, y


def _acc(model, X, y):
    return float((model(Tensor(X)).data.argmax(1) == y).mean())


def test_quantize_dynamic_keeps_accuracy_and_shrinks_model():
    model, X, y = _trained_mlp()
    ref_logits = model(Tensor(X)).data
    ref_acc = _acc(model, X, y)
    size_before = Q.model_size_bytes(model)
    Q.quantize_dynamic(model)
    assert all(not isinstance(m, nn.Linear) for m in model.modules())
    assert Q.model_size_bytes(model) < size_before / 4
    out = model(Tensor(X)).data
    # 3 camadas com entrada uint8 dinâmica: erro de alguns % da faixa dos logits
    assert np.abs(out - ref_logits).max() < 0.1 * np.abs(ref_logits).max()
    assert _acc(model, X, y) >= ref_acc - 0.02
    q = next(m for m in model.modules() if isinstance(m, Q.DynamicQuantizedLinear))
    assert q.weight_int8.dtype == np.int8 and "dtype=int8" in repr(q)
    assert np.abs(q.dequantized_weight()).max() > 0
    with pytest.raises(ValueError):
        Q.quantize_dynamic(nn.Sequential(nn.ReLU()))
    with pytest.raises(TypeError):
        Q.quantize_dynamic(nn.Linear(2, 2))


def test_qat_then_convert_matches_integer_inference():
    model, X, y = _trained_mlp()
    model.train()
    Q.prepare_qat(model)
    assert any(isinstance(m, Q.QATLinear) for m in model.modules())
    opt = optim.Adam(model.parameters(), lr=0.005)
    for _ in range(40):
        opt.zero_grad()
        loss = F.cross_entropy(model(Tensor(X)), y)
        loss.backward()
        opt.step()
    model.eval()
    qat_out = model(Tensor(X)).data
    assert _acc(model, X, y) > 0.9
    Q.convert(model)
    assert any(isinstance(m, Q.QuantizedLinear) for m in model.modules())
    int_out = model(Tensor(X)).data
    np.testing.assert_allclose(int_out, qat_out, rtol=1e-4, atol=1e-4)  # mesma grade de quantização
    with pytest.raises(ValueError):
        Q.convert(model)
    with pytest.raises(ValueError):
        Q.prepare_qat(nn.Sequential(nn.ReLU()))


def test_convert_requires_calibration():
    model = nn.Sequential(nn.Linear(2, 2))
    Q.prepare_qat(model)
    with pytest.raises(RuntimeError, match="calibração"):
        Q.convert(model)
    assert "in_features=2" in repr(model[0])
