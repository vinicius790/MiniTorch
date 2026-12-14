"""Checkpoint de gradiente, detecção de anomalias, profiler e hvp."""

from __future__ import annotations

import json

import numpy as np
import pytest

import minitorch as mt
from minitorch import nn, profiler
from minitorch.autograd import detect_anomaly, hessian, hvp, is_anomaly_enabled, set_detect_anomaly
from minitorch.tensor import Function, Tensor, _wrap
from minitorch.utils.checkpoint import checkpoint, checkpoint_sequential


def _net(seed: int = 0) -> nn.Sequential:
    rng = np.random.default_rng(seed)
    return nn.Sequential(
        nn.Linear(6, 16, rng=rng),
        nn.Tanh(),
        nn.Dropout(0.3),
        nn.Linear(16, 16, rng=rng),
        nn.GELU(),
        nn.Linear(16, 3, rng=rng),
    )


def _grads(model: nn.Module) -> list:
    return [p.grad.copy() for p in model.parameters()]


# ------------------------------------------------------------------ checkpoint
def test_checkpoint_matches_plain_backward_including_dropout():
    x = np.random.default_rng(1).normal(size=(5, 6))
    plain, ckpt = _net(), _net()

    mt.manual_seed(42)
    xa = Tensor(x, requires_grad=True)
    (plain(xa) ** 2).sum().backward()

    mt.manual_seed(42)
    xb = Tensor(x, requires_grad=True)
    out = checkpoint(ckpt, xb)
    mt.manual_seed(7)  # consumir/alterar o RNG entre forward e backward não pode afetar
    (out**2).sum().backward()

    for ga, gb in zip(_grads(plain), _grads(ckpt)):
        np.testing.assert_allclose(ga, gb, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(xa.grad, xb.grad, rtol=1e-12, atol=1e-12)


def test_checkpoint_does_not_keep_inner_graph():
    model = _net()
    x = Tensor(np.ones((2, 6)), requires_grad=True)
    out = checkpoint(model, x)
    assert type(out.grad_fn).__name__ == "_Checkpoint"
    parents = out.grad_fn.parents
    assert parents[0] is x and len(parents) == 1 + len(list(model.parameters()))


def test_checkpoint_restores_rng_after_backward():
    model = _net()
    mt.manual_seed(3)
    out = checkpoint(model, Tensor(np.ones((2, 6))))
    state_before = mt.get_rng().bit_generator.state
    out.sum().backward()
    assert mt.get_rng().bit_generator.state == state_before


def test_checkpoint_plain_function_with_explicit_params_and_non_tensor_args():
    w = Tensor(np.random.default_rng(0).normal(size=(3, 3)), requires_grad=True)
    x = Tensor(np.random.default_rng(1).normal(size=(4, 3)), requires_grad=True)

    def f(inp, power):
        return ((inp @ w).tanh() ** power).sum()

    f(x, 2).backward()
    gw, gx = w.grad.copy(), x.grad.copy()
    w.grad = x.grad = None
    checkpoint(f, x, 2, params=[w]).backward()
    np.testing.assert_allclose(w.grad, gw, rtol=1e-12)
    np.testing.assert_allclose(x.grad, gx, rtol=1e-12)


def test_checkpoint_param_hooks_run_once():
    model = nn.Linear(3, 2, rng=np.random.default_rng(0))
    calls = []
    model.weight.register_hook(lambda g: calls.append(1))
    checkpoint(model, Tensor(np.ones((2, 3)))).sum().backward()
    assert len(calls) == 1


def test_checkpoint_rejects_non_tensor_output():
    with pytest.raises(TypeError, match="único Tensor"):
        checkpoint(lambda t: (t, t), Tensor(np.ones(2), requires_grad=True))


def test_checkpoint_sequential_matches_plain():
    x = np.random.default_rng(2).normal(size=(4, 6))
    a, b = _net(), _net()
    mt.manual_seed(0)
    (a(Tensor(x)) ** 2).mean().backward()
    mt.manual_seed(0)
    (checkpoint_sequential(b, 3, Tensor(x)) ** 2).mean().backward()
    for ga, gb in zip(_grads(a), _grads(b)):
        np.testing.assert_allclose(ga, gb, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError):
        checkpoint_sequential(b, 0, Tensor(x))
    with pytest.raises(ValueError):
        checkpoint_sequential([], 1, Tensor(x))


def test_checkpoint_under_no_grad_returns_detached():
    model = _net()
    with mt.no_grad():
        out = checkpoint(model, Tensor(np.ones((1, 6))))
    assert not out.requires_grad


# ------------------------------------------------------------------- anomalia
def test_detect_anomaly_points_to_the_failing_op():
    x = Tensor(np.array([0.0, 1.0]), requires_grad=True)
    with detect_anomaly():
        assert is_anomaly_enabled()
        y = x.sqrt()  # d sqrt/dx em 0 = inf
        with pytest.raises(RuntimeError, match="Sqrt.backward produziu NaN/Inf") as exc:
            y.sum().backward()
    assert "test_autograd_advanced.py" in str(exc.value)  # pilha do forward aponta para cá
    assert not is_anomaly_enabled()


def test_without_anomaly_mode_nan_passes_silently():
    x = Tensor(np.array([0.0, 1.0]), requires_grad=True)
    with np.errstate(divide="ignore"):
        x.sqrt().sum().backward()
    assert np.isinf(x.grad[0])


def test_detect_anomaly_check_forward():
    x = Tensor(np.array([-1.0, 1.0]), requires_grad=True)
    with detect_anomaly(check_forward=True), np.errstate(invalid="ignore"):
        with pytest.raises(RuntimeError, match="Log produziu NaN/Inf no forward"):
            x.log()


def test_anomaly_mode_does_not_change_gradients():
    model = _net()
    model.eval()
    x = Tensor(np.random.default_rng(0).normal(size=(3, 6)))
    model(x).sum().backward()
    ref = _grads(model)
    model.zero_grad()
    with set_detect_anomaly(True):
        model(x).sum().backward()
    for a, b in zip(ref, _grads(model)):
        np.testing.assert_array_equal(a, b)


def test_anomaly_message_for_node_created_outside_mode():
    x = Tensor(np.array([0.0]), requires_grad=True)
    y = x.sqrt()
    with detect_anomaly(), pytest.raises(RuntimeError, match="pilha indisponível"):
        y.sum().backward()


# ------------------------------------------------------------------- profiler
def test_profiler_counts_forward_and_backward_calls(tmp_path):
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    x = Tensor(np.ones((3, 4)))
    with profiler.profile(record_shapes=True) as prof:
        with profiler.record_function("passo"):
            model(x).sum().backward()
    stats = {(s.name, s.shapes): s for s in prof.key_averages()}
    matmuls = [s for (name, _), s in stats.items() if name == "MatMul"]
    assert sum(s.forward_calls for s in matmuls) == 2
    assert sum(s.backward_calls for s in matmuls) == 2
    assert all(s.output_bytes > 0 for s in matmuls)
    assert "passo" in prof.user_ranges()
    table = prof.table(row_limit=3)
    assert "operação" in table and "tempo total" in table
    trace = json.loads(prof.export_chrome_trace(tmp_path / "t.json").read_text(encoding="utf-8"))
    assert {e["cat"] for e in trace["traceEvents"]} >= {"forward", "backward", "user"}
    for key in ("forward", "backward", "calls", "memory"):
        prof.table(sort_by=key)
    with pytest.raises(ValueError):
        prof.table(sort_by="xyz")


def test_profiler_restores_methods_and_rejects_nesting():
    from minitorch.tensor import MatMul

    original = MatMul.__dict__["apply"]
    with profiler.profile():
        assert MatMul.__dict__["apply"] is not original
        with pytest.raises(RuntimeError, match="aninhados"):
            profiler.profile().__enter__()
    assert MatMul.__dict__["apply"] is original
    with profiler.profile(enabled=False) as prof:
        Tensor(np.ones(2), requires_grad=True).sum().backward()
    assert prof.events == []


def test_profiler_self_time_excludes_children_and_sees_user_functions():
    class Inner(Function):
        @classmethod
        def apply(cls, a):
            return _wrap(a.data * 2, cls(a), (a,))

        def backward(self, grad):
            return (grad * 2,)

    class Outer(Function):
        @classmethod
        def apply(cls, a):
            inner = Inner.apply(a)
            return _wrap(inner.data + 1, cls(a), (a,))

        def backward(self, grad):
            return (grad * 2,)

    with profiler.profile() as prof:
        Outer.apply(Tensor(np.ones(1000), requires_grad=True)).sum().backward()
    names = {s.name: s for s in prof.key_averages()}
    assert names["Outer"].forward_calls == 1 and names["Inner"].forward_calls == 1
    assert names["Outer"].forward_self_ms <= names["Outer"].forward_ms
    assert prof.wall_time_ms > 0
    with profiler.record_function("fora"):  # sem profiler ativo: no-op
        pass


# ------------------------------------------------------------------------ hvp
def test_hvp_matches_full_hessian():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 2))
    v = rng.normal(size=(3, 2))

    def f(t):
        return (t.tanh() ** 3).sum() + (t * t).sum() ** 2

    H = hessian(f, x).reshape(6, 6)
    np.testing.assert_allclose(hvp(f, x, v).reshape(-1), H @ v.reshape(-1), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(hvp(f, x, np.zeros_like(v)), np.zeros_like(x))
    with pytest.raises(ValueError):
        hvp(f, x, np.ones(3))
