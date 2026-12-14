"""API do Tensor: criação, dtype, RNG global, engine, hooks e interoperabilidade NumPy."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest

import minitorch as mt
from minitorch.tensor import Tensor


@pytest.fixture(autouse=True)
def _restore_globals():
    yield
    mt.set_default_dtype(np.float64)


# ------------------------------------------------------------------ criação
def test_factories_shapes_and_dtypes():
    assert mt.zeros(2, 3).shape == (2, 3)
    assert mt.zeros((2, 3)).shape == (2, 3)
    assert mt.ones(4).data.sum() == 4
    assert mt.full((2, 2), 7.0).data.tolist() == [[7.0, 7.0], [7.0, 7.0]]
    assert mt.full(3, 1.5).shape == (3,)
    assert mt.arange(5).tolist() == [0, 1, 2, 3, 4]
    assert mt.arange(2, 8, 3).tolist() == [2, 5]
    assert mt.linspace(0, 1, 5).shape == (5,)
    assert np.array_equal(mt.eye(3).data, np.eye(3))
    assert mt.randn(2, 3).shape == (2, 3) and mt.rand(4).data.max() < 1
    r = mt.randint(0, 5, (10,))
    assert r.dtype == np.int64 and r.data.min() >= 0 and r.data.max() < 5
    z = mt.zeros_like(mt.ones(2, dtype=np.float32))
    assert z.dtype == np.float32
    assert mt.ones_like(Tensor([1.0, 2.0])).tolist() == [1.0, 1.0]
    assert Tensor.zeros(2, 2).shape == (2, 2) and Tensor.randn(3).shape == (3,)


def test_tensor_copies_but_Tensor_shares():
    a = np.array([1.0, 2.0])
    shared = Tensor(a)
    copied = mt.tensor(a)
    a[0] = 99.0
    assert shared.data[0] == 99.0 and copied.data[0] == 1.0
    assert mt.tensor([1, 2], dtype=np.int64).dtype == np.int64


def test_default_dtype_float32_end_to_end():
    mt.set_default_dtype(np.float32)
    x = Tensor([[1.0, 2.0]], requires_grad=True)
    lin = mt.nn.Linear(2, 3, rng=np.random.default_rng(0))
    y = (lin(x) * 2.0 + 1).relu().sum()  # escalares python não promovem para float64
    y.backward()
    assert x.dtype == np.float32 and y.dtype == np.float32
    assert lin.weight.grad.dtype == np.float32 and x.grad.dtype == np.float32
    with pytest.raises(TypeError):
        mt.set_default_dtype(np.int32)


def test_astype_casts_gradient_back():
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = x.astype(np.float32) * 3
    assert y.dtype == np.float32
    y.sum().backward()
    assert x.grad.dtype == np.float64 and np.allclose(x.grad, 3.0)
    assert x.float().dtype == np.float32 and x.double() is x


def test_manual_seed_reproducible():
    mt.manual_seed(123)
    a = mt.randn(5).data.copy()
    l1 = mt.nn.Linear(3, 3).weight.data.copy()
    mt.manual_seed(123)
    b = mt.randn(5).data
    l2 = mt.nn.Linear(3, 3).weight.data
    assert np.array_equal(a, b) and np.array_equal(l1, l2)


def test_requires_grad_only_for_floats():
    with pytest.raises(TypeError):
        Tensor([1, 2], dtype=np.int64, requires_grad=True)


# ------------------------------------------------------------------- engine
def test_deep_graph_has_no_recursion_limit():
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(5000):  # muito além do limite de recursão padrão (1000)
        y = y + 1.0
    y.backward()
    assert x.grad == 1.0


def test_diamond_graph_accumulates():
    x = Tensor(2.0, requires_grad=True)
    a = x * 3
    b = x * x
    (a + b + a).backward()  # d/dx (6x + x²) = 6 + 2x
    assert np.isclose(x.grad, 10.0)


def test_only_leaves_keep_grad_unless_retained():
    x = Tensor([1.0, 2.0], requires_grad=True)
    h = x * 2
    h2 = (x * 3).retain_grad()
    (h + h2).sum().backward()
    assert h.grad is None and np.allclose(h2.grad, 1.0) and np.allclose(x.grad, 5.0)
    assert x.is_leaf and not h.is_leaf and h.grad_fn is not None


def test_backward_with_external_grad_and_errors():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    (x * 2).backward(np.array([1.0, 0.0, 2.0]))
    assert np.allclose(x.grad, [2.0, 0.0, 4.0])
    with pytest.raises(RuntimeError):
        (x * 2).backward()  # não escalar sem grad


def test_hooks_can_inspect_and_modify():
    x = Tensor([1.0, 2.0], requires_grad=True)
    seen = []
    h = x * 3
    h.register_hook(lambda g: seen.append(g.copy()))
    handle = x.register_hook(lambda g: g * 10)
    h.sum().backward()
    assert np.allclose(seen[0], 1.0) and np.allclose(x.grad, 30.0)
    handle.remove()
    x.zero_grad()
    (x * 3).sum().backward()
    assert np.allclose(x.grad, 3.0)


def test_custom_function_extension_api():
    class Cube(mt.autograd.Function):
        @classmethod
        def apply(cls, a):
            ctx = cls(a)
            ctx.save_for_backward(a.data)
            from minitorch.tensor import _wrap

            return _wrap(a.data**3, ctx, (a,))

        def backward(self, grad):
            (x,) = self.saved
            return (grad * 3 * x**2,)

    x = Tensor(np.array([1.0, -2.0, 0.5]), requires_grad=True)
    assert mt.autograd.gradcheck(lambda t: Cube.apply(t), [x])


def test_bad_function_backward_arity_is_reported():
    class Broken(mt.autograd.Function):
        @classmethod
        def apply(cls, a, b):
            from minitorch.tensor import _wrap

            return _wrap(a.data + b.data, cls(a, b), (a, b))

        def backward(self, grad):
            return (grad,)  # deveria devolver 2 gradientes

    a, b = Tensor(1.0, requires_grad=True), Tensor(2.0, requires_grad=True)
    with pytest.raises(RuntimeError, match="2 entrada"):
        Broken.apply(a, b).backward()


# --------------------------------------------------------------- grad modes
def test_grad_modes():
    x = Tensor(1.0, requires_grad=True)
    with mt.no_grad():
        assert not (x * 2).requires_grad
        with mt.enable_grad():
            assert (x * 2).requires_grad
    with mt.set_grad_enabled(False):
        assert not (x * 2).requires_grad
    assert mt.is_grad_enabled()

    @mt.no_grad()
    def infer(t):
        return t * 2

    assert not infer(x).requires_grad and mt.is_grad_enabled()

    @mt.set_grad_enabled(False)
    def infer2(t):
        return t * 2

    assert mt.is_grad_enabled()  # o decorator não altera o estado na definição
    assert not infer2(x).requires_grad and mt.is_grad_enabled()

    mt.set_grad_enabled(False)  # chamada direta vale até ser revertida
    assert not mt.is_grad_enabled()
    mt.set_grad_enabled(True)


def test_same_no_grad_instance_reentrant():
    ng = mt.no_grad()
    with ng:
        with ng:
            pass
        assert not mt.is_grad_enabled()
    assert mt.is_grad_enabled()


# ------------------------------------------------------------- interop/API
def test_numpy_interop():
    t = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    out = np.ones(3) * t  # ndarray (op) Tensor → Tensor
    assert isinstance(out, Tensor) and out.requires_grad
    assert isinstance(np.float64(2.0) * t, Tensor)
    assert np.allclose(np.asarray(t), [1, 2, 3])
    assert np.allclose(t, [1, 2, 3])


def test_python_protocols():
    t = Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert len(t) == 2 and [row.tolist() for row in t] == [[1.0, 2.0], [3.0, 4.0]]
    s = Tensor(3.5)
    assert float(s) == 3.5 and int(s) == 3 and bool(Tensor(1.0)) and f"{s:.2f}" == "3.50"
    with pytest.raises(ValueError):
        bool(t)
    with pytest.raises(TypeError):
        len(s)
    assert t.size() == (2, 2) and t.size(1) == 2 and t.numel() == 4


def test_comparisons_and_masks():
    t = Tensor([-1.0, 0.0, 2.0])
    assert (t > 0).tolist() == [False, False, True]
    assert (t <= 0).dtype == bool and t.eq(0.0).tolist() == [False, True, False]
    assert t.ne(0.0).tolist() == [True, False, True] and (t >= 2).tolist() == [False, False, True]
    assert t[t > -0.5].tolist() == [0.0, 2.0]
    assert t[Tensor([0, 2], dtype=np.int64)].tolist() == [-1.0, 2.0]
    assert len({t, Tensor(1.0)}) == 2  # hasháveis (== é identidade)


def test_shape_helpers():
    x = Tensor(np.arange(24.0).reshape(2, 3, 4))
    assert x.flatten().shape == (24,) and x.flatten(1).shape == (2, 12)
    assert x.unsqueeze(0).shape == (1, 2, 3, 4) and x.unsqueeze(-1).shape == (2, 3, 4, 1)
    assert Tensor(np.zeros((1, 3, 1))).squeeze().shape == (3,)
    assert Tensor(np.zeros((1, 3, 1))).squeeze(0).shape == (3, 1)
    assert x.permute(2, 0, 1).shape == (4, 2, 3) and x.swapaxes(0, 2).shape == (4, 3, 2)
    assert x.transpose().shape == (4, 3, 2) and x.view(6, 4).shape == (6, 4)
    assert Tensor([[1.0], [2.0]]).expand(2, 3).shape == (2, 3)
    assert x.argmax(axis=1).shape == (2, 4) and x.argmin().item() == 0
    with pytest.raises(ValueError):
        x.permute(0, 0, 1)
    with pytest.raises(ValueError):
        x.var(axis=0, ddof=2)


def test_repr_and_pickle_roundtrip():
    x = Tensor([1.0, 2.0], requires_grad=True, name="x")
    y = x * 2
    assert "requires_grad=True" in repr(x) and "name='x'" in repr(x)
    assert "grad_fn=<Mul>" in repr(y)
    z = pickle.loads(pickle.dumps(x))
    assert z.tolist() == [1.0, 2.0] and z.requires_grad
    w = copy.deepcopy(x)
    assert w.data is not x.data and w.tolist() == x.tolist()


def test_requires_grad_toggle_rules():
    x = Tensor([1.0])
    x.requires_grad_()
    assert x.requires_grad
    with pytest.raises(RuntimeError):
        (x * 2).requires_grad_(False)
    with pytest.raises(RuntimeError):
        Tensor([1.0]).retain_grad()
    with pytest.raises(RuntimeError):
        Tensor([1.0]).register_hook(lambda g: g)
    with pytest.raises(ValueError):
        x.clamp()
    with pytest.raises(ValueError):
        Tensor(2.0) @ Tensor(3.0)
