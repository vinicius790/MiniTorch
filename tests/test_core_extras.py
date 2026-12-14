"""Operações novas do núcleo, derivadas de funções (Jacobiano/Hessiana) e visualização."""

from __future__ import annotations

import numpy as np
import pytest

import minitorch as mt
from minitorch.autograd import gradcheck, hessian, jacobian, vjp
from minitorch.tensor import Tensor


def T(*shape, seed=0, low=None, high=None):
    g = np.random.default_rng(seed)
    x = g.standard_normal(shape) if low is None else g.uniform(low, high, shape)
    return Tensor(x, requires_grad=True)


# ------------------------------------------------------------- elementares
@pytest.mark.parametrize(
    "name,fn,kw",
    [
        ("sin", lambda t: t.sin(), {}),
        ("cos", lambda t: t.cos(), {}),
        ("tan", lambda t: t.tan(), {"low": -1.0, "high": 1.0}),
        ("log1p", lambda t: t.log1p(), {"low": -0.5, "high": 2.0}),
        ("expm1", lambda t: t.expm1(), {}),
    ],
)
def test_elementwise_gradients_and_values(name, fn, kw):
    x = T(3, 4, seed=1, **kw)
    ref = getattr(np, name)(x.data)
    assert np.allclose(fn(x).data, ref)
    assert gradcheck(fn, [x])


def test_rounding_ops_have_no_gradient():
    x = Tensor([-1.6, -0.2, 0.0, 0.5, 2.5], requires_grad=True)
    assert x.sign().tolist() == [-1.0, -1.0, 0.0, 1.0, 1.0]
    assert x.floor().tolist() == [-2.0, -1.0, 0.0, 0.0, 2.0]
    assert x.ceil().tolist() == [-1.0, -0.0, 0.0, 1.0, 3.0]
    assert x.round().tolist() == [-2.0, -0.0, 0.0, 0.0, 2.0]  # arredonda para par
    assert not x.floor().requires_grad


# ---------------------------------------------------------- reordenação
def test_flip_roll_repeat():
    x = T(2, 3, seed=2)
    assert np.allclose(x.flip(1).data, x.data[:, ::-1])
    assert np.allclose(x.flip().data, x.data[::-1, ::-1])
    assert np.allclose(x.roll(1, axis=1).data, np.roll(x.data, 1, axis=1))
    assert np.allclose(x.roll((1, 2), axis=(0, 1)).data, np.roll(x.data, (1, 2), axis=(0, 1)))
    assert np.allclose(x.repeat(2, 3).data, np.tile(x.data, (2, 3)))
    assert x.repeat(2, 1, 1).shape == (2, 2, 3)
    for fn in (
        lambda t: t.flip(0),
        lambda t: t.roll(-1),
        lambda t: t.roll((1, 1), axis=(0, 1)),
        lambda t: t.repeat(2, 3),
        lambda t: t.repeat(3, 1, 2),
    ):
        assert gradcheck(fn, [x])


def test_gather_and_index_select():
    x = T(3, 4, seed=3)
    idx = np.array([[0, 0, 3], [1, 2, 2], [3, 0, 1]])
    out = x.gather(1, idx)
    assert np.allclose(out.data, np.take_along_axis(x.data, idx, axis=1))
    assert gradcheck(lambda t: t.gather(1, idx), [x])
    # índice menor que a entrada nos outros eixos (como no torch.gather)
    assert x.gather(0, np.array([[2, 1]])).shape == (1, 2)
    out.sum().backward()
    assert x.grad[0, 0] == 2.0  # coluna 0 da linha 0 foi coletada duas vezes
    sel = x.index_select(0, [2, 0, 2])
    assert np.allclose(sel.data, x.data[[2, 0, 2]])
    assert gradcheck(lambda t: t.index_select(1, Tensor([3, 3, 1], dtype=np.int64)), [x])
    with pytest.raises(IndexError):
        x.gather(1, np.array([[4], [0], [0]]))
    with pytest.raises(ValueError):
        x.gather(1, np.array([0, 1]))
    with pytest.raises(TypeError):
        x.gather(1, np.array([["a"]]))


def test_topk_and_sort():
    x = Tensor(np.array([[3.0, 1.0, 4.0, 1.5], [9.0, 2.0, 6.0, 5.0]]), requires_grad=True)
    vals, idx = x.topk(2)
    assert vals.tolist() == [[4.0, 3.0], [9.0, 6.0]] and idx.tolist() == [[2, 0], [0, 2]]
    low, _ = x.topk(1, largest=False)
    assert low.tolist() == [[1.0], [2.0]]
    s, order = x.sort(axis=1, descending=True)
    assert s.tolist() == [[4.0, 3.0, 1.5, 1.0], [9.0, 6.0, 5.0, 2.0]]
    assert order.dtype == np.int64
    vals.sum().backward()
    assert x.grad.tolist() == [[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]]
    assert gradcheck(lambda t: t.sort(axis=0)[0] * Tensor(np.arange(8.0).reshape(2, 4)), [x])
    with pytest.raises(ValueError):
        x.topk(5)


def test_diagonal_trace_outer():
    m = T(3, 3, seed=4)
    assert np.allclose(m.diagonal().data, np.diag(m.data))
    assert np.isclose(m.trace().item(), np.trace(m.data))
    assert gradcheck(lambda t: t.trace(), [m])
    a, b = T(3, seed=5), T(4, seed=6)
    assert np.allclose(mt.outer(a, b).data, np.outer(a.data, b.data))
    assert gradcheck(lambda a, b: mt.outer(a, b), [a, b])
    with pytest.raises(ValueError):
        a.diagonal()


# ------------------------------------------------------------------ einsum
@pytest.mark.parametrize(
    "spec,shapes",
    [
        ("ij,jk->ik", [(2, 3), (3, 4)]),
        ("bij,bjk->bik", [(2, 2, 3), (2, 3, 2)]),
        ("ij->ji", [(2, 3)]),
        ("ij->", [(2, 3)]),
        ("ij->i", [(2, 3)]),  # j somado só neste operando
        ("i,i->", [(4,), (4,)]),
        ("i,j->ij", [(3,), (2,)]),
        ("ij,jk,kl->il", [(2, 3), (3, 2), (2, 2)]),
        ("ij,jk", [(2, 3), (3, 2)]),  # saída implícita → "ik"
        ("bhld,bhsd->bhls", [(1, 2, 3, 4), (1, 2, 5, 4)]),  # scores de atenção
    ],
)
def test_einsum(spec, shapes):
    ops = [T(*s, seed=i + 10) for i, s in enumerate(shapes)]
    out = mt.einsum(spec, *ops)
    assert np.allclose(out.data, np.einsum(spec, *[o.data for o in ops]))
    assert gradcheck(lambda *ts: mt.einsum(spec, *ts), ops)


def test_einsum_validation_and_constants():
    a = T(2, 2)
    # índices repetidos e reticências agora são suportados (ver test_correcoes_1_1_0.py)
    with pytest.raises(ValueError):
        mt.einsum("ii->ii", a)  # índice repetido na saída
    with pytest.raises(ValueError):
        mt.einsum("ij,jk->ik", a)
    with pytest.raises(ValueError):
        mt.einsum("ijk->i", a)
    with pytest.raises(ValueError):
        mt.einsum("i->i")
    const = np.ones((2, 3))  # operando sem gradiente (array NumPy)
    assert gradcheck(lambda t: mt.einsum("ij,jk->ik", t, const), [a])


# -------------------------------------------------- derivadas de funções
def test_jacobian_matches_analytic():
    x = Tensor([0.5, -1.0, 2.0])
    J = jacobian(lambda t: t * t + t.sin(), x)
    assert np.allclose(J, np.diag(2 * x.data + np.cos(x.data)))
    W = np.arange(6.0).reshape(2, 3)
    assert np.allclose(jacobian(lambda t: Tensor(W) @ t, x), W)
    assert x.grad is None  # x não é tocado
    assert np.allclose(jacobian(lambda t: Tensor(np.ones(2)), x), 0.0)


def test_hessian_and_vjp():
    x = Tensor([1.0, 2.0])
    # f = x0² x1 + sin(x1) → H = [[2 x1, 2 x0], [2 x0, -sin x1]]
    H = hessian(lambda t: t[0] ** 2 * t[1] + t[1].sin(), x)
    ref = np.array([[4.0, 2.0], [2.0, -np.sin(2.0)]])
    assert np.allclose(H, ref, atol=1e-6) and np.allclose(H, H.T)
    with pytest.raises(ValueError):
        hessian(lambda t: t * 2, x)
    out, g = vjp(lambda t: t**2, np.array([1.0, 3.0]), np.array([1.0, 0.5]))
    assert np.allclose(out, [1.0, 9.0]) and np.allclose(g, [2.0, 3.0])


# ------------------------------------------------------------ visualização
def test_dot_export_and_stats(tmp_path):
    x = Tensor([[1.0, 2.0]], requires_grad=True, name="x")
    w = mt.nn.Parameter(np.ones((2, 3)), name="w")
    y = ((x @ w).relu() * 2.0).sum()
    dot = mt.viz.to_dot(y)
    assert dot.startswith("digraph") and dot.rstrip().endswith("}")
    for label in ("MatMul", "ReLU", "Mul", "Sum", "x\\n(1, 2)", "w\\n(2, 3)", "const"):
        assert label in dot, label
    stats = mt.viz.graph_stats(y)
    assert stats["ops"] == {"MatMul": 1, "ReLU": 1, "Mul": 1, "Sum": 1}
    # arestas: MatMul←(x, w), ReLU←MatMul, Mul←(ReLU, 2.0), Sum←Mul = 6
    assert stats["leaves"] == 2 and stats["constants"] == 1 and stats["edges"] == 6
    path = mt.viz.save_dot(y, tmp_path / "g.dot", show_shapes=False)
    assert "MatMul" in path.read_text(encoding="utf-8")
    deep = x
    for _ in range(50):
        deep = deep + 1.0
    with pytest.raises(ValueError):
        mt.viz.to_dot(deep, max_nodes=10)
