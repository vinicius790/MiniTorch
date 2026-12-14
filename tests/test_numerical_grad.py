"""Checagem de gradientes analíticos vs numéricos (diferença central)."""

from __future__ import annotations

import numpy as np

from minitorch import functional as F
from minitorch import nn
from minitorch.tensor import Tensor


def numerical_grad(f, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Gradiente numérico por diferenças centrais."""
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        old = x[idx]
        x[idx] = old + eps
        fp = f(x)
        x[idx] = old - eps
        fm = f(x)
        x[idx] = old
        grad[idx] = (fp - fm) / (2 * eps)
        it.iternext()
    return grad


def assert_close(a, b, rtol=1e-3, atol=1e-5, msg=""):
    assert np.allclose(a, b, rtol=rtol, atol=atol), (
        f"{msg}\nmax|diff|={np.max(np.abs(a - b))}\nanalítico={a}\nnumérico={b}"
    )


class TestBasicOps:
    def test_add(self):
        rng = np.random.default_rng(0)
        a0 = rng.standard_normal((3, 4))
        b0 = rng.standard_normal((3, 4))

        def f(a_flat):
            a = a_flat.reshape(3, 4)
            return float((a + b0).sum())

        a = Tensor(a0.copy(), requires_grad=True)
        b = Tensor(b0, requires_grad=True)
        (a + b).sum().backward()
        ng = numerical_grad(f, a0.copy())
        assert_close(a.grad, ng, msg="add ∂/∂a")

    def test_mul(self):
        rng = np.random.default_rng(1)
        a0 = rng.standard_normal((2, 3))
        b0 = rng.standard_normal((2, 3))

        def f(a_flat):
            a = a_flat.reshape(2, 3)
            return float((a * b0).sum())

        a = Tensor(a0.copy(), requires_grad=True)
        b = Tensor(b0)
        (a * b).sum().backward()
        ng = numerical_grad(f, a0.copy())
        assert_close(a.grad, ng, msg="mul")

    def test_matmul(self):
        rng = np.random.default_rng(2)
        a0 = rng.standard_normal((3, 5))
        b0 = rng.standard_normal((5, 4))

        def f_a(a_flat):
            a = a_flat.reshape(3, 5)
            return float((a @ b0).sum())

        def f_b(b_flat):
            b = b_flat.reshape(5, 4)
            return float((a0 @ b).sum())

        a = Tensor(a0.copy(), requires_grad=True)
        b = Tensor(b0.copy(), requires_grad=True)
        (a @ b).sum().backward()
        assert_close(a.grad, numerical_grad(f_a, a0.copy()), msg="matmul ∂a")
        assert_close(b.grad, numerical_grad(f_b, b0.copy()), msg="matmul ∂b")

    def test_relu(self):
        rng = np.random.default_rng(3)
        # Evitar pontos exatamente em 0 (não diferenciável)
        x0 = rng.standard_normal((4, 4))
        x0[np.abs(x0) < 0.05] = 0.2

        def f(x_flat):
            x = x_flat.reshape(4, 4)
            return float(np.maximum(x, 0).sum())

        x = Tensor(x0.copy(), requires_grad=True)
        x.relu().sum().backward()
        assert_close(x.grad, numerical_grad(f, x0.copy()), msg="relu")

    def test_softmax(self):
        rng = np.random.default_rng(4)
        x0 = rng.standard_normal((2, 5))

        # loss = sum(softmax * pesos): a soma pura teria gradiente trivial
        w = rng.standard_normal((2, 5))

        def f2(x_flat):
            x = x_flat.reshape(2, 5)
            e = np.exp(x - x.max(axis=1, keepdims=True))
            s = e / e.sum(axis=1, keepdims=True)
            return float((s * w).sum())

        x = Tensor(x0.copy(), requires_grad=True)
        s = x.softmax(axis=-1)
        (s * Tensor(w)).sum().backward()
        assert_close(x.grad, numerical_grad(f2, x0.copy()), rtol=2e-3, msg="softmax")

    def test_cross_entropy(self):
        rng = np.random.default_rng(5)
        logits0 = rng.standard_normal((4, 3))
        targets = np.array([0, 2, 1, 0])

        def f(l_flat):
            x = l_flat.reshape(4, 3)
            shift = x - x.max(axis=1, keepdims=True)
            log_probs = shift - np.log(np.exp(shift).sum(axis=1, keepdims=True))
            return float(-log_probs[np.arange(4), targets].mean())

        logits = Tensor(logits0.copy(), requires_grad=True)
        y = Tensor(targets)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        assert_close(
            logits.grad,
            numerical_grad(f, logits0.copy()),
            rtol=2e-3,
            atol=1e-5,
            msg="cross_entropy",
        )


class TestBroadcast:
    def test_add_broadcast(self):
        rng = np.random.default_rng(6)
        a0 = rng.standard_normal((3, 4))
        b0 = rng.standard_normal((4,))

        def f(b_flat):
            return float((a0 + b_flat).sum())

        a = Tensor(a0, requires_grad=True)
        b = Tensor(b0.copy(), requires_grad=True)
        (a + b).sum().backward()
        assert_close(b.grad, numerical_grad(f, b0.copy()), msg="broadcast add")


class TestLinearLayer:
    def test_linear_grad(self):
        rng = np.random.default_rng(7)
        layer = nn.Linear(5, 3)
        x0 = rng.standard_normal((2, 5))
        w0 = layer.weight.data.copy()
        b0 = layer.bias.data.copy()

        def f_w(w_flat):
            w = w_flat.reshape(3, 5)
            out = x0 @ w.T + b0
            return float(out.sum())

        x = Tensor(x0)
        out = layer(x)
        out.sum().backward()
        assert_close(
            layer.weight.grad,
            numerical_grad(f_w, w0.copy()),
            rtol=2e-3,
            msg="Linear.weight",
        )


class TestConv2d:
    def test_conv2d_grads_stride_padding(self):
        rng = np.random.default_rng(11)
        x0 = rng.standard_normal((2, 2, 5, 5))
        w0 = rng.standard_normal((3, 2, 3, 3))
        b0 = rng.standard_normal(3)
        # stride=2, padding=1, k=3 → saída (2, 3, 3, 3)
        gw = rng.standard_normal((2, 3, 3, 3))

        def loss(x, w, b):
            out = F.conv2d(Tensor(x), Tensor(w), Tensor(b), stride=2, padding=1)
            return float((out.data * gw).sum())

        x = Tensor(x0.copy(), requires_grad=True)
        w = Tensor(w0.copy(), requires_grad=True)
        b = Tensor(b0.copy(), requires_grad=True)
        out = F.conv2d(x, w, b, stride=2, padding=1)
        assert out.shape == (2, 3, 3, 3)
        (out * Tensor(gw)).sum().backward()

        assert_close(x.grad, numerical_grad(lambda a: loss(a, w0, b0), x0.copy()), msg="conv ∂x")
        assert_close(w.grad, numerical_grad(lambda a: loss(x0, a, b0), w0.copy()), msg="conv ∂w")
        assert_close(b.grad, numerical_grad(lambda a: loss(x0, w0, a), b0.copy()), msg="conv ∂b")


class TestCompositeGraph:
    def test_mlp_like_graph(self):
        """Grafo composto: (relu(x @ W1) @ W2).sum() — como um MLP raso."""
        rng = np.random.default_rng(9)
        x0 = rng.standard_normal((4, 6))
        w1_0 = rng.standard_normal((6, 5))
        w2_0 = rng.standard_normal((5, 3))
        # Evitar ReLU em 0
        x0 = np.where(np.abs(x0) < 0.02, 0.1, x0)

        def f_w1(w_flat):
            w1 = w_flat.reshape(6, 5)
            h = np.maximum(x0 @ w1, 0.0)
            return float((h @ w2_0).sum())

        x = Tensor(x0)
        w1 = Tensor(w1_0.copy(), requires_grad=True)
        w2 = Tensor(w2_0.copy(), requires_grad=True)
        loss = ((x @ w1).relu() @ w2).sum()
        loss.backward()
        assert_close(
            w1.grad,
            numerical_grad(f_w1, w1_0.copy()),
            rtol=2e-3,
            msg="composite ∂W1",
        )

    def test_mean_grad(self):
        rng = np.random.default_rng(10)
        x0 = rng.standard_normal((3, 4))

        def f(x_flat):
            return float(x_flat.reshape(3, 4).mean())

        x = Tensor(x0.copy(), requires_grad=True)
        x.mean().backward()
        assert_close(x.grad, numerical_grad(f, x0.copy()), msg="mean")
