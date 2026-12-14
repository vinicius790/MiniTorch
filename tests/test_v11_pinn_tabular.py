"""Testes de PINNs (SIREN/PINNNet com jato analítico) e blocos tabulares (FT-Transformer)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from minitorch import Tensor, optim
from minitorch.autograd import gradcheck
from minitorch.nn.tabular import (
    CategoricalFeatureTokenizer,
    FTTransformer,
    NumericalFeatureTokenizer,
    TabResNetBlock,
)
from minitorch.pinn import FourierFeatures, PINNNet, PINNSolver, SIREN, collocation_1d, collocation_2d


@pytest.mark.parametrize("activation", ["sine", "tanh"])
def test_forward_jet_matches_finite_differences(activation):
    rng = np.random.default_rng(4)
    net = SIREN(
        in_features=2, hidden_features=8, hidden_layers=2, out_features=2,
        first_omega_0=1.5, hidden_omega_0=1.5, activation=activation, rng=rng,
    )
    x_np = rng.uniform(-0.8, 0.8, size=(5, 2))
    u, du, d2u = net.forward_jet(Tensor(x_np))
    assert u.shape == (5, 2) and du.shape == (5, 2, 2) and d2u.shape == (5, 2, 2)

    eps = 1e-5
    for d in range(2):
        xp = x_np.copy()
        xm = x_np.copy()
        xp[:, d] += eps
        xm[:, d] -= eps
        up = net(Tensor(xp)).data
        um = net(Tensor(xm)).data
        num_d1 = (up - um) / (2.0 * eps)
        num_d2 = (up - 2.0 * u.data + um) / (eps * eps)
        assert np.allclose(du.data[:, d, :], num_d1, atol=1e-5, rtol=1e-4)
        assert np.allclose(d2u.data[:, d, :], num_d2, atol=1e-4, rtol=1e-3)


def test_pinn_gradcheck_and_poisson_1d():
    rng = np.random.default_rng(7)
    tiny = PINNNet(in_features=1, hidden_features=4, hidden_layers=1, out_features=1, rng=rng)
    x_c = Tensor(np.array([[0.2], [0.6]]))
    w0 = tiny.layers[0].weight

    def loss_fn(w: Tensor) -> Tensor:
        old = tiny.layers[0].weight
        tiny.layers[0]._parameters["weight"] = w
        object.__setattr__(tiny.layers[0], "weight", w)
        try:
            u, _, d2 = tiny.forward_jet(x_c)
            return ((d2[:, 0, :] + u) ** 2).mean()
        finally:
            tiny.layers[0]._parameters["weight"] = old
            object.__setattr__(tiny.layers[0], "weight", old)

    assert gradcheck(loss_fn, [w0])

    # Resolver Poisson 1D: u''(x) = -pi^2 sin(pi x), u(0)=0, u(1)=0
    model = PINNNet(in_features=1, hidden_features=16, hidden_layers=2, out_features=1, rng=np.random.default_rng(0))
    opt = optim.Adam(model.parameters(), lr=2e-2)
    solver = PINNSolver(model, opt, bc_weight=20.0)
    x_col = collocation_1d(25, 0.0, 1.0)
    rhs = Tensor(-(math.pi**2) * np.sin(math.pi * x_col.data))
    x_bc = Tensor(np.array([[0.0], [1.0]]))
    u_bc = Tensor(np.array([[0.0], [0.0]]))
    hist = solver.solve(lambda m, xc: m.laplacian(xc) - rhs, x_col, x_bc, u_bc, steps=180)
    assert hist[-1] < hist[0]
    err = float(np.sqrt(np.mean((model(x_col).data - np.sin(math.pi * x_col.data)) ** 2)))
    assert err < 5e-2

    interior, boundary = collocation_2d(4, 4)
    assert interior.shape == (4, 2) and boundary.shape == (12, 2)


def test_fourier_and_tabular_gradcheck():
    rng = np.random.default_rng(9)
    ff = FourierFeatures(2, num_frequencies=4, trainable=True, rng=rng)
    x = Tensor(rng.standard_normal((3, 2)), requires_grad=True)
    assert gradcheck(lambda t: ff(t), [x])

    num_tok = NumericalFeatureTokenizer(3, d_token=4, rng=rng)
    x_num = Tensor(rng.standard_normal((4, 3)), requires_grad=True)
    assert gradcheck(lambda t: num_tok(t), [x_num])

    cat_tok = CategoricalFeatureTokenizer([3, 4], d_token=4, rng=rng)
    x_cat = np.array([[0, 1], [2, 3], [1, 0], [0, 2]], dtype=np.int64)
    assert cat_tok(x_cat).shape == (4, 2, 4)

    res = TabResNetBlock(d_main=3, d_hidden=6, dropout=0.0, rng=rng)
    assert gradcheck(lambda t: res(t), [x_num])

    ft = FTTransformer(n_num_features=3, d_token=8, n_heads=2, n_layers=1, n_classes=2, cardinalities=[3, 4], rng=rng)
    assert gradcheck(lambda t: ft(t, x_cat), [x_num])

    with pytest.raises(ValueError):
        FTTransformer(n_num_features=0, cardinalities=())
