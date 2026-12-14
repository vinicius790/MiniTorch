"""Testes de DeepSets, TNet, PointNetClassifier, EGNNLayer e Chamfer."""

from __future__ import annotations

import numpy as np
import pytest

from minitorch import Tensor
from minitorch.autograd import gradcheck
from minitorch.nn.geometric import (
    DeepSets,
    EGNNLayer,
    PointNetClassifier,
    TNet,
    chamfer_distance,
    orthogonality_loss,
)


def test_permutation_invariance_deepsets_and_pointnet():
    rng = np.random.default_rng(1)
    pts = rng.standard_normal((2, 6, 3))
    perm = rng.permutation(6)
    pts_perm = pts[:, perm, :]

    for pool in ("sum", "mean", "max"):
        ds = DeepSets(3, 8, 4, pool=pool, rng=np.random.default_rng(2))
        assert np.allclose(ds(Tensor(pts)).data, ds(Tensor(pts_perm)).data, atol=1e-10)

    pn = PointNetClassifier(in_dims=3, num_classes=4, hidden_dim=12, use_tnet=True, rng=np.random.default_rng(3))
    out1, mat1 = pn(Tensor(pts), return_transform=True)
    out2, mat2 = pn(Tensor(pts_perm), return_transform=True)
    assert np.allclose(out1.data, out2.data, atol=1e-10)
    assert mat1 is not None and np.allclose(mat1.data, mat2.data, atol=1e-10)


def test_egnn_exact_e3_equivariance():
    rng = np.random.default_rng(5)
    egnn = EGNNLayer(node_dim=4, hidden_dim=8, update_coords=True, rng=rng)
    h = rng.standard_normal((5, 4))
    x = rng.standard_normal((5, 3))
    edges = np.array([[0, 1, 2, 3, 4, 1, 2], [1, 2, 3, 4, 0, 0, 1]], dtype=np.int64)

    # Rotação/reflexão ortogonal aleatória R + translação t
    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    t_vec = rng.standard_normal((1, 3)) * 5.0
    x_trans = x @ q.T + t_vec

    h1, x1 = egnn(Tensor(h), Tensor(x), edges)
    h2, x2 = egnn(Tensor(h), Tensor(x_trans), edges)
    assert np.allclose(h1.data, h2.data, atol=1e-10)
    assert np.allclose(x2.data, x1.data @ q.T + t_vec, atol=1e-10)


def test_geometric_gradchecks_and_chamfer():
    rng = np.random.default_rng(8)
    ds = DeepSets(3, 6, 2, pool="mean", rng=rng)
    x = Tensor(rng.standard_normal((2, 4, 3)), requires_grad=True)
    assert gradcheck(lambda t: ds(t), [x])

    tnet = TNet(k=3, hidden_dim=6, rng=rng)
    assert gradcheck(lambda t: orthogonality_loss(tnet(t)), [x])

    pc1 = Tensor(rng.standard_normal((2, 4, 3)), requires_grad=True)
    pc2 = Tensor(rng.standard_normal((2, 5, 3)) + 1.5, requires_grad=True)
    assert gradcheck(chamfer_distance, [pc1, pc2])
    perm = np.array([2, 0, 3, 1])
    assert np.isclose(chamfer_distance(pc1, Tensor(pc1.data[:, perm, :])).item(), 0.0, atol=1e-12)

    egnn = EGNNLayer(node_dim=3, hidden_dim=6, rng=rng)
    h_t = Tensor(rng.standard_normal((4, 3)), requires_grad=True)
    x_t = Tensor(rng.standard_normal((4, 3)), requires_grad=True)
    edges = np.array([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=np.int64)
    assert gradcheck(lambda hh, xx: egnn(hh, xx, edges)[1], [h_t, x_t])

    with pytest.raises(ValueError):
        DeepSets(3, 6, 2, pool="invalido")
