"""Operações de grafo (scatter, softmax por segmento) e camadas GNN."""

from __future__ import annotations

import numpy as np
import pytest

from minitorch import cat, datasets, nn, optim
from minitorch import functional as F
from minitorch.autograd import gradcheck
from minitorch.functional import graph as G
from minitorch.nn.graph import batch_graphs, global_add_pool, global_max_pool, global_mean_pool
from minitorch.tensor import Tensor

EDGES = np.array([[0, 1, 1, 2, 3, 0], [1, 0, 2, 1, 0, 3]])  # 4 nós, não direcionado


def _leaf(shape, seed=0):
    return Tensor(np.random.default_rng(seed).normal(size=shape), requires_grad=True)


def test_scatter_ops_values_and_gradients():
    src = _leaf((5, 2))
    idx = np.array([0, 2, 0, 2, 3])
    out = F.scatter_add(src, idx, 4).data
    np.testing.assert_allclose(out[0], src.data[0] + src.data[2])
    np.testing.assert_allclose(out[1], 0.0)
    mean = F.scatter_mean(src, idx, 4).data
    np.testing.assert_allclose(mean[2], (src.data[1] + src.data[3]) / 2)
    mx = F.scatter_max(src, idx, 4).data
    np.testing.assert_allclose(mx[0], np.maximum(src.data[0], src.data[2]))
    assert np.all(mx[1] == 0)  # grupo vazio
    for fn in (F.scatter_add, F.scatter_mean, F.scatter_max):
        assert gradcheck(lambda t, fn=fn: fn(t, idx, 4), [src])
    assert F.scatter_add(src, idx).shape == (4, 2)


def test_scatter_max_splits_gradient_between_ties():
    src = Tensor(np.array([[1.0], [1.0], [0.0]]), requires_grad=True)
    F.scatter_max(src, np.array([0, 0, 0]), 1).sum().backward()
    np.testing.assert_allclose(src.grad, [[0.5], [0.5], [0.0]])


def test_scatter_validation():
    src = Tensor(np.ones((3, 1)))
    with pytest.raises(ValueError):
        F.scatter_add(src, np.array([0, 1]))
    with pytest.raises(IndexError):
        F.scatter_add(src, np.array([0, 1, 5]), dim_size=3)
    with pytest.raises(IndexError):
        F.scatter_add(src, np.array([0, -1, 1]))


def test_segment_softmax():
    s = _leaf((5, 2))
    idx = np.array([0, 0, 1, 1, 1])
    out = F.segment_softmax(s, idx).data
    np.testing.assert_allclose(out[:2].sum(0), 1.0)
    np.testing.assert_allclose(out[2:].sum(0), 1.0)
    e = np.exp(s.data[2:, 0])
    np.testing.assert_allclose(out[2:, 0], e / e.sum())
    assert gradcheck(
        lambda t: F.segment_softmax(t, idx) * Tensor(np.arange(10.0).reshape(5, 2)), [s]
    )
    big = F.segment_softmax(Tensor(np.array([1000.0, 1001.0])), np.array([0, 0])).data
    assert np.isfinite(big).all()


def test_graph_utilities():
    np.testing.assert_array_equal(G.degree(EDGES[1], 4), [2, 2, 1, 1])
    loops = G.add_self_loops(np.array([[0, 1, 1], [1, 1, 0]]), 3)
    assert loops.shape == (2, 5)  # remove o laço 1→1 e adiciona 3 laços
    ei, w = G.gcn_norm(EDGES, 4)
    adj = G.to_dense_adj(ei, 4, w)
    A = G.to_dense_adj(EDGES, 4) + np.eye(4)
    d = A.sum(1)
    np.testing.assert_allclose(adj, A / np.sqrt(np.outer(d, d)))
    with pytest.raises(ValueError):
        G.to_dense_adj(np.zeros(3), 3)


LAYERS = [
    lambda: nn.GCNConv(3, 4, rng=np.random.default_rng(0)),
    lambda: nn.SAGEConv(3, 4, rng=np.random.default_rng(0)),
    lambda: nn.SAGEConv(3, 4, aggr="max", normalize=True, rng=np.random.default_rng(0)),
    lambda: nn.GATConv(3, 4, heads=2, rng=np.random.default_rng(0)),
    lambda: nn.GATConv(3, 4, heads=2, concat=False, rng=np.random.default_rng(0)),
    lambda: nn.GINConv(
        nn.Sequential(nn.Linear(3, 4, rng=np.random.default_rng(0)), nn.ReLU()), train_eps=True
    ),
]


@pytest.mark.parametrize("make", LAYERS, ids=lambda f: repr(f()).split("(")[0])
def test_layers_are_permutation_equivariant_and_differentiable(make):
    layer = make()
    x = np.random.default_rng(1).normal(size=(4, 3))
    out = layer(Tensor(x), EDGES).data
    perm = np.array([2, 0, 3, 1])
    inv = np.argsort(perm)
    out_p = layer(Tensor(x[perm]), inv[EDGES]).data
    np.testing.assert_allclose(out_p, out[perm], rtol=1e-10, atol=1e-12)
    xt = Tensor(x, requires_grad=True)
    assert gradcheck(lambda t: layer(t, EDGES), [xt])


def test_gcn_matches_dense_formula():
    layer = nn.GCNConv(3, 2, rng=np.random.default_rng(0))
    x = np.random.default_rng(1).normal(size=(4, 3))
    A = G.to_dense_adj(EDGES, 4) + np.eye(4)
    d = A.sum(1)
    ref = (A / np.sqrt(np.outer(d, d))) @ x @ layer.lin.weight.data.T
    np.testing.assert_allclose(layer(Tensor(x), EDGES).data, ref, rtol=1e-12)
    w = np.ones(EDGES.shape[1])
    np.testing.assert_allclose(
        layer(Tensor(x), EDGES, edge_weight=w).data,
        G.to_dense_adj(EDGES, 4) @ x @ layer.lin.weight.data.T,
    )
    with pytest.raises(ValueError):
        layer(Tensor(x), EDGES, edge_weight=np.ones(2))
    with pytest.raises(ValueError):
        layer(Tensor(np.ones((4, 2))), EDGES)
    with pytest.raises(IndexError):
        layer(Tensor(x), np.array([[0], [9]]))
    with pytest.raises(ValueError):
        layer(Tensor(x), np.zeros(3))


def test_gat_attention_sums_to_one_per_node():
    gat = nn.GATConv(3, 2, heads=3, rng=np.random.default_rng(0))
    gat(Tensor(np.random.default_rng(1).normal(size=(4, 3))), EDGES)
    att = gat.last_attention
    ei = G.add_self_loops(EDGES, 4)
    sums = np.zeros((4, 3))
    np.add.at(sums, ei[1], att)
    np.testing.assert_allclose(sums, 1.0)
    with pytest.raises(ValueError):
        nn.GATConv(3, 2, heads=0)
    with pytest.raises(ValueError):
        nn.SAGEConv(3, 2, aggr="median")


def test_gcn_classifies_stochastic_block_model():
    X, ei, y = datasets.make_sbm((40, 40, 40), p_in=0.2, p_out=0.01, feature_noise=2.0, seed=0)
    rng = np.random.default_rng(0)
    train = rng.random(len(y)) < 0.3

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.GCNConv(8, 16, rng=rng)
            self.c2 = nn.GCNConv(16, 3, rng=rng)

        def forward(self, x):
            return self.c2(F.relu(self.c1(x, ei)), ei)

    net = Net()
    opt = optim.Adam(net.parameters(), lr=0.02)
    for _ in range(100):
        opt.zero_grad()
        F.cross_entropy(net(Tensor(X))[np.nonzero(train)[0]], y[train]).backward()
        opt.step()
    pred = net(Tensor(X)).data.argmax(1)
    assert (pred[~train] == y[~train]).mean() >= 0.9


def test_global_pooling_and_graph_classification_with_gin():
    graphs, y = datasets.make_graph_classification(90, seed=0)
    x, ei, batch = batch_graphs(graphs)
    assert x.shape[0] == batch.size and batch.max() == 89
    rng = np.random.default_rng(0)
    gin1 = nn.GINConv(
        nn.Sequential(nn.Linear(1, 16, rng=rng), nn.ReLU(), nn.Linear(16, 16, rng=rng))
    )
    gin2 = nn.GINConv(nn.Sequential(nn.Linear(16, 16, rng=rng), nn.ReLU()))
    head = nn.Linear(32, 3, rng=rng)
    params = list(gin1.parameters()) + list(gin2.parameters()) + list(head.parameters())
    opt = optim.Adam(params, lr=0.01)

    def logits():
        h1 = F.relu(gin1(Tensor(x), ei))
        h2 = gin2(h1, ei)
        # média + máximo: invariantes ao tamanho do grafo (a soma cresce com n e atrapalha)
        return head(cat([global_mean_pool(h2, batch, 90), global_max_pool(h2, batch)], axis=1))

    for _ in range(100):
        opt.zero_grad()
        F.cross_entropy(logits(), y).backward()
        opt.step()
    assert (logits().data.argmax(1) == y).mean() >= 0.95
    feats = Tensor(np.arange(x.shape[0], dtype=float)[:, None])
    means = global_mean_pool(feats, batch).data[:, 0]
    np.testing.assert_allclose(means, [feats.data[batch == g, 0].mean() for g in range(90)])
    sums = global_add_pool(feats, batch).data[:, 0]
    np.testing.assert_allclose(sums, [feats.data[batch == g, 0].sum() for g in range(90)])
    with pytest.raises(ValueError):
        batch_graphs([])
    with pytest.raises(ValueError):
        datasets.make_graph_classification(min_nodes=2)
    with pytest.raises(ValueError):
        datasets.make_sbm(p_in=2.0)
