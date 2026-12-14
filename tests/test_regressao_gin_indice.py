"""GINConv valida edge_index como as outras camadas de grafo (mensagem clara, não erro do NumPy)."""

import numpy as np
import pytest

from minitorch import nn
from minitorch.nn.graph import GCNConv, GINConv
from minitorch.tensor import Tensor


def test_gin_rejects_out_of_range_node_with_clear_message():
    gin = GINConv(nn.Linear(2, 2, rng=np.random.default_rng(0)))
    with pytest.raises(IndexError, match="nós inexistentes"):
        gin(Tensor(np.ones((3, 2))), np.array([[0, 5], [1, 2]]))


def test_gin_rejects_bad_edge_shape():
    gin = GINConv(nn.Linear(2, 2, rng=np.random.default_rng(0)))
    with pytest.raises(ValueError, match="shape"):
        gin(Tensor(np.ones((3, 2))), np.array([0, 1, 2]))


def test_gin_still_works_on_valid_graph():
    gin = GINConv(nn.Linear(2, 2, rng=np.random.default_rng(0)))
    out = gin(Tensor(np.ones((3, 2))), np.array([[0, 1], [1, 2]]))
    assert out.shape == (3, 2)
    assert GCNConv(2, 2, rng=np.random.default_rng(0)) is not None
