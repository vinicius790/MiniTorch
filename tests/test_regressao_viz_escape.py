"""Nomes de tensor com aspas ou barras invertidas geram rótulo DOT válido."""

import numpy as np

from minitorch.tensor import Tensor
from minitorch.viz import to_dot


def test_quote_and_backslash_are_escaped_in_leaf_label():
    t = Tensor(np.ones(2), requires_grad=True, name='a"b\\c')
    dot = to_dot((t * 2).sum())
    leaf = [line for line in dot.splitlines() if 'fillcolor="#cfe2ff"' in line]
    assert leaf, "nó folha não encontrado"
    assert '\\"' in leaf[0] and '\\\\c' in leaf[0]


def test_normal_names_unchanged():
    t = Tensor(np.ones(2), requires_grad=True, name="peso")
    dot = to_dot((t * 2).sum())
    assert 'label="peso\\n(2,)"' in dot
