"""Varredura de gradcheck sobre métodos e operações de Tensor (diferenças finitas contra backward)."""

import zlib

import numpy as np
import pytest

import minitorch as mt
from minitorch import autograd
from minitorch.tensor import Tensor


def _x(shape, seed, lo=-1.5, hi=1.5):
    return Tensor(np.random.default_rng(seed).uniform(lo, hi, shape), requires_grad=True)


CASES = [
    ("abs", (3, 4), lambda x: x.abs()),
    ("neg", (3, 4), lambda x: -x),
    ("exp", (3, 4), lambda x: x.exp()),
    ("tanh", (3, 4), lambda x: x.tanh()),
    ("sigmoid", (3, 4), lambda x: x.sigmoid()),
    ("relu", (3, 4), lambda x: x.relu()),
    ("sin", (3, 4), lambda x: x.sin()),
    ("cos", (3, 4), lambda x: x.cos()),
    ("log1p", (3, 4), lambda x: (x * x + 1).log1p()),
    ("expm1", (3, 4), lambda x: x.expm1()),
    ("square", (3, 4), lambda x: x.square()),
    ("sqrt", (3, 4), lambda x: (x * x + 0.5).sqrt()),
    ("clamp", (3, 4), lambda x: x.clamp(-0.5, 0.5)),
    ("softmax", (3, 4), lambda x: x.softmax(-1)),
    ("log_softmax", (3, 4), lambda x: x.log_softmax(0)),
    ("sum_axis", (3, 4), lambda x: x.sum(axis=-1)),
    ("mean_keepdims", (3, 4), lambda x: x.mean(axis=0, keepdims=True)),
    ("max_axis", (3, 4), lambda x: x.max(axis=1)),
    ("min_all", (3, 4), lambda x: x.min()),
    ("var", (3, 4), lambda x: x.var(axis=0, ddof=1)),
    ("std", (3, 4), lambda x: x.std(axis=1)),
    ("logsumexp", (3, 4), lambda x: x.logsumexp(axis=0)),
    ("prod_axis", (3, 4), lambda x: x.prod(axis=0)),
    ("cumsum", (3, 4), lambda x: x.cumsum(axis=1)),
    ("norm_p3", (3, 4), lambda x: x.norm(ord=3, axis=1)),
    ("norm_inf", (3, 4), lambda x: x.norm(ord=np.inf)),
    ("norm_1", (3, 4), lambda x: x.norm(ord=1)),
    ("reshape", (3, 4), lambda x: x.reshape(-1)),
    ("transpose", (3, 4), lambda x: x.transpose()),
    ("flatten", (3, 4), lambda x: x.flatten(1)),
    ("squeeze", (3, 4), lambda x: x.reshape(1, 3, 4).squeeze(0)),
    ("unsqueeze", (3, 4), lambda x: x.unsqueeze(-1)),
    ("permute", (3, 4), lambda x: x.permute(1, 0)),
    ("flip", (3, 4), lambda x: x.flip(0)),
    ("roll", (3, 4), lambda x: x.roll(1, axis=1)),
    ("repeat", (3, 4), lambda x: x.repeat(2, 1)),
    ("tril", (4, 4), lambda x: x.tril(-1)),
    ("triu", (4, 4), lambda x: x.triu(1)),
    ("diagonal", (4, 4), lambda x: x.diagonal()),
    ("trace", (4, 4), lambda x: x.trace()),
    ("expand", (3, 4), lambda x: x.reshape(1, 3, 4).expand(2, 3, 4)),
    ("swapaxes", (3, 4), lambda x: x.swapaxes(0, 1)),
    (
        "masked_fill",
        (3, 4),
        lambda x: x.masked_fill(np.array([[True, False, False, False]] * 3), 0.0),
    ),
    ("getitem_slice", (3, 4), lambda x: x[:, 1:3]),
    ("getitem_negative", (3, 4), lambda x: x[-1]),
    ("getitem_bool", (3, 4), lambda x: x[x.data > 0]),
    ("getitem_ellipsis", (3, 4), lambda x: x[..., None]),
    ("topk_values", (3, 4), lambda x: x.topk(2, axis=1)[0]),
    ("sort_values", (3, 4), lambda x: x.sort(axis=0)[0]),
    ("split", (3, 4), lambda x: x.split([1, 2], axis=0)[1]),
    ("chunk", (3, 4), lambda x: x.chunk(2, axis=1)[1]),
    ("index_select", (3, 4), lambda x: x.index_select(1, np.array([3, 0, 0]))),
    ("gather_negative", (3, 4), lambda x: x.gather(1, np.array([[0, -1], [1, 2], [3, 3]]))),
    ("pow_positive_base", (3, 4), lambda x: (x * x + 1) ** 2.5),
    ("rpow", (3, 4), lambda x: 2.0**x),
    ("rtruediv", (3, 4), lambda x: 1.0 / (x * x + 1)),
    ("rsub", (3, 4), lambda x: 1.0 - x),
    ("maximum_scalar", (3, 4), lambda x: x.maximum(0.2)),
    ("minimum_tensor", (3, 4), lambda x: x.minimum(x * 0.5)),
    ("matmul_vector", (3, 4), lambda x: x.sum(axis=0) @ x.T),
    ("broadcast_mul", (3, 4), lambda x: x * np.arange(4.0)),
    ("mask_mul", (3, 4), lambda x: x * (x > 0.1)),
    ("cat", (3, 4), lambda x: mt.cat([x, x * x], axis=0)),
    ("stack", (3, 4), lambda x: mt.stack([x, x.exp()], axis=1)),
    ("where", (3, 4), lambda x: mt.where(x.data > 0, x, x * x)),
    ("einsum_trace", (4, 4), lambda x: mt.einsum("ii->", x)),
    ("einsum_diagonal", (4, 4), lambda x: mt.einsum("ii->i", x)),
    ("einsum_batched", (3, 4), lambda x: mt.einsum("ij,kj->ik", x, x.exp())),
]


@pytest.mark.parametrize("nome,forma,fn", CASES, ids=[c[0] for c in CASES])
def test_gradcheck(nome, forma, fn):
    # semente determinística: hash() do Python varia entre processos
    assert autograd.gradcheck(fn, [_x(forma, seed=zlib.crc32(nome.encode()))])


def test_astype_float32_gradient_is_exact():
    # gradcheck não serve aqui: a diferença numérica em float32 é menos precisa que o gradiente.
    x = Tensor(np.array([0.3, -1.2, 2.5]), requires_grad=True)
    (x.astype(np.float32).astype(np.float64) * 2).sum().backward()
    assert np.array_equal(x.grad, [2.0, 2.0, 2.0])
