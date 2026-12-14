"""Operações básicas: álgebra linear, distâncias, one-hot, dropout, padding e embedding."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np

from minitorch.functional._utils import _int_targets
from minitorch.tensor import Function, Tensor, _wrap, get_rng

__all__ = [
    "matmul",
    "linear",
    "bilinear",
    "cosine_similarity",
    "pairwise_distance",
    "normalize",
    "one_hot",
    "dropout",
    "pad",
    "embedding",
]


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """Produto matricial com broadcasting (``a @ b``)."""
    return a @ b


def linear(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    """y = x @ Wᵀ + b, com W de shape (saída, entrada)."""
    out = x @ weight.T
    if bias is not None:
        out = out + bias
    return out


def bilinear(x1: Tensor, x2: Tensor, weight: Tensor, bias: Optional[Tensor] = None) -> Tensor:
    """y_k = x1ᵀ · W_k · x2 + b_k, com W de shape (saída, in1, in2)."""
    out = x1 @ weight.swapaxes(0, 1).reshape(weight.shape[1], -1)  # (N, out·in2)
    out = (out.reshape(x1.shape[0], weight.shape[0], weight.shape[2]) * x2.unsqueeze(1)).sum(
        axis=-1
    )
    if bias is not None:
        out = out + bias
    return out


def cosine_similarity(a: Tensor, b: Tensor, axis: int = 1, eps: float = 1e-8) -> Tensor:
    """cos(a, b) = a·b / max(‖a‖·‖b‖, eps) ao longo de ``axis``."""
    dot = (a * b).sum(axis=axis)
    na = (a * a).sum(axis=axis).sqrt()
    nb = (b * b).sum(axis=axis).sqrt()
    return dot / (na * nb).maximum(eps)


def pairwise_distance(a: Tensor, b: Tensor, p: float = 2.0, eps: float = 1e-6) -> Tensor:
    """‖a - b + eps‖_p ao longo do último eixo (como ``torch.pairwise_distance``)."""
    return (a - b + eps).norm(ord=p, axis=-1)


def normalize(x: Tensor, p: float = 2.0, axis: int = 1, eps: float = 1e-12) -> Tensor:
    """x / max(‖x‖_p, eps) ao longo de ``axis``."""
    return x / x.norm(ord=p, axis=axis, keepdims=True).maximum(eps)


def one_hot(indices: Union[Tensor, np.ndarray, Sequence[int]], num_classes: int = -1) -> Tensor:
    """Codificação one-hot (tensor float, sem gradiente) com shape (..., C)."""
    idx = _int_targets(indices)
    if idx.size and idx.min() < 0:
        raise ValueError("one_hot não aceita índices negativos")
    c = int(idx.max()) + 1 if num_classes < 0 else num_classes
    if idx.size and idx.max() >= c:
        raise ValueError(f"índice {int(idx.max())} >= num_classes={c}")
    return Tensor(np.eye(c)[idx])


def dropout(
    x: Tensor,
    p: float = 0.5,
    training: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Tensor:
    """Zera elementos com probabilidade ``p`` e escala o resto por 1/(1-p) (inverted dropout)."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p deve estar em [0, 1]; recebeu {p}")
    if not training or p == 0.0:
        return x
    if p == 1.0:
        return x * 0.0
    g = rng if rng is not None else get_rng()
    mask = (g.random(x.shape) >= p).astype(x.data.dtype) / (1.0 - p)
    return x * Tensor(mask, dtype=x.data.dtype)


class Pad(Function):
    @classmethod
    def apply(cls, a: Tensor, pad_width: Tuple[Tuple[int, int], ...], value: float) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(pad_width, a.data.shape)
        out = np.pad(a.data, pad_width, mode="constant", constant_values=value)
        return _wrap(out, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        pad_width, shape = self.saved
        key = tuple(slice(before, before + s) for (before, _), s in zip(pad_width, shape))
        return (grad[key],)


def pad(
    x: Tensor,
    pad_width: Union[int, Sequence[int], Sequence[Sequence[int]]],
    value: float = 0.0,
) -> Tensor:
    """Preenchimento constante no estilo ``np.pad`` (int, (antes, depois) ou um par por eixo)."""
    pw = np.broadcast_to(np.asarray(pad_width, dtype=np.int64), (x.ndim, 2))
    if (pw < 0).any():
        raise ValueError("pad não aceita valores negativos")
    return Pad.apply(x, tuple((int(a), int(b)) for a, b in pw), float(value))


class Embedding(Function):
    @classmethod
    def apply(cls, weight: Tensor, indices: np.ndarray, padding_idx: Optional[int]) -> Tensor:
        ctx = cls(weight)
        ctx.save_for_backward(indices, weight.data.shape, padding_idx)
        return _wrap(weight.data[indices], ctx, (weight,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        indices, shape, padding_idx = self.saved
        dw = np.zeros(shape, dtype=grad.dtype)
        np.add.at(dw, indices, grad)  # índices repetidos somam
        if padding_idx is not None:
            dw[padding_idx] = 0.0
        return (dw,)


def embedding(
    indices: Union[Tensor, np.ndarray, Sequence[int]],
    weight: Tensor,
    padding_idx: Optional[int] = None,
) -> Tensor:
    """Busca linhas de ``weight`` (V, D) por índices inteiros de qualquer shape."""
    idx = _int_targets(indices)
    v = weight.shape[0]
    if idx.size and (idx.min() < 0 or idx.max() >= v):
        raise IndexError(f"índices de embedding fora de [0, {v})")
    return Embedding.apply(weight, idx, padding_idx)
