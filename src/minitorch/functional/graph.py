"""Operações de grafos: scatter (agregação por índice) e softmax por segmento.

Convenção de arestas: ``edge_index`` (2, E) com a linha 0 = **origem** e a
linha 1 = **destino**; mensagens fluem da origem para o destino. Todas as
operações sobre ``Tensor`` são diferenciáveis.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from minitorch.tensor import Function, Tensor, _to_int_array, _wrap

__all__ = [
    "scatter_add",
    "scatter_mean",
    "scatter_max",
    "segment_softmax",
    "degree",
    "add_self_loops",
    "remove_self_loops",
    "gcn_norm",
    "to_dense_adj",
]


def _index(index: np.ndarray, length: int) -> np.ndarray:
    idx = np.asarray(index.data if isinstance(index, Tensor) else index)
    if idx.ndim != 1 or idx.shape[0] != length:
        raise ValueError(f"index deve ser 1-D com {length} elementos; recebeu shape {idx.shape}")
    if idx.dtype.kind not in "iu":
        idx = _to_int_array(idx)
    return idx


class _ScatterAdd(Function):
    @classmethod
    def apply(
        cls, src: Tensor, index: np.ndarray, dim_size: int
    ) -> Tensor:  # type: ignore[override]
        ctx = cls(src)
        ctx.save_for_backward(index)
        out = np.zeros((dim_size,) + src.shape[1:], dtype=src.data.dtype)
        np.add.at(out, index, src.data)
        return _wrap(out, ctx, (src,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (index,) = self.saved
        return (grad[index],)


def _dim_size(index: np.ndarray, dim_size: Optional[int]) -> int:
    if dim_size is not None:
        if index.size and index.max() >= dim_size:
            raise IndexError(f"índice {index.max()} fora de dim_size={dim_size}")
        return int(dim_size)
    return int(index.max()) + 1 if index.size else 0


def scatter_add(src: Tensor, index: np.ndarray, dim_size: Optional[int] = None) -> Tensor:
    """``out[i] = Σ_{e: index[e] = i} src[e]`` ao longo do eixo 0."""
    idx = _index(index, src.shape[0])
    if idx.size and idx.min() < 0:
        raise IndexError("scatter_add: índices negativos")
    return _ScatterAdd.apply(src, idx, _dim_size(idx, dim_size))


def scatter_mean(src: Tensor, index: np.ndarray, dim_size: Optional[int] = None) -> Tensor:
    """Média por grupo (grupos vazios dão 0)."""
    idx = _index(index, src.shape[0])
    n = _dim_size(idx, dim_size)
    counts = np.maximum(np.bincount(idx, minlength=n), 1).astype(src.data.dtype)
    shape = (n,) + (1,) * (src.ndim - 1)
    return scatter_add(src, idx, n) / Tensor(counts.reshape(shape), dtype=src.data.dtype)


class _ScatterMax(Function):
    @classmethod
    def apply(
        cls, src: Tensor, index: np.ndarray, dim_size: int
    ) -> Tensor:  # type: ignore[override]
        ctx = cls(src)
        out = np.full((dim_size,) + src.shape[1:], -np.inf, dtype=src.data.dtype)
        np.maximum.at(out, index, src.data)
        winners = src.data == out[index]
        ties = np.zeros_like(out)
        np.add.at(ties, index, winners.astype(out.dtype))
        ctx.save_for_backward(index, winners, ties)
        return _wrap(np.where(np.isneginf(out), 0.0, out), ctx, (src,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        index, winners, ties = self.saved
        share = np.where(ties > 0, grad / np.maximum(ties, 1), 0.0)
        return (share[index] * winners,)


def scatter_max(src: Tensor, index: np.ndarray, dim_size: Optional[int] = None) -> Tensor:
    """Máximo por grupo; o gradiente vai para o(s) elemento(s) máximo(s) (empates dividem)."""
    idx = _index(index, src.shape[0])
    return _ScatterMax.apply(src, idx, _dim_size(idx, dim_size))


def segment_softmax(
    scores: Tensor, index: np.ndarray, num_segments: Optional[int] = None
) -> Tensor:
    """Softmax de ``scores`` (E, ...) **dentro de cada grupo** ``index`` (ex.: arestas
    que chegam ao mesmo nó, como na atenção do GAT)."""
    idx = _index(index, scores.shape[0])
    n = _dim_size(idx, num_segments)
    seg_max = np.full((n,) + scores.shape[1:], -np.inf, dtype=scores.data.dtype)
    np.maximum.at(seg_max, idx, scores.data)
    shifted = scores - Tensor(seg_max[idx], dtype=scores.data.dtype)  # constante: estabilidade
    e = shifted.exp()
    denom = scatter_add(e, idx, n)
    return e / denom[idx]


# ------------------------------------------------------------- utilitários NumPy
def _edges(edge_index: np.ndarray) -> np.ndarray:
    ei = np.asarray(edge_index, dtype=np.int64)
    if ei.ndim != 2 or ei.shape[0] != 2:
        raise ValueError(f"edge_index deve ter shape (2, E); recebeu {ei.shape}")
    return ei


def degree(index: np.ndarray, num_nodes: Optional[int] = None) -> np.ndarray:
    """Número de ocorrências de cada nó em ``index`` (ex.: grau de entrada com ``edge_index[1]``)."""
    idx = np.asarray(index, dtype=np.int64)
    n = int(num_nodes) if num_nodes is not None else (int(idx.max()) + 1 if idx.size else 0)
    return np.bincount(idx, minlength=n).astype(np.float64)


def remove_self_loops(edge_index: np.ndarray) -> np.ndarray:
    ei = _edges(edge_index)
    return ei[:, ei[0] != ei[1]]


def add_self_loops(edge_index: np.ndarray, num_nodes: int) -> np.ndarray:
    """Remove laços existentes e adiciona exatamente um laço por nó."""
    loops = np.tile(np.arange(num_nodes, dtype=np.int64), (2, 1))
    return np.concatenate([remove_self_loops(edge_index), loops], axis=1)


def gcn_norm(
    edge_index: np.ndarray, num_nodes: int, self_loops: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Pesos simétricos ``1/√(d_i d_j)`` de Kipf & Welling sobre ``Â = A + I``."""
    ei = add_self_loops(edge_index, num_nodes) if self_loops else _edges(edge_index)
    deg = degree(ei[1], num_nodes)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    return ei, inv_sqrt[ei[0]] * inv_sqrt[ei[1]]


def to_dense_adj(
    edge_index: np.ndarray, num_nodes: int, edge_weight: Optional[np.ndarray] = None
) -> np.ndarray:
    """Matriz de adjacência densa ``A[destino, origem]`` (somando arestas repetidas)."""
    ei = _edges(edge_index)
    adj = np.zeros((num_nodes, num_nodes))
    w = np.ones(ei.shape[1]) if edge_weight is None else np.asarray(edge_weight, dtype=np.float64)
    np.add.at(adj, (ei[1], ei[0]), w)
    return adj
