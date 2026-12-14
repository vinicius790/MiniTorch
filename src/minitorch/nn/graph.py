"""Redes neurais de grafos por passagem de mensagens.

Todas as camadas recebem ``x`` (N, F) e ``edge_index`` (2, E) — linha 0 =
origem, linha 1 = destino — e devolvem (N, F'). São **equivariantes a
permutações**: renumerar os nós apenas renumera as saídas.

* :class:`GCNConv` — Kipf & Welling (2017): ``X' = D̂^{-½} Â D̂^{-½} X W``.
* :class:`SAGEConv` — GraphSAGE (Hamilton et al., 2017): ``W₁xᵢ + W₂·agg(xⱼ)``.
* :class:`GATConv` — Veličković et al. (2018): atenção aprendida sobre vizinhos.
* :class:`GINConv` — Xu et al. (2019): ``MLP((1 + ε)xᵢ + Σ xⱼ)``, tão expressiva
  quanto o teste de Weisfeiler-Lehman.

Para classificar grafos inteiros, junte vários grafos num só lote com
:func:`batch_graphs` e resuma os nós com ``global_mean_pool``/``global_add_pool``/
``global_max_pool``.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from minitorch import functional as F
from minitorch.functional.graph import (
    add_self_loops,
    gcn_norm,
    scatter_add,
    scatter_max,
    scatter_mean,
    segment_softmax,
)
from minitorch.nn import init
from minitorch.nn.dropout import Dropout
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.tensor import Tensor

__all__ = [
    "GCNConv",
    "SAGEConv",
    "GATConv",
    "GINConv",
    "global_add_pool",
    "global_mean_pool",
    "global_max_pool",
    "batch_graphs",
]


def _check(x: Tensor, edge_index: np.ndarray, in_features: int) -> np.ndarray:
    if x.ndim != 2 or x.shape[1] != in_features:
        raise ValueError(f"esperado x (N, {in_features}); recebeu {x.shape}")
    ei = np.asarray(edge_index, dtype=np.int64)
    if ei.ndim != 2 or ei.shape[0] != 2:
        raise ValueError(f"edge_index deve ter shape (2, E); recebeu {ei.shape}")
    if ei.size and (ei.min() < 0 or ei.max() >= x.shape[0]):
        raise IndexError("edge_index referencia nós inexistentes")
    return ei


class GCNConv(Module):
    """Convolução de grafo com normalização simétrica e laços próprios."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        add_self_loops: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.add_self_loops = add_self_loops
        self.lin = Linear(in_features, out_features, bias=False, rng=rng)
        self.bias = Parameter(
            np.zeros(out_features), "bias"
        ) if bias else None  # type: ignore[assignment]

    def forward(
        self, x: Tensor, edge_index: np.ndarray, edge_weight: Optional[np.ndarray] = None
    ) -> Tensor:
        ei = _check(x, edge_index, self.in_features)
        n = x.shape[0]
        if edge_weight is None:
            ei, norm = gcn_norm(ei, n, self.add_self_loops)
        else:
            norm = np.asarray(edge_weight, dtype=np.float64)
            if norm.shape != (ei.shape[1],):
                raise ValueError("edge_weight deve ter um valor por aresta")
        h = self.lin(x)
        msg = h[ei[0]] * Tensor(norm[:, None], dtype=h.data.dtype)
        out = scatter_add(msg, ei[1], n)
        return out + self.bias if self.bias is not None else out

    def extra_repr(self) -> str:
        return f"{self.in_features}, {self.out_features}"


class SAGEConv(Module):
    """GraphSAGE: ``W_self·xᵢ + W_vizinhos·agg_{j→i}(xⱼ)``, ``aggr`` em mean/sum/max."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        aggr: str = "mean",
        normalize: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if aggr not in ("mean", "sum", "max"):
            raise ValueError("aggr deve ser 'mean', 'sum' ou 'max'")
        self.in_features, self.out_features = in_features, out_features
        self.aggr, self.normalize = aggr, normalize
        self.lin_self = Linear(in_features, out_features, rng=rng)
        self.lin_neigh = Linear(in_features, out_features, bias=False, rng=rng)

    def forward(self, x: Tensor, edge_index: np.ndarray) -> Tensor:
        ei = _check(x, edge_index, self.in_features)
        n = x.shape[0]
        msgs = x[ei[0]]
        agg = {"mean": scatter_mean, "sum": scatter_add, "max": scatter_max}[self.aggr](
            msgs, ei[1], n
        )
        out = self.lin_self(x) + self.lin_neigh(agg)
        return F.normalize(out, axis=1) if self.normalize else out

    def extra_repr(self) -> str:
        return f"{self.in_features}, {self.out_features}, aggr={self.aggr}"


class GATConv(Module):
    """Atenção em grafos com ``heads`` cabeças.

    ``e_ij = LeakyReLU(aᵀ[W hᵢ ‖ W hⱼ])`` normalizado por softmax sobre os vizinhos
    de ``i``. ``concat=True`` concatena as cabeças (saída ``heads·out``); senão faz a média.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        heads: int = 1,
        concat: bool = True,
        negative_slope: float = 0.2,
        dropout: float = 0.0,
        add_self_loops: bool = True,
        bias: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if heads < 1:
            raise ValueError("heads deve ser >= 1")
        self.in_features, self.out_features, self.heads = in_features, out_features, heads
        self.concat, self.negative_slope, self.add_self_loops = (
            concat,
            negative_slope,
            add_self_loops,
        )
        self.lin = Linear(in_features, heads * out_features, bias=False, rng=rng)
        self.att_src = Parameter(np.zeros((heads, out_features)), "att_src")
        self.att_dst = Parameter(np.zeros((heads, out_features)), "att_dst")
        lim = math.sqrt(6.0 / (heads + out_features))
        init.uniform_(self.att_src, -lim, lim, rng=rng)
        init.uniform_(self.att_dst, -lim, lim, rng=rng)
        dim = heads * out_features if concat else out_features
        self.bias = Parameter(np.zeros(dim), "bias") if bias else None  # type: ignore[assignment]
        self.attn_dropout = Dropout(dropout, rng)
        self._last_attention: Optional[np.ndarray] = None

    def forward(self, x: Tensor, edge_index: np.ndarray, return_attention: bool = False) -> Tensor:
        ei = _check(x, edge_index, self.in_features)
        n = x.shape[0]
        if self.add_self_loops:
            ei = add_self_loops(ei, n)
        src, dst = ei[0], ei[1]
        h = self.lin(x).reshape(n, self.heads, self.out_features)
        a_src = (h * self.att_src).sum(axis=-1)  # (N, H)
        a_dst = (h * self.att_dst).sum(axis=-1)
        e = F.leaky_relu(a_src[src] + a_dst[dst], self.negative_slope)  # (E, H)
        alpha = self.attn_dropout(segment_softmax(e, dst, n))
        self._last_attention = alpha.data
        out = scatter_add(h[src] * alpha.unsqueeze(-1), dst, n)  # (N, H, F)
        out = out.reshape(n, self.heads * self.out_features) if self.concat else out.mean(axis=1)
        return out + self.bias if self.bias is not None else out

    @property
    def last_attention(self) -> Optional[np.ndarray]:
        """Coeficientes de atenção (E', H) do último forward (inclui laços próprios)."""
        return self._last_attention

    def extra_repr(self) -> str:
        return f"{self.in_features}, {self.out_features}, heads={self.heads}, concat={self.concat}"


class GINConv(Module):
    """Graph Isomorphism Network: ``mlp((1 + ε)·xᵢ + Σ_{j→i} xⱼ)``."""

    def __init__(self, mlp: Module, eps: float = 0.0, train_eps: bool = False) -> None:
        super().__init__()
        self.mlp = mlp
        self.train_eps = train_eps
        if train_eps:
            self.eps = Parameter(np.array([eps]), "eps")
        else:
            self.eps_value = float(eps)

    def forward(self, x: Tensor, edge_index: np.ndarray) -> Tensor:
        ei = _check(x, edge_index, x.shape[1])
        agg = scatter_add(x[ei[0]], ei[1], x.shape[0])
        if self.train_eps:
            self_term = x * (1.0 + self.eps)
        else:
            self_term = x * (1.0 + self.eps_value)
        return self.mlp(self_term + agg)


def _pool_size(batch: np.ndarray, num_graphs: Optional[int]) -> Tuple[np.ndarray, int]:
    b = np.asarray(batch, dtype=np.int64)
    return b, int(num_graphs) if num_graphs is not None else (int(b.max()) + 1 if b.size else 0)


def global_add_pool(x: Tensor, batch: np.ndarray, num_graphs: Optional[int] = None) -> Tensor:
    """Soma os nós de cada grafo do lote (``batch[i]`` = grafo do nó i)."""
    b, n = _pool_size(batch, num_graphs)
    return scatter_add(x, b, n)


def global_mean_pool(x: Tensor, batch: np.ndarray, num_graphs: Optional[int] = None) -> Tensor:
    """Média dos nós de cada grafo do lote."""
    b, n = _pool_size(batch, num_graphs)
    return scatter_mean(x, b, n)


def global_max_pool(x: Tensor, batch: np.ndarray, num_graphs: Optional[int] = None) -> Tensor:
    """Máximo dos nós de cada grafo do lote."""
    b, n = _pool_size(batch, num_graphs)
    return scatter_max(x, b, n)


def batch_graphs(
    graphs: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Junta grafos ``(x, edge_index)`` num grafo desconexo único.

    Devolve ``(x, edge_index, batch)`` com os índices de arestas deslocados e
    ``batch[i]`` = grafo de origem do nó ``i``.
    """
    xs: List[np.ndarray] = []
    eis: List[np.ndarray] = []
    batch: List[np.ndarray] = []
    offset = 0
    for g, (x, ei) in enumerate(graphs):
        x = np.asarray(x)
        xs.append(x)
        eis.append(np.asarray(ei, dtype=np.int64).reshape(2, -1) + offset)
        batch.append(np.full(x.shape[0], g, dtype=np.int64))
        offset += x.shape[0]
    if not xs:
        raise ValueError("batch_graphs: lista vazia")
    return np.concatenate(xs), np.concatenate(eis, axis=1), np.concatenate(batch)
