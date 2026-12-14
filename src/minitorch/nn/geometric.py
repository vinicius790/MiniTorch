"""Redes geométricas 3D e equivariantes: DeepSets, TNet, PointNet, EGNN e Chamfer."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from minitorch import functional as F
from minitorch.nn.dropout import Dropout
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.tensor import Tensor, cat, get_default_dtype, get_rng

__all__ = [
    "DeepSets",
    "TNet",
    "orthogonality_loss",
    "PointNetClassifier",
    "EGNNLayer",
    "chamfer_distance",
]


class DeepSets(Module):
    """Rede invariante a permutações ``rho(pool(phi(x)))`` sobre conjuntos ``(B, N, F)``."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        pool: str = "sum",
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if pool not in ("sum", "mean", "max"):
            raise ValueError(f"pool inválido: {pool!r}; use 'sum', 'mean' ou 'max'")
        if in_features < 1 or hidden_features < 1 or out_features < 1:
            raise ValueError("dimensões devem ser >= 1")
        g = get_rng() if rng is None else rng
        self.pool = pool
        self.phi1 = Linear(in_features, hidden_features, rng=g)
        self.phi2 = Linear(hidden_features, hidden_features, rng=g)
        self.rho1 = Linear(hidden_features, hidden_features, rng=g)
        self.rho2 = Linear(hidden_features, out_features, rng=g)

    def forward(self, x: Tensor, mask: Optional[Tensor | np.ndarray] = None) -> Tensor:
        """Processa conjunto ``(B, N, F)`` (com máscara booleana opcional ``(B, N)``)."""
        if x.ndim != 3:
            raise ValueError(f"esperado shape (B, N, F); recebeu {x.shape}")
        h = F.silu(self.phi2(F.silu(self.phi1(x))))
        if mask is not None:
            raw_m = mask.data if isinstance(mask, Tensor) else np.asarray(mask)
            m_arr = raw_m.astype(x.data.dtype)
            m = Tensor(m_arr[:, :, None], dtype=x.data.dtype)
            if self.pool == "sum":
                pooled = (h * m).sum(axis=1)
            elif self.pool == "mean":
                denom = np.maximum(m_arr.sum(axis=1, keepdims=True), 1.0).astype(x.data.dtype)
                pooled = (h * m).sum(axis=1) / Tensor(denom, dtype=x.data.dtype)
            else:
                neg = Tensor(np.where(m_arr[:, :, None] > 0, 0.0, -1e9).astype(x.data.dtype))
                pooled = (h + neg).max(axis=1)
        else:
            if self.pool == "sum":
                pooled = h.sum(axis=1)
            elif self.pool == "mean":
                pooled = h.mean(axis=1)
            else:
                pooled = h.max(axis=1)
        return self.rho2(F.silu(self.rho1(pooled)))


class TNet(Module):
    """Transformador espacial do PointNet prevendo matriz ``(B, k, k)`` na identidade."""

    def __init__(
        self, k: int = 3, hidden_dim: int = 32, rng: Optional[np.random.Generator] = None
    ) -> None:
        super().__init__()
        if k < 1 or hidden_dim < 1:
            raise ValueError("k e hidden_dim devem ser >= 1")
        g = get_rng() if rng is None else rng
        self.k = k
        self.fc1 = Linear(k, hidden_dim, rng=g)
        self.fc2 = Linear(hidden_dim, hidden_dim, rng=g)
        self.fc3 = Linear(hidden_dim, k * k, rng=g)
        self.fc3.weight.data[...] = 0.0
        if self.fc3.bias is not None:
            self.fc3.bias.data[...] = 0.0
        self.register_buffer("eye_k", np.eye(k, dtype=get_default_dtype()))

    def forward(self, points: Tensor) -> Tensor:
        """Retorna matrizes de transformação ``(B, k, k)`` para nuvens ``(B, N, k)``."""
        h = F.relu(self.fc2(F.relu(self.fc1(points))))
        global_feat = h.max(axis=1)
        delta = self.fc3(global_feat).reshape(points.shape[0], self.k, self.k)
        return delta + Tensor(self.eye_k, dtype=points.data.dtype).unsqueeze(0)


def orthogonality_loss(mat: Tensor) -> Tensor:
    """Regularização ``||I - A A^T||_F^2 / B`` incentivando transformações quase ortogonais."""
    if mat.ndim != 3 or mat.shape[1] != mat.shape[2]:
        raise ValueError(f"esperado shape (B, k, k); recebeu {mat.shape}")
    k = mat.shape[1]
    eye = Tensor(np.eye(k, dtype=mat.data.dtype), dtype=mat.data.dtype).unsqueeze(0)
    diff = eye - (mat @ mat.swapaxes(-1, -2))
    return (diff * diff).sum(axis=(1, 2)).mean()


class PointNetClassifier(Module):
    """Classificador PointNet invariante a permutação para nuvens de pontos ``(B, N, D)``."""

    def __init__(
        self,
        in_dims: int = 3,
        num_classes: int = 4,
        hidden_dim: int = 32,
        use_tnet: bool = True,
        dropout: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if in_dims < 1 or num_classes < 1 or hidden_dim < 1:
            raise ValueError("dimensões devem ser >= 1")
        g = get_rng() if rng is None else rng
        self.tnet = TNet(in_dims, hidden_dim=hidden_dim, rng=g) if use_tnet else None
        self.mlp1 = Linear(in_dims, hidden_dim, rng=g)
        self.mlp2 = Linear(hidden_dim, hidden_dim * 2, rng=g)
        self.head1 = Linear(hidden_dim * 2, hidden_dim, rng=g)
        self.drop = Dropout(dropout, rng=g)
        self.head2 = Linear(hidden_dim, num_classes, rng=g)

    def forward(
        self, points: Tensor, return_transform: bool = False
    ) -> Union[Tensor, Tuple[Tensor, Optional[Tensor]]]:
        """Classifica ``points`` ``(B, N, in_dims)`` em logits ``(B, num_classes)``."""
        trans = self.tnet(points) if self.tnet is not None else None
        x = (points @ trans) if trans is not None else points
        h = F.relu(self.mlp2(F.relu(self.mlp1(x))))
        pooled = h.max(axis=1)
        logits = self.head2(self.drop(F.relu(self.head1(pooled))))
        return (logits, trans) if return_transform else logits


class EGNNLayer(Module):
    """Camada E(n)-Equivariante (Satorras et al.): ``h`` invariante e ``x`` equivariante."""

    def __init__(
        self,
        node_dim: int,
        hidden_dim: int = 16,
        edge_dim: int = 0,
        update_coords: bool = True,
        coords_agg: str = "mean",
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if node_dim < 1 or hidden_dim < 1 or edge_dim < 0:
            raise ValueError("dimensões inválidas para EGNNLayer")
        if coords_agg not in ("mean", "sum"):
            raise ValueError("coords_agg deve ser 'mean' ou 'sum'")
        g = get_rng() if rng is None else rng
        self.update_coords = bool(update_coords)
        self.coords_agg = coords_agg
        self.edge_fc1 = Linear(2 * node_dim + 1 + edge_dim, hidden_dim, rng=g)
        self.edge_fc2 = Linear(hidden_dim, hidden_dim, rng=g)
        self.node_fc1 = Linear(node_dim + hidden_dim, hidden_dim, rng=g)
        self.node_fc2 = Linear(hidden_dim, node_dim, rng=g)
        if self.update_coords:
            self.coord_fc1 = Linear(hidden_dim, hidden_dim, rng=g)
            self.coord_fc2 = Linear(hidden_dim, 1, bias=False, rng=g)
            self.coord_fc2.weight.data *= 0.01
        else:
            self.coord_fc1 = None
            self.coord_fc2 = None

    def forward(
        self,
        h: Tensor,
        x: Tensor,
        edge_index: np.ndarray | Tensor,
        edge_attr: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Atualiza embeddings ``h (N, D)`` e coordenadas ``x (N, n)`` preservando simetria E(n)."""
        edges = (
            edge_index.data
            if isinstance(edge_index, Tensor)
            else np.asarray(edge_index, dtype=np.int64)
        )
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError(f"edge_index deve ter shape (2, E); recebeu {edges.shape}")
        n_nodes = h.shape[0]
        src, dst = edges[0], edges[1]
        coord_diff = x[dst] - x[src]
        radial = (coord_diff * coord_diff).sum(axis=-1, keepdims=True)
        parts = [h[dst], h[src], radial]
        if edge_attr is not None:
            parts.append(edge_attr)
        m_ij = F.silu(self.edge_fc2(F.silu(self.edge_fc1(cat(parts, axis=-1)))))
        if self.update_coords and self.coord_fc1 is not None and self.coord_fc2 is not None:
            trans = coord_diff * self.coord_fc2(F.silu(self.coord_fc1(m_ij)))
            if self.coords_agg == "mean":
                delta_x = F.scatter_mean(trans, dst, dim_size=n_nodes)
            else:
                delta_x = F.scatter_add(trans, dst, dim_size=n_nodes)
            x_new = x + delta_x
        else:
            x_new = x
        agg_m = F.scatter_add(m_ij, dst, dim_size=n_nodes)
        h_new = h + self.node_fc2(F.silu(self.node_fc1(cat([h, agg_m], axis=-1))))
        return h_new, x_new


def chamfer_distance(pc1: Tensor, pc2: Tensor) -> Tensor:
    """Distância de Chamfer bidirecional diferenciável entre ``(B, N, D)`` e ``(B, M, D)``."""
    if not isinstance(pc1, Tensor):
        pc1 = Tensor(pc1)
    if not isinstance(pc2, Tensor):
        pc2 = Tensor(pc2, dtype=pc1.data.dtype)
    if (
        pc1.ndim != 3
        or pc2.ndim != 3
        or pc1.shape[0] != pc2.shape[0]
        or pc1.shape[2] != pc2.shape[2]
    ):
        raise ValueError(f"shapes incompatíveis para Chamfer: {pc1.shape} vs {pc2.shape}")
    # Expansão de Gram via BLAS gemm evita materializar tensor 4D (B, N, M, D)
    n1 = (pc1 * pc1).sum(axis=-1, keepdims=True)  # (B, N, 1)
    n2 = (pc2 * pc2).sum(axis=-1).unsqueeze(1)  # (B, 1, M)
    dist2 = n1 + n2 - (pc1 @ pc2.swapaxes(-1, -2)) * 2.0
    d12 = dist2.min(axis=2).mean(axis=1)
    d21 = dist2.min(axis=1).mean(axis=1)
    return (d12 + d21).mean()
