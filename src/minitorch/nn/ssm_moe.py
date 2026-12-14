"""Blocos auxiliares para SSM/MoE: LayerScale, viés ALiBi e roteador top-k."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from minitorch import functional as F
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.tensor import Tensor, get_default_dtype

__all__ = ["LayerScale", "ALiBiPositionalBias", "TopKRouter"]


class LayerScale(Module):
    """Escala por canal aprendida: ``x * gamma`` (gamma inicia pequeno)."""

    def __init__(self, dim: int, init_values: float = 1e-4) -> None:
        """Cria ``gamma`` de shape ``(dim,)`` preenchido com ``init_values``."""
        super().__init__()
        self.dim = dim
        self.gamma = Parameter(np.full(dim, init_values), "gamma")

    def forward(self, x: Tensor) -> Tensor:
        """Multiplica ``x`` (..., dim) por ``gamma``."""
        return x * self.gamma


class ALiBiPositionalBias(Module):
    """Viés linear de atenção (ALiBi) com máscara causal embutida."""

    def __init__(self, num_heads: int) -> None:
        """Calcula as inclinações ``2^(-8 i / H)`` para ``i = 1..H``."""
        super().__init__()
        self.num_heads = num_heads
        i = np.arange(1, num_heads + 1, dtype=get_default_dtype())
        self.register_buffer("slopes", 2.0 ** (-8.0 * i / num_heads))

    def forward(self, seq_len: int) -> Tensor:
        """Devolve o viés (1, H, L, L): ``-slope * distância``; ``-inf`` no futuro."""
        pos = np.arange(seq_len)
        dist = pos[:, None] - pos[None, :]  # query - key
        slopes = np.asarray(self.slopes, dtype=get_default_dtype())
        bias = -slopes[:, None, None] * np.maximum(dist, 0)[None]
        bias = np.where((dist < 0)[None], -np.inf, bias)
        return Tensor(bias[None], dtype=slopes.dtype)


class TopKRouter(Module):
    """Roteador de MoE: softmax sobre especialistas e seleção top-k."""

    def __init__(self, d_model: int, num_experts: int, top_k: int = 2) -> None:
        """Valida ``top_k <= num_experts`` e cria a projeção dos logits."""
        super().__init__()
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f"top_k={top_k} inválido para {num_experts} especialistas")
        self.d_model, self.num_experts, self.top_k = d_model, num_experts, top_k
        self.gate = Linear(d_model, num_experts, bias=False)

    def forward(self, x: Tensor) -> Tuple[Tensor, np.ndarray, Tensor]:
        """Devolve ``(pesos (..., k), índices (..., k), aux_loss)``.

        Os pesos são renormalizados e diferenciáveis; a perda auxiliar é
        ``E * Σ f_i P_i`` com ``f`` (fração de tokens por especialista) detached.
        """
        e, k = self.num_experts, self.top_k
        probs = F.softmax(self.gate(x), axis=-1)
        lead = probs.shape[:-1]
        p = probs.data
        idx = np.argsort(-p, axis=-1, kind="stable")[..., :k]
        onehot = np.eye(e, dtype=p.dtype)[idx]  # (..., k, E)
        sel = (probs.reshape(*lead, 1, e) * Tensor(onehot)).sum(axis=-1)
        weights = sel / sel.sum(axis=-1, keepdims=True)
        flat_idx = idx.reshape(-1, k)
        f = np.eye(e, dtype=p.dtype)[flat_idx].sum(axis=1).mean(axis=0) / k  # (E,)
        pmean = probs.reshape(-1, e).mean(axis=0)
        aux = (pmean * Tensor(f, dtype=p.dtype)).sum() * float(e)
        return weights, idx, aux
