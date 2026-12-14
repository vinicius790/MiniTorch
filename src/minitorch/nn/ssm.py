"""Modelos de espaço de estados seletivo (Mamba/SSM) e camadas Sparse Mixture-of-Experts."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from minitorch import functional as F
from minitorch.nn.container import ModuleList
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.nn.ssm_moe import TopKRouter
from minitorch.tensor import Tensor, get_default_dtype, get_rng, stack

__all__ = ["SelectiveSSM", "SparseMoE"]


class SelectiveSSM(Module):
    """Bloco de espaço de estados seletivo (estilo Mamba) sobre sequências ``(B, L, d_model)``."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 8,
        expand: int = 2,
        dt_rank: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if d_model < 1 or d_state < 1 or expand < 1:
            raise ValueError("d_model, d_state e expand devem ser >= 1")
        g = get_rng() if rng is None else rng
        dtype = get_default_dtype()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand
        self.dt_rank = max(1, math.ceil(d_model / 16)) if dt_rank is None else int(dt_rank)
        if self.dt_rank < 1:
            raise ValueError("dt_rank deve ser >= 1")
        self.in_proj = Linear(d_model, 2 * self.d_inner, bias=False, rng=g)
        self.x_proj = Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False, rng=g)
        self.dt_proj = Linear(self.dt_rank, self.d_inner, bias=True, rng=g)
        a_init = np.broadcast_to(
            np.log(np.arange(1, d_state + 1, dtype=dtype))[None, :],
            (self.d_inner, d_state),
        ).copy()
        self.A_log = Parameter(a_init, "A_log")
        self.D = Parameter(np.ones(self.d_inner, dtype=dtype), "D")
        self.out_proj = Linear(self.d_inner, d_model, bias=False, rng=g)

    def _step_core(
        self, u_t: Tensor, z_t: Tensor, h: Tensor, a_neg: Tensor
    ) -> Tuple[Tensor, Tensor]:
        proj = self.x_proj(u_t)
        dt_raw = proj[:, : self.dt_rank]
        b_t = proj[:, self.dt_rank : self.dt_rank + self.d_state]
        c_t = proj[:, self.dt_rank + self.d_state :]
        dt = F.softplus(self.dt_proj(dt_raw))  # (B, d_inner)
        # h: (B, d_inner, d_state)
        dA = (dt.unsqueeze(-1) * a_neg.unsqueeze(0)).exp()
        dB_u = (dt * u_t).unsqueeze(-1) * b_t.unsqueeze(1)
        h_new = h * dA + dB_u
        y_t = (h_new * c_t.unsqueeze(1)).sum(axis=-1) + u_t * self.D
        out_t = self.out_proj(y_t * F.silu(z_t))
        return out_t, h_new

    def step(self, x_t: Tensor, state: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """Executa um único passo recorrente causal ``(B, d_model) -> (y_t, novo_estado)``."""
        if x_t.ndim != 2 or x_t.shape[1] != self.d_model:
            raise ValueError(f"esperado shape (B, {self.d_model}); recebeu {x_t.shape}")
        batch = x_t.shape[0]
        dtype = x_t.data.dtype
        if state is None:
            h = Tensor(np.zeros((batch, self.d_inner, self.d_state), dtype=dtype), dtype=dtype)
        else:
            h = state
        xz = self.in_proj(x_t)
        u_t = F.silu(xz[:, : self.d_inner])
        z_t = xz[:, self.d_inner :]
        a_neg = -self.A_log.exp()
        return self._step_core(u_t, z_t, h, a_neg)

    def forward(self, x: Tensor) -> Tensor:
        """Processa sequência causal ``(B, L, d_model) -> (B, L, d_model)``."""
        if x.ndim != 3 or x.shape[2] != self.d_model:
            raise ValueError(f"esperado shape (B, L, {self.d_model}); recebeu {x.shape}")
        batch, seq_len, _ = x.shape
        dtype = x.data.dtype
        xz = self.in_proj(x)
        u = F.silu(xz[:, :, : self.d_inner])
        z = xz[:, :, self.d_inner :]
        a_neg = -self.A_log.exp()
        h = Tensor(np.zeros((batch, self.d_inner, self.d_state), dtype=dtype), dtype=dtype)
        outputs: List[Tensor] = []
        for t in range(seq_len):
            out_t, h = self._step_core(u[:, t, :], z[:, t, :], h, a_neg)
            outputs.append(out_t)
        return stack(outputs, axis=1)


class _ExpertFFN(Module):
    def __init__(self, d_model: int, d_ff: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.w1 = Linear(d_model, d_ff, rng=rng)
        self.w2 = Linear(d_ff, d_model, rng=rng)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)))


class SparseMoE(Module):
    """Camada Mixture-of-Experts esparsa com ``TopKRouter`` e perda auxiliar de balanceamento."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int = 4,
        top_k: int = 2,
        shared_expert: bool = False,
        aux_loss_coef: float = 1e-2,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if d_model < 1 or d_ff < 1:
            raise ValueError("d_model e d_ff devem ser >= 1")
        if aux_loss_coef < 0:
            raise ValueError("aux_loss_coef deve ser >= 0")
        g = get_rng() if rng is None else rng
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_loss_coef = float(aux_loss_coef)
        self.router = TopKRouter(d_model, num_experts, top_k=top_k)
        self.experts = ModuleList([_ExpertFFN(d_model, d_ff, rng=g) for _ in range(num_experts)])
        self.shared = _ExpertFFN(d_model, d_ff, rng=g) if shared_expert else None
        self.last_aux_loss: Optional[Tensor] = None
        self.last_expert_counts: Optional[np.ndarray] = None

    def forward(self, x: Tensor) -> Tensor:
        """Roteia cada token de forma esparsa apenas aos ``top_k`` especialistas ativos."""
        orig_shape = x.shape
        if x.ndim < 2 or orig_shape[-1] != self.d_model:
            raise ValueError(f"esperado última dimensão {self.d_model}; recebeu {orig_shape}")
        flat_x = x.reshape(-1, self.d_model)
        n_tokens = flat_x.shape[0]
        weights, indices, aux = self.router(flat_x)  # (T, k), (T, k), scalar
        self.last_aux_loss = aux * self.aux_loss_coef
        self.last_expert_counts = np.bincount(indices.ravel(), minlength=self.num_experts)

        out: Optional[Tensor] = None
        for e_idx, expert in enumerate(self.experts):
            tok_pos, k_pos = np.where(indices == e_idx)
            if tok_pos.size == 0:
                continue
            e_in = flat_x[tok_pos]
            e_w = weights[tok_pos, k_pos].unsqueeze(-1)
            contrib = F.scatter_add(expert(e_in) * e_w, tok_pos, dim_size=n_tokens)
            out = contrib if out is None else out + contrib
        if out is None:
            out = Tensor(np.zeros_like(flat_x.data), dtype=flat_x.data.dtype)
        if self.shared is not None:
            out = out + self.shared(flat_x)
        return out.reshape(*orig_shape)
