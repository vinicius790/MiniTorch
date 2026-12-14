"""Fluxos normalizadores: densidade exata por mudança de variáveis.

Um fluxo é uma bijeção diferenciável ``z = f(x)`` com Jacobiano de determinante
barato. A densidade dos dados sai da fórmula de mudança de variáveis::

    log p(x) = log p_Z(f(x)) + log |det ∂f/∂x|

``RealNVP`` (Dinh et al., 2017) empilha **acoplamentos afins**: metade das
coordenadas (escolhida por uma máscara) passa intacta e parametriza uma
transformação afim da outra metade. O Jacobiano é triangular, então o log-det é
só a soma das escalas — exato, sem aproximação.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from minitorch.distributions import Normal
from minitorch.nn.activation import SiLU, Tanh
from minitorch.nn.container import ModuleList, Sequential
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.tensor import Tensor, get_rng, no_grad

__all__ = ["AffineCoupling", "RealNVP"]


def _mlp(
    dim_in: int, hidden: int, dim_out: int, layers: int, rng: Optional[np.random.Generator]
) -> Sequential:
    mods: List[Module] = []
    prev = dim_in
    for _ in range(layers):
        mods += [Linear(prev, hidden, rng=rng), SiLU()]
        prev = hidden
    last = Linear(prev, dim_out, rng=rng)
    last.weight.data[...] = 0.0  # começa como identidade: s = t = 0
    mods.append(last)
    return Sequential(*mods)


class AffineCoupling(Module):
    """Acoplamento afim com máscara binária ``mask`` (1 = coordenada condicionante).

    ``y = m⊙x + (1-m)⊙(x·exp(s) + t)``, com ``(s, t) = rede(m⊙x)`` e
    ``s = escala·tanh(·)`` (limitada, para estabilidade). log|det| = Σ (1-m)⊙s.
    """

    def __init__(
        self,
        mask: np.ndarray,
        hidden: int = 64,
        layers: int = 2,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        m = np.asarray(mask, dtype=np.float64)
        if m.ndim != 1 or not np.all((m == 0) | (m == 1)) or m.min() == m.max():
            raise ValueError("mask deve ser um vetor 0/1 com os dois valores presentes")
        self.dim = m.size
        self.register_buffer("mask", m)
        self.net = _mlp(self.dim, hidden, 2 * self.dim, layers, rng)
        self.scale = Parameter(np.ones(self.dim), "scale")
        self.tanh = Tanh()

    def _st(self, x_masked: Tensor) -> Tuple[Tensor, Tensor]:
        h = self.net(x_masked)
        inv = Tensor(1.0 - self.mask, dtype=h.data.dtype)
        s = self.scale * self.tanh(h[:, : self.dim]) * inv
        t = h[:, self.dim :] * inv
        return s, t

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """x → (y, log|det ∂y/∂x|) por amostra."""
        m = Tensor(self.mask, dtype=x.data.dtype)
        s, t = self._st(x * m)
        y = x * m + (1.0 - m) * (x * s.exp() + t)
        return y, s.sum(axis=1)

    def inverse(self, y: Tensor) -> Tensor:
        m = Tensor(self.mask, dtype=y.data.dtype)
        s, t = self._st(y * m)
        return y * m + (1.0 - m) * ((y - t) * (-s).exp())


class RealNVP(Module):
    """Pilha de acoplamentos com máscaras alternadas sobre base N(0, I).

    ``log_prob(x)`` é a log-densidade exata; ``sample(n)`` inverte o fluxo a
    partir de ruído gaussiano. Treine minimizando ``-log_prob(x).mean()``.
    """

    def __init__(
        self,
        dim: int,
        n_layers: int = 6,
        hidden: int = 64,
        mlp_layers: int = 2,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if dim < 2:
            raise ValueError("RealNVP precisa de dim >= 2 (metade condiciona a outra)")
        if n_layers < 1:
            raise ValueError("n_layers deve ser >= 1")
        self.dim = dim
        base_mask = (np.arange(dim) % 2).astype(np.float64)
        self.layers = ModuleList(
            [
                AffineCoupling(
                    base_mask if i % 2 == 0 else 1.0 - base_mask, hidden, mlp_layers, rng
                )
                for i in range(n_layers)
            ]
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Dados → latente: devolve (z, log|det|) com shapes (N, D) e (N,)."""
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"RealNVP espera (N, {self.dim}); recebeu {x.shape}")
        log_det = Tensor(np.zeros(x.shape[0]), dtype=x.data.dtype)
        for layer in self.layers:
            x, ld = layer(x)
            log_det = log_det + ld
        return x, log_det

    def inverse(self, z: Tensor) -> Tensor:
        for layer in reversed(list(self.layers)):
            z = layer.inverse(z)
        return z

    def log_prob(self, x: Tensor) -> Tensor:
        z, log_det = self(x)
        base = Normal(np.zeros(self.dim, dtype=z.data.dtype), np.ones(self.dim, dtype=z.data.dtype))
        return base.log_prob(z).sum(axis=1) + log_det

    def sample(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        g = rng if rng is not None else get_rng()
        with no_grad():
            return self.inverse(Tensor(g.standard_normal((n, self.dim)))).data
