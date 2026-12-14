"""Modelos de difusão (DDPM, Ho et al., 2020) e amostragem DDIM (Song et al., 2021).

Processo direto (fixo): ``x_t = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε``, com ε ~ N(0, I) e
``ᾱ_t = Π (1 - β_s)``. Uma rede ``ε_θ(x_t, t)`` aprende a prever o ruído
(perda MSE simples); a amostragem inverte o processo passo a passo.

Uso::

    model = TimeMLP(dim=2)
    diffusion = GaussianDiffusion(model, timesteps=100, schedule="cosine")
    loss = diffusion.loss(x0)            # um passo de treino
    amostras = diffusion.sample(500)     # DDPM ancestral (T passos)
    rapidas = diffusion.ddim_sample(500, steps=20)  # DDIM determinística
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple, Union

import numpy as np

from minitorch import functional as F
from minitorch.nn.activation import SiLU
from minitorch.nn.container import Sequential
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.tensor import Tensor, cat, get_rng, no_grad

__all__ = ["make_beta_schedule", "sinusoidal_embedding", "TimeMLP", "GaussianDiffusion"]

Denoiser = Union[Module, Callable[[Tensor, np.ndarray], Tensor]]


def make_beta_schedule(
    timesteps: int, kind: str = "cosine", beta_start: float = 1e-4, beta_end: float = 0.02
) -> np.ndarray:
    """Agenda de variâncias β_1..β_T: ``"linear"`` (Ho et al.) ou ``"cosine"``
    (Nichol & Dhariwal, 2021: ᾱ_t segue um cosseno, β limitado a 0.999).

    Na linear, ``beta_start``/``beta_end`` referem-se a T = 1000 e são escalados por
    1000/T (como em *improved diffusion*), para que ᾱ_T ≈ 0 qualquer que seja T.
    """
    if timesteps < 1:
        raise ValueError("timesteps deve ser >= 1")
    if kind == "linear":
        scale = 1000.0 / timesteps
        return np.clip(np.linspace(scale * beta_start, scale * beta_end, timesteps), 1e-8, 0.999)
    if kind == "cosine":
        s = 0.008
        steps = np.arange(timesteps + 1) / timesteps
        f = np.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bar = f / f[0]
        return np.clip(1.0 - alpha_bar[1:] / alpha_bar[:-1], 1e-8, 0.999)
    raise ValueError(f"kind deve ser 'linear' ou 'cosine'; recebeu {kind!r}")


def sinusoidal_embedding(t: np.ndarray, dim: int, max_period: float = 10_000.0) -> np.ndarray:
    """Embedding senoidal de passos inteiros (como as posições do Transformer)."""
    if dim < 2 or dim % 2:
        raise ValueError("dim deve ser par e >= 2")
    half = dim // 2
    freqs = np.exp(-math.log(max_period) * np.arange(half) / half)
    args = np.asarray(t, dtype=np.float64).reshape(-1, 1) * freqs[None, :]
    return np.concatenate([np.sin(args), np.cos(args)], axis=1)


class TimeMLP(Module):
    """Rede de ruído ``ε_θ(x, t)``: MLP com SiLU sobre ``[x, embedding(t)]``."""

    def __init__(
        self,
        dim: int,
        hidden: int = 128,
        time_dim: int = 32,
        n_layers: int = 3,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        self.dim, self.time_dim = dim, time_dim
        layers: List[Module] = []
        prev = dim + time_dim
        for _ in range(n_layers):
            layers += [Linear(prev, hidden, rng=rng), SiLU()]
            prev = hidden
        layers.append(Linear(prev, dim, rng=rng))
        self.net = Sequential(*layers)

    def forward(self, x: Tensor, t: np.ndarray) -> Tensor:
        emb = Tensor(sinusoidal_embedding(t, self.time_dim), dtype=x.data.dtype)
        return self.net(cat([x, emb], axis=1))


class GaussianDiffusion:
    """Processo de difusão gaussiano em torno de uma rede de ruído.

    Args:
        model: ``Module`` (ou função) ``(x_t, t) -> ε̂`` com ``t`` inteiros em [0, T).
        timesteps: número de passos T.
        schedule: ``"cosine"`` ou ``"linear"`` (ou um array de betas).
    """

    def __init__(
        self, model: Denoiser, timesteps: int = 100, schedule: Union[str, np.ndarray] = "cosine"
    ) -> None:
        betas = (
            make_beta_schedule(timesteps, schedule)
            if isinstance(schedule, str)
            else np.asarray(schedule, dtype=np.float64)
        )
        if betas.ndim != 1 or np.any(betas <= 0) or np.any(betas >= 1):
            raise ValueError("betas devem estar em (0, 1)")
        self.model = model
        self.timesteps = len(betas)
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alpha_bar = np.cumprod(self.alphas)
        self.alpha_bar_prev = np.concatenate([[1.0], self.alpha_bar[:-1]])
        # variância da posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = betas * (1.0 - self.alpha_bar_prev) / (1.0 - self.alpha_bar)

    # ------------------------------------------------------------- processo
    def _coef(self, values: np.ndarray, t: np.ndarray, ndim: int) -> np.ndarray:
        return values[t].reshape((-1,) + (1,) * (ndim - 1))

    def q_sample(
        self,
        x0: Tensor,
        t: np.ndarray,
        noise: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Tensor:
        """Amostra x_t ~ q(x_t | x_0) (forma fechada)."""
        t = np.asarray(t, dtype=np.int64)
        if noise is None:
            noise = (rng if rng is not None else get_rng()).standard_normal(x0.shape)
        a = self._coef(np.sqrt(self.alpha_bar), t, x0.ndim)
        b = self._coef(np.sqrt(1.0 - self.alpha_bar), t, x0.ndim)
        return x0 * Tensor(a, dtype=x0.data.dtype) + Tensor(b * noise, dtype=x0.data.dtype)

    def loss(self, x0: Tensor, rng: Optional[np.random.Generator] = None) -> Tensor:
        """Perda "simples" do DDPM: ``‖ε - ε_θ(x_t, t)‖²`` com t uniforme."""
        g = rng if rng is not None else get_rng()
        t = g.integers(0, self.timesteps, size=x0.shape[0])
        noise = g.standard_normal(x0.shape)
        xt = self.q_sample(x0, t, noise)
        return F.mse_loss(self.model(xt, t), Tensor(noise, dtype=x0.data.dtype))

    # ------------------------------------------------------------ amostragem
    def _eps(self, x: np.ndarray, t: int) -> np.ndarray:
        steps = np.full(x.shape[0], t, dtype=np.int64)
        with no_grad():
            out = self.model(Tensor(x), steps)
        return out.data if isinstance(out, Tensor) else np.asarray(out)

    def _eval_mode(self) -> Optional[bool]:
        if isinstance(self.model, Module):
            was = self.model.training
            self.model.eval()
            return was
        return None

    def _restore_mode(self, was: Optional[bool]) -> None:
        if was is not None and isinstance(self.model, Module):
            self.model.train(was)

    def sample(
        self,
        n: int,
        shape: Optional[tuple] = None,
        rng: Optional[np.random.Generator] = None,
        return_trajectory: bool = False,
    ) -> Union[np.ndarray, List[np.ndarray]]:
        """Amostragem ancestral DDPM com T passos (variância da posterior)."""
        g = rng if rng is not None else get_rng()
        dims = shape if shape is not None else (self._infer_dim(),)
        x = g.standard_normal((n,) + tuple(dims))
        traj = [x]
        was = self._eval_mode()
        try:
            for t in reversed(range(self.timesteps)):
                eps = self._eps(x, t)
                coef = self.betas[t] / math.sqrt(1.0 - self.alpha_bar[t])
                mean = (x - coef * eps) / math.sqrt(self.alphas[t])
                if t > 0:
                    x = mean + math.sqrt(self.posterior_variance[t]) * g.standard_normal(x.shape)
                else:
                    x = mean
                if return_trajectory:
                    traj.append(x)
        finally:
            self._restore_mode(was)
        return traj if return_trajectory else x

    def ddim_sample(
        self,
        n: int,
        steps: int = 20,
        eta: float = 0.0,
        shape: Optional[tuple] = None,
        rng: Optional[np.random.Generator] = None,
        clip_denoised: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        """Amostragem DDIM com ``steps`` ≤ T passos; ``eta=0`` é determinística.

        ``clip_denoised=(lo, hi)`` recorta a previsão de x₀ ao intervalo dos dados e
        recalcula ε de forma consistente — essencial com modelos imperfeitos, pois
        nos passos iniciais (ᾱ_t ≈ 0) o erro de ε é amplificado por 1/√ᾱ_t.
        """
        if not 1 <= steps <= self.timesteps:
            raise ValueError(f"steps deve estar em [1, {self.timesteps}]")
        g = rng if rng is not None else get_rng()
        dims = shape if shape is not None else (self._infer_dim(),)
        x = g.standard_normal((n,) + tuple(dims))
        seq = np.unique(np.linspace(0, self.timesteps - 1, steps).round().astype(int))[::-1]
        was = self._eval_mode()
        try:
            for i, t in enumerate(seq):
                ab = self.alpha_bar[t]
                ab_prev = self.alpha_bar[seq[i + 1]] if i + 1 < len(seq) else 1.0
                eps = self._eps(x, int(t))
                x0 = (x - math.sqrt(1.0 - ab) * eps) / math.sqrt(ab)
                if clip_denoised is not None:
                    x0 = np.clip(x0, clip_denoised[0], clip_denoised[1])
                    eps = (x - math.sqrt(ab) * x0) / math.sqrt(1.0 - ab)
                sigma = eta * math.sqrt((1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev))
                direction = math.sqrt(max(1.0 - ab_prev - sigma**2, 0.0)) * eps
                x = math.sqrt(ab_prev) * x0 + direction
                if sigma > 0:
                    x = x + sigma * g.standard_normal(x.shape)
        finally:
            self._restore_mode(was)
        return x

    def _infer_dim(self) -> int:
        dim = getattr(self.model, "dim", None)
        if dim is None:
            raise ValueError("informe shape=... (o modelo não expõe .dim)")
        return int(dim)
