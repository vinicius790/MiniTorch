"""ODEs neurais diferenciáveis e Conditional Flow Matching (Rectified Flow) sobre NumPy."""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from minitorch import functional as F
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.tensor import Tensor, cat, get_default_dtype, get_rng, no_grad

__all__ = [
    "odeint",
    "odeint_trajectory",
    "NeuralODEBlock",
    "VelocityMLP",
    "ConditionalFlowMatching",
]


def _validate_method(method: str) -> str:
    if method not in ("euler", "midpoint", "rk4"):
        raise ValueError(f"método ODE inválido: {method!r}; use 'euler', 'midpoint' ou 'rk4'")
    return method


def _step_ode(
    func: Callable[[Tensor, Tensor], Tensor],
    y: Tensor,
    t0: float,
    dt: float,
    method: str,
) -> Tensor:
    dtype = y.data.dtype
    t_start = Tensor(np.array(t0, dtype=dtype))
    if method == "euler":
        return y + func(t_start, y) * dt
    if method == "midpoint":
        k1 = func(t_start, y)
        t_mid = Tensor(np.array(t0 + 0.5 * dt, dtype=dtype))
        k2 = func(t_mid, y + k1 * (0.5 * dt))
        return y + k2 * dt
    # rk4
    k1 = func(t_start, y)
    t_mid = Tensor(np.array(t0 + 0.5 * dt, dtype=dtype))
    k2 = func(t_mid, y + k1 * (0.5 * dt))
    k3 = func(t_mid, y + k2 * (0.5 * dt))
    t_end = Tensor(np.array(t0 + dt, dtype=dtype))
    k4 = func(t_end, y + k3 * dt)
    return y + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0)


def odeint_trajectory(
    func: Callable[[Tensor, Tensor], Tensor],
    y0: Tensor,
    t_grid: Sequence[float],
    method: str = "rk4",
) -> Tensor:
    """Integra ``dy/dt = func(t, y)`` em ``t_grid``, devolvendo ``(T, *y0.shape)``."""
    _validate_method(method)
    if not isinstance(y0, Tensor):
        y0 = Tensor(y0)
    grid = [float(t) for t in t_grid]
    if len(grid) < 2:
        raise ValueError("t_grid precisa de pelo menos 2 instantes")
    if not all(math.isfinite(t) for t in grid):
        raise ValueError("t_grid deve conter apenas valores finitos")
    states: List[Tensor] = [y0]
    y = y0
    for i in range(len(grid) - 1):
        dt = grid[i + 1] - grid[i]
        y = _step_ode(func, y, grid[i], dt, method)
        states.append(y)
    from minitorch.tensor import stack

    return stack(states, axis=0)


def odeint(
    func: Callable[[Tensor, Tensor], Tensor],
    y0: Tensor,
    t_span: Sequence[float] = (0.0, 1.0),
    steps: int = 16,
    method: str = "rk4",
) -> Tensor:
    """Integra ``dy/dt = func(t, y)`` de ``t_span[0]`` até ``t_span[1]`` de forma diferenciável."""
    _validate_method(method)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps deve ser um inteiro >= 1")
    if len(t_span) != 2:
        raise ValueError("t_span deve conter exatamente (t0, t1)")
    t0, t1 = float(t_span[0]), float(t_span[1])
    if not (math.isfinite(t0) and math.isfinite(t1)):
        raise ValueError("t_span deve conter valores finitos")
    if not isinstance(y0, Tensor):
        y0 = Tensor(y0)
    dt = (t1 - t0) / steps
    y = y0
    for i in range(steps):
        y = _step_ode(func, y, t0 + i * dt, dt, method)
    return y


class NeuralODEBlock(Module):
    """Bloco residual contínuo em profundidade integrando um campo vetorial ``func``."""

    def __init__(
        self,
        func: Module,
        t_span: Tuple[float, float] = (0.0, 1.0),
        steps: int = 8,
        method: str = "rk4",
        autonomous: bool = False,
    ) -> None:
        super().__init__()
        _validate_method(method)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps deve ser um inteiro >= 1")
        self.func = func
        self.t_span = (float(t_span[0]), float(t_span[1]))
        self.steps = steps
        self.method = method
        self.autonomous = bool(autonomous)

    def forward(self, x: Tensor) -> Tensor:
        """Evolui o estado ``x`` pelo campo vetorial ao longo de ``t_span``."""
        if self.autonomous:
            return odeint(lambda _t, y: self.func(y), x, self.t_span, self.steps, self.method)
        return odeint(self.func, x, self.t_span, self.steps, self.method)


class VelocityMLP(Module):
    """MLP condicionado no tempo ``t in [0, 1]`` para prever velocidade ``v_theta(x, t)``."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int = 64,
        depth: int = 3,
        time_freqs: int = 4,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError("dim deve ser um inteiro >= 1")
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError("hidden_dim deve ser um inteiro >= 1")
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 2:
            raise ValueError("depth deve ser um inteiro >= 2")
        if isinstance(time_freqs, bool) or not isinstance(time_freqs, int) or time_freqs < 1:
            raise ValueError("time_freqs deve ser um inteiro >= 1")
        g = get_rng() if rng is None else rng
        self.dim = dim
        self.time_freqs = time_freqs
        freqs = np.array([2.0**i * math.pi for i in range(time_freqs)], dtype=get_default_dtype())
        self.register_buffer("freqs", freqs)
        in_dim = dim + 1 + 2 * time_freqs
        layers: List[Linear] = [Linear(in_dim, hidden_dim, rng=g)]
        for _ in range(depth - 2):
            layers.append(Linear(hidden_dim, hidden_dim, rng=g))
        layers.append(Linear(hidden_dim, dim, rng=g))
        from minitorch.nn.container import ModuleList

        self.layers = ModuleList(layers)

    def _encode_time(
        self, t: Union[Tensor, float, np.ndarray], batch: int, dtype: np.dtype
    ) -> Tensor:
        if isinstance(t, Tensor):
            arr = t.data
        else:
            arr = np.asarray(t, dtype=dtype)
        arr = np.asarray(arr, dtype=dtype)
        if arr.ndim == 0:
            t_col = np.full((batch, 1), float(arr.item()), dtype=dtype)
        elif arr.ndim == 1:
            if arr.shape[0] == 1:
                t_col = np.full((batch, 1), float(arr[0]), dtype=dtype)
            elif arr.shape[0] == batch:
                t_col = arr.reshape(batch, 1)
            else:
                raise ValueError(f"tempo com tamanho {arr.shape[0]} incompatível com lote {batch}")
        elif arr.ndim == 2 and arr.shape == (batch, 1):
            t_col = arr
        else:
            raise ValueError(f"shape inválido para t: {arr.shape}")
        angles = t_col * self.freqs.astype(dtype)[None, :]
        feats = np.concatenate([t_col, np.sin(angles), np.cos(angles)], axis=1)
        return Tensor(feats, dtype=dtype)

    def forward(self, x: Tensor, t: Union[Tensor, float, np.ndarray]) -> Tensor:
        """Retorna a velocidade prevista ``(N, dim)`` no ponto ``x`` e instante ``t``."""
        t_feat = self._encode_time(t, x.shape[0], x.data.dtype)
        h = cat([x, t_feat], axis=1)
        for layer in self.layers[:-1]:
            h = F.silu(layer(h))
        return self.layers[-1](h)


class ConditionalFlowMatching:
    """Optimal-Transport Conditional Flow Matching / Rectified Flow sobre caminho linear."""

    def __init__(self, sigma_min: float = 0.0) -> None:
        if isinstance(sigma_min, bool) or not isinstance(sigma_min, (int, float)):
            raise TypeError("sigma_min deve ser numérico")
        if not math.isfinite(sigma_min) or sigma_min < 0.0 or sigma_min >= 1.0:
            raise ValueError("sigma_min deve estar em [0, 1)")
        self.sigma_min = float(sigma_min)

    def interpolate_path(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tuple[Tensor, Tensor]:
        """Calcula o estado interpolado ``x_t`` e o campo alvo ``u_t`` no instante ``t``."""
        if not isinstance(x0, Tensor):
            x0 = Tensor(x0)
        if not isinstance(x1, Tensor):
            x1 = Tensor(x1)
        if not isinstance(t, Tensor):
            t = Tensor(t, dtype=x1.data.dtype)
        t_view = t
        while t_view.ndim < x1.ndim:
            t_view = t_view.unsqueeze(-1)
        scale = 1.0 - self.sigma_min
        x_t = x0 * (1.0 - scale * t_view) + x1 * t_view
        u_t = x1 - x0 * scale
        return x_t, u_t

    def loss(
        self,
        model: Callable[[Tensor, Tensor], Tensor],
        x1: Tensor,
        x0: Optional[Tensor] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Tensor:
        """Perda MSE entre ``model(x_t, t)`` e a velocidade condicional ``u_t``."""
        if not isinstance(x1, Tensor):
            x1 = Tensor(x1)
        g = get_rng() if rng is None else rng
        dtype = x1.data.dtype
        batch = x1.shape[0]
        if x0 is None:
            x0 = Tensor(g.standard_normal(x1.shape).astype(dtype), dtype=dtype)
        elif not isinstance(x0, Tensor):
            x0 = Tensor(x0, dtype=dtype)
        t = Tensor(g.uniform(0.0, 1.0, size=(batch,)).astype(dtype), dtype=dtype)
        x_t, u_t = self.interpolate_path(x0, x1, t)
        pred = model(x_t, t)
        return F.mse_loss(pred, u_t)

    def sample(
        self,
        model: Callable[[Tensor, Tensor], Tensor],
        shape: Tuple[int, ...],
        steps: int = 20,
        method: str = "midpoint",
        rng: Optional[np.random.Generator] = None,
        return_trajectory: bool = False,
    ) -> Tensor:
        """Gera amostras integrando ``dx/dt = model(x, t)`` de ``t=0`` a ``t=1``."""
        _validate_method(method)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps deve ser um inteiro >= 1")
        g = get_rng() if rng is None else rng
        dtype = get_default_dtype()
        x0 = Tensor(g.standard_normal(shape).astype(dtype), dtype=dtype)
        with no_grad():
            if return_trajectory:
                grid = np.linspace(0.0, 1.0, steps + 1).tolist()
                return odeint_trajectory(lambda t, y: model(y, t), x0, grid, method=method)
            return odeint(lambda t, y: model(y, t), x0, (0.0, 1.0), steps=steps, method=method)

    def encode(
        self,
        model: Callable[[Tensor, Tensor], Tensor],
        x1: Tensor,
        steps: int = 20,
        method: str = "midpoint",
    ) -> Tensor:
        """Inverte dados ``x1`` para o espaço latente integrando de ``t=1`` para ``t=0``."""
        _validate_method(method)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps deve ser um inteiro >= 1")
        if not isinstance(x1, Tensor):
            x1 = Tensor(x1)
        with no_grad():
            return odeint(lambda t, y: model(y, t), x1, (1.0, 0.0), steps=steps, method=method)
