"""Redes neurais informadas por física (PINNs), SIREN e propagação analítica de jatos."""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

import numpy as np

from minitorch import functional as F
from minitorch.nn.container import ModuleList
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.optim.optimizer import Optimizer
from minitorch.tensor import Tensor, cat, get_default_dtype, get_rng

__all__ = [
    "Sine",
    "FourierFeatures",
    "SIREN",
    "PINNNet",
    "collocation_1d",
    "collocation_2d",
    "PINNSolver",
]


class Sine(Module):
    """Ativação senoidal ``sin(omega_0 * x)`` utilizada em arquiteturas SIREN."""

    def __init__(self, omega_0: float = 30.0) -> None:
        super().__init__()
        if isinstance(omega_0, bool) or not isinstance(omega_0, (int, float)) or omega_0 <= 0:
            raise ValueError("omega_0 deve ser um número positivo")
        self.omega_0 = float(omega_0)

    def forward(self, x: Tensor) -> Tensor:
        """Aplica ``sin(omega_0 * x)`` elemento a elemento."""
        return (x * self.omega_0).sin()


class FourierFeatures(Module):
    """Codificação posicional por Random Fourier Features ``[cos(2pi x B), sin(2pi x B)]``."""

    def __init__(
        self,
        in_features: int,
        num_frequencies: int = 16,
        scale: float = 1.0,
        trainable: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if isinstance(in_features, bool) or not isinstance(in_features, int) or in_features < 1:
            raise ValueError("in_features deve ser >= 1")
        if (
            isinstance(num_frequencies, bool)
            or not isinstance(num_frequencies, int)
            or num_frequencies < 1
        ):
            raise ValueError("num_frequencies deve ser >= 1")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale <= 0:
            raise ValueError("scale deve ser positivo")
        g = get_rng() if rng is None else rng
        dtype = get_default_dtype()
        mat = (g.standard_normal((in_features, num_frequencies)) * float(scale)).astype(dtype)
        self.trainable = bool(trainable)
        if self.trainable:
            self.B = Parameter(mat)
        else:
            self.register_buffer("B", mat)

    def forward(self, x: Tensor) -> Tensor:
        """Mapeia coordenadas ``(N, in_features)`` para ``(N, 2 * num_frequencies)``."""
        basis = self.B if self.trainable else Tensor(self.B, dtype=x.data.dtype)
        proj = (x @ basis) * (2.0 * math.pi)
        return cat([proj.cos(), proj.sin()], axis=-1)


class SIREN(Module):
    """MLP suave (``sine`` ou ``tanh``) com derivadas analíticas diferenciáveis ``forward_jet``."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        hidden_layers: int = 2,
        out_features: int = 1,
        first_omega_0: float = 1.0,
        hidden_omega_0: float = 1.0,
        activation: str = "sine",
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        for name, val in (
            ("in_features", in_features),
            ("hidden_features", hidden_features),
            ("out_features", out_features),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} deve ser um inteiro >= 1")
        if (
            isinstance(hidden_layers, bool)
            or not isinstance(hidden_layers, int)
            or hidden_layers < 1
        ):
            raise ValueError("hidden_layers deve ser um inteiro >= 1")
        if activation not in ("sine", "tanh"):
            raise ValueError(f"ativação inválida: {activation!r}; use 'sine' ou 'tanh'")
        if first_omega_0 <= 0 or hidden_omega_0 <= 0:
            raise ValueError("first_omega_0 e hidden_omega_0 devem ser positivos")

        g = get_rng() if rng is None else rng
        dtype = get_default_dtype()
        self.in_features = in_features
        self.out_features = out_features
        self.first_omega_0 = float(first_omega_0)
        self.hidden_omega_0 = float(hidden_omega_0)
        self.activation = activation

        dims = [in_features] + [hidden_features] * hidden_layers + [out_features]
        layers: List[Linear] = []
        for idx in range(len(dims) - 1):
            lin = Linear(dims[idx], dims[idx + 1], rng=g)
            if activation == "sine":
                if idx == 0:
                    bound = 1.0 / dims[idx]
                elif idx < len(dims) - 2:
                    bound = math.sqrt(6.0 / dims[idx]) / self.hidden_omega_0
                else:
                    bound = math.sqrt(6.0 / dims[idx]) / max(self.hidden_omega_0, 1.0)
                lin.weight.data = g.uniform(-bound, bound, size=lin.weight.shape).astype(dtype)
                if lin.bias is not None:
                    lin.bias.data = np.zeros(lin.bias.shape, dtype=dtype)
            layers.append(lin)
        self.layers = ModuleList(layers)

    def _act_jet(
        self, z: Tensor, j_z: Tensor, h2_z: Tensor, omega: float
    ) -> Tuple[Tensor, Tensor, Tensor]:
        if self.activation == "sine":
            wz = z * omega
            a = wz.sin()
            d1 = wz.cos() * omega
            d2 = a * (-(omega * omega))
        else:
            a = z.tanh()
            d1 = 1.0 - a * a
            d2 = a * d1 * (-2.0)
        d1_exp = d1.unsqueeze(1)
        d2_exp = d2.unsqueeze(1)
        j_a = j_z * d1_exp
        h2_a = h2_z * d1_exp + (j_z * j_z) * d2_exp
        return a, j_a, h2_a

    def forward(self, x: Tensor) -> Tensor:
        """Avalia ``u(x)`` para coordenadas ``(N, in_features)``."""
        h = x
        for idx, layer in enumerate(self.layers[:-1]):
            z = layer(h)
            if self.activation == "sine":
                omega = self.first_omega_0 if idx == 0 else self.hidden_omega_0
                h = (z * omega).sin()
            else:
                h = z.tanh()
        return self.layers[-1](h)

    def forward_jet(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Propaga analiticamente ``(u, du_dx, d2u_dx2)`` mantendo o grafo nos pesos da rede.

        Para entrada ``(N, D)`` e saída ``(N, O)`` retorna:
        - ``u``: ``(N, O)``
        - ``du_dx``: ``(N, D, O)`` com ``du_dx[:, i, m] = du_m / dx_i``
        - ``d2u_dx2``: ``(N, D, O)`` com ``d2u_dx2[:, i, m] = d^2 u_m / dx_i^2``
        """
        if not isinstance(x, Tensor):
            x = Tensor(x)
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(f"esperado shape (N, {self.in_features}); recebeu {x.shape}")
        n_pts = x.shape[0]
        dtype = x.data.dtype
        eye = np.broadcast_to(
            np.eye(self.in_features, dtype=dtype)[None, :, :],
            (n_pts, self.in_features, self.in_features),
        ).copy()
        j = Tensor(eye, dtype=dtype)
        h2 = Tensor(np.zeros_like(eye), dtype=dtype)
        h = x
        for idx, layer in enumerate(self.layers[:-1]):
            w_t = layer.weight.transpose()
            z = layer(h)
            j_z = j @ w_t
            h2_z = h2 @ w_t
            omega = self.first_omega_0 if idx == 0 else self.hidden_omega_0
            h, j, h2 = self._act_jet(z, j_z, h2_z, omega)
        last = self.layers[-1]
        w_t = last.weight.transpose()
        u = last(h)
        du_dx = j @ w_t
        d2u_dx2 = h2 @ w_t
        return u, du_dx, d2u_dx2

    def laplacian(self, x: Tensor) -> Tensor:
        """Calcula o laplaciano ``sum_i d^2 u / dx_i^2`` de shape ``(N, out_features)``."""
        _, _, d2 = self.forward_jet(x)
        return d2.sum(axis=1)


class PINNNet(SIREN):
    """MLP com ativação ``tanh`` e propagação analítica ``forward_jet`` para EDPs."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int = 32,
        hidden_layers: int = 2,
        out_features: int = 1,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__(
            in_features=in_features,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            out_features=out_features,
            activation="tanh",
            rng=rng,
        )


def collocation_1d(
    n_points: int,
    low: float = 0.0,
    high: float = 1.0,
    method: str = "uniform",
    rng: Optional[np.random.Generator] = None,
) -> Tensor:
    """Gera pontos de colocação 1D de shape ``(n_points, 1)`` em ``[low, high]``."""
    if isinstance(n_points, bool) or not isinstance(n_points, int) or n_points < 2:
        raise ValueError("n_points deve ser um inteiro >= 2")
    if high <= low:
        raise ValueError("high deve ser maior que low")
    dtype = get_default_dtype()
    if method == "uniform":
        pts = np.linspace(low, high, n_points, dtype=dtype).reshape(-1, 1)
    elif method == "random":
        g = get_rng() if rng is None else rng
        pts = g.uniform(low, high, size=(n_points, 1)).astype(dtype)
    else:
        raise ValueError(f"método inválido: {method!r}; use 'uniform' ou 'random'")
    return Tensor(pts, dtype=dtype)


def collocation_2d(
    nx: int,
    ny: int,
    bounds: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0)),
) -> Tuple[Tensor, Tensor]:
    """Retorna ``(interior, fronteira)`` em grade 2D sobre o retângulo ``bounds``."""
    if nx < 3 or ny < 3:
        raise ValueError("nx e ny devem ser >= 3 para separar interior e fronteira")
    (x0, x1), (y0, y1) = bounds
    dtype = get_default_dtype()
    xs = np.linspace(x0, x1, nx, dtype=dtype)
    ys = np.linspace(y0, y1, ny, dtype=dtype)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    is_boundary = (
        np.isclose(pts[:, 0], x0)
        | np.isclose(pts[:, 0], x1)
        | np.isclose(pts[:, 1], y0)
        | np.isclose(pts[:, 1], y1)
    )
    return Tensor(pts[~is_boundary], dtype=dtype), Tensor(pts[is_boundary], dtype=dtype)


class PINNSolver:
    """Treinador simples para EDPs combinando resíduo físico e condições de contorno."""

    def __init__(self, model: SIREN, optimizer: Optimizer, bc_weight: float = 10.0) -> None:
        if bc_weight < 0 or not math.isfinite(bc_weight):
            raise ValueError("bc_weight deve ser finito e >= 0")
        self.model = model
        self.optimizer = optimizer
        self.bc_weight = float(bc_weight)

    def solve(
        self,
        residual_fn: Callable[[SIREN, Tensor], Tensor],
        x_colloc: Tensor,
        x_bc: Tensor,
        u_bc: Tensor,
        steps: int = 200,
    ) -> List[float]:
        """Minimiza ``MSE(residual) + bc_weight * MSE(u(x_bc) - u_bc)`` por ``steps`` passos."""
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps deve ser >= 1")
        if not isinstance(u_bc, Tensor):
            u_bc = Tensor(u_bc, dtype=x_bc.data.dtype)
        history: List[float] = []
        for _ in range(steps):
            self.optimizer.zero_grad()
            res = residual_fn(self.model, x_colloc)
            pde_loss = (res * res).mean()
            bc_loss = F.mse_loss(self.model(x_bc), u_bc)
            loss = pde_loss + bc_loss * self.bc_weight
            loss.backward()
            self.optimizer.step()
            history.append(float(loss.item()))
        return history
