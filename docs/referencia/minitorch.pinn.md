# `minitorch.pinn` — Redes informadas por física (SIREN, PINNNet e jatos)

Redes neurais informadas por física (PINNs), SIREN e propagação analítica de jatos.

| Nome | Tipo | Descrição |
|---|---|---|
| [`Sine`](#sine) | classe | Ativação senoidal ``sin(omega_0 * x)`` utilizada em arquiteturas SIREN. |
| [`FourierFeatures`](#fourierfeatures) | classe | Codificação posicional por Random Fourier Features ``[cos(2pi x B), sin(2pi x B)]``. |
| [`SIREN`](#siren) | classe | MLP suave (``sine`` ou ``tanh``) com derivadas analíticas diferenciáveis ``forward_jet``. |
| [`PINNNet`](#pinnnet) | classe | MLP com ativação ``tanh`` e propagação analítica ``forward_jet`` para EDPs. |
| [`collocation_1d`](#collocation_1d) | função | Gera pontos de colocação 1D de shape ``(n_points, 1)`` em ``[low, high]``. |
| [`collocation_2d`](#collocation_2d) | função | Retorna ``(interior, fronteira)`` em grade 2D sobre o retângulo ``bounds``. |
| [`PINNSolver`](#pinnsolver) | classe | Treinador simples para EDPs combinando resíduo físico e condições de contorno. |

## Detalhes

### Sine

```python
Sine(omega_0: float = 30.0)
```

Ativação senoidal ``sin(omega_0 * x)`` utilizada em arquiteturas SIREN.

### FourierFeatures

```python
FourierFeatures(in_features: int, num_frequencies: int = 16, scale: float = 1.0, trainable: bool = False, rng: Optional[np.random.Generator] = None)
```

Codificação posicional por Random Fourier Features ``[cos(2pi x B), sin(2pi x B)]``.

### SIREN

```python
SIREN(in_features: int, hidden_features: int, hidden_layers: int = 2, out_features: int = 1, first_omega_0: float = 1.0, hidden_omega_0: float = 1.0, activation: ...)
```

MLP suave (``sine`` ou ``tanh``) com derivadas analíticas diferenciáveis ``forward_jet``.

### PINNNet

```python
PINNNet(in_features: int, hidden_features: int = 32, hidden_layers: int = 2, out_features: int = 1, rng: Optional[np.random.Generator] = None)
```

MLP com ativação ``tanh`` e propagação analítica ``forward_jet`` para EDPs.

### collocation_1d

```python
collocation_1d(n_points: int, low: float = 0.0, high: float = 1.0, method: str = 'uniform', rng: Optional[np.random.Generator] = None) -> Tensor
```

Gera pontos de colocação 1D de shape ``(n_points, 1)`` em ``[low, high]``.

### collocation_2d

```python
collocation_2d(nx: int, ny: int, bounds: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 1.0), (0.0, 1.0))) -> Tuple[Tensor, Tensor]
```

Retorna ``(interior, fronteira)`` em grade 2D sobre o retângulo ``bounds``.

### PINNSolver

```python
PINNSolver(model: SIREN, optimizer: Optimizer, bc_weight: float = 10.0)
```

Treinador simples para EDPs combinando resíduo físico e condições de contorno.
