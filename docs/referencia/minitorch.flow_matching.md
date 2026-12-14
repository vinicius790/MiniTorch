# `minitorch.flow_matching` — ODEs neurais e Conditional Flow Matching

ODEs neurais diferenciáveis e Conditional Flow Matching (Rectified Flow) sobre NumPy.

| Nome | Tipo | Descrição |
|---|---|---|
| [`odeint`](#odeint) | função | Integra ``dy/dt = func(t, y)`` de ``t_span[0]`` até ``t_span[1]`` de forma diferenciável. |
| [`odeint_trajectory`](#odeint_trajectory) | função | Integra ``dy/dt = func(t, y)`` em ``t_grid``, devolvendo ``(T, *y0.shape)``. |
| [`NeuralODEBlock`](#neuralodeblock) | classe | Bloco residual contínuo em profundidade integrando um campo vetorial ``func``. |
| [`VelocityMLP`](#velocitymlp) | classe | MLP condicionado no tempo ``t in [0, 1]`` para prever velocidade ``v_theta(x, t)``. |
| [`ConditionalFlowMatching`](#conditionalflowmatching) | classe | Optimal-Transport Conditional Flow Matching / Rectified Flow sobre caminho linear. |

## Detalhes

### odeint

```python
odeint(func: Callable[[Tensor, Tensor], Tensor], y0: Tensor, t_span: Sequence[float] = (0.0, 1.0), steps: int = 16, method: str = 'rk4') -> Tensor
```

Integra ``dy/dt = func(t, y)`` de ``t_span[0]`` até ``t_span[1]`` de forma diferenciável.

### odeint_trajectory

```python
odeint_trajectory(func: Callable[[Tensor, Tensor], Tensor], y0: Tensor, t_grid: Sequence[float], method: str = 'rk4') -> Tensor
```

Integra ``dy/dt = func(t, y)`` em ``t_grid``, devolvendo ``(T, *y0.shape)``.

### NeuralODEBlock

```python
NeuralODEBlock(func: Module, t_span: Tuple[float, float] = (0.0, 1.0), steps: int = 8, method: str = 'rk4', autonomous: bool = False)
```

Bloco residual contínuo em profundidade integrando um campo vetorial ``func``.

### VelocityMLP

```python
VelocityMLP(dim: int, hidden_dim: int = 64, depth: int = 3, time_freqs: int = 4, rng: Optional[np.random.Generator] = None)
```

MLP condicionado no tempo ``t in [0, 1]`` para prever velocidade ``v_theta(x, t)``.

### ConditionalFlowMatching

```python
ConditionalFlowMatching(sigma_min: float = 0.0)
```

Optimal-Transport Conditional Flow Matching / Rectified Flow sobre caminho linear.
