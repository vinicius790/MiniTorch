# `minitorch.optim.modern` — Otimizadores modernos (Muon, Sophia, SignSGD)

Otimizadores modernos: SignSGD, Sophia-G e Muon (apenas NumPy).

| Nome | Tipo | Descrição |
|---|---|---|
| [`SignSGD`](#signsgd) | classe | SignSGD com momentum: ``θ ← θ - lr·sign(m)``. |
| [`SophiaG`](#sophiag) | classe | Sophia-G com hessiana diagonal estimada por EMA de ``grad²``. |
| [`Muon`](#muon) | classe | Muon: momentum + ortogonalização Newton-Schulz para parâmetros 2D. |
| [`newton_schulz_orthogonalize`](#newton_schulz_orthogonalize) | função | Aproxima a ortogonalização de ``g`` por iteração quíntica de Newton-Schulz. |

## Detalhes

### SignSGD

```python
SignSGD(params: 'ParamsLike', lr: 'float' = 0.001, momentum: 'float' = 0.9, weight_decay: 'float' = 0.0) -> 'None'
```

SignSGD com momentum: ``θ ← θ - lr·sign(m)``.

### SophiaG

```python
SophiaG(params: 'ParamsLike', lr: 'float' = 0.0001, betas=(0.965, 0.99), rho: 'float' = 0.04, weight_decay: 'float' = 0.0, eps: 'float' = 1e-12) -> 'None'
```

Sophia-G com hessiana diagonal estimada por EMA de ``grad²``.

### Muon

```python
Muon(params: 'ParamsLike', lr: 'float' = 0.02, momentum: 'float' = 0.95, ns_steps: 'int' = 5, weight_decay: 'float' = 0.0) -> 'None'
```

Muon: momentum + ortogonalização Newton-Schulz para parâmetros 2D.

### newton_schulz_orthogonalize

```python
newton_schulz_orthogonalize(g: 'np.ndarray', steps: 'int' = 5) -> 'np.ndarray'
```

Aproxima a ortogonalização de ``g`` por iteração quíntica de Newton-Schulz.
