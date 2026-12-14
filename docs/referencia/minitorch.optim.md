# `minitorch.optim` — Otimizadores

Otimizadores (estilo ``torch.optim``) e agendadores de taxa de aprendizado.

| Nome | Tipo | Descrição |
|---|---|---|
| [`Optimizer`](#optimizer) | classe | Base dos otimizadores. |
| [`SGD`](#sgd) | classe | SGD com momentum opcional, dampening, Nesterov e weight decay (L2). |
| [`Adam`](#adam) | classe | Adam clássico com correção de viés; ``weight_decay`` é L2 acoplado ao gradiente. |
| [`AdamW`](#adamw) | classe | Adam com weight decay **desacoplado**: θ ← θ·(1 - lr·λ) antes do passo do Adam. |
| [`Adamax`](#adamax) | classe | Variante do Adam com norma infinito: u ← max(β2·u, \|g\| + ε); θ ← θ - lr/(1-β1ᵗ)·m/u. |
| [`NAdam`](#nadam) | classe | Adam com momento de Nesterov e *momentum decay* (mesma fórmula do PyTorch). |
| [`RAdam`](#radam) | classe | Rectified Adam: usa SGD com momento enquanto a variância de v̂ é instável (ρₜ <= 5) e Adam retificado depois (mesma fórmula do PyTorch). |
| [`RMSprop`](#rmsprop) | classe | :: |
| [`Adadelta`](#adadelta) | classe | :: |
| [`Adagrad`](#adagrad) | classe | :: |
| [`Adafactor`](#adafactor) | classe | Otimizador adaptativo com custo de memória sublinear para parâmetros matriciais. |
| [`Lion`](#lion) | classe | EvoLved Sign Momentum (descoberto por busca simbólica):: |
| [`Rprop`](#rprop) | classe | Rprop (variante "Rprop−" do PyTorch: após troca de sinal o peso não se move). |
| [`LBFGS`](#lbfgs) | classe | L-BFGS (um único grupo de parâmetros). |
| [`SAM`](#sam) | classe | Sharpness-Aware Minimization (Foret et al., 2021). |
| [`Lookahead`](#lookahead) | classe | Lookahead (Zhang et al., 2019): "k passos para frente, 1 para trás". |
| `lr_scheduler` | módulo | Agendadores de taxa de aprendizado (estilo ``torch.optim.lr_scheduler``). |
| `modern` | módulo | Otimizadores modernos: SignSGD, Sophia-G e Muon (apenas NumPy). |
| `swa_utils` | módulo | Médias de pesos: SWA (Izmailov et al., 2018) e EMA. |

## Detalhes

### Optimizer

```python
Optimizer(params: 'ParamsLike', defaults: 'Dict[str, Any]') -> 'None'
```

Base dos otimizadores.

### SGD

```python
SGD(params: 'ParamsLike', lr: 'float' = 0.01, momentum: 'float' = 0.0, dampening: 'float' = 0.0, weight_decay: 'float' = 0.0, nesterov: 'bool' = False) -> 'None'
```

SGD com momentum opcional, dampening, Nesterov e weight decay (L2).

### Adam

```python
Adam(params: 'ParamsLike', lr: 'float' = 0.001, betas: 'Tuple[float, float]' = (0.9, 0.999), eps: 'float' = 1e-08, weight_decay: 'float' = 0.0, amsgrad: 'bool' =...)
```

Adam clássico com correção de viés; ``weight_decay`` é L2 acoplado ao gradiente.

### AdamW

```python
AdamW(params: 'ParamsLike', lr: 'float' = 0.001, betas: 'Tuple[float, float]' = (0.9, 0.999), eps: 'float' = 1e-08, weight_decay: 'float' = 0.01, amsgrad: 'bool' ...)
```

Adam com weight decay **desacoplado**: θ ← θ·(1 - lr·λ) antes do passo do Adam.

### Adamax

```python
Adamax(params: 'ParamsLike', lr: 'float' = 0.002, betas: 'Tuple[float, float]' = (0.9, 0.999), eps: 'float' = 1e-08, weight_decay: 'float' = 0.0) -> 'None'
```

Variante do Adam com norma infinito: u ← max(β2·u, |g| + ε); θ ← θ - lr/(1-β1ᵗ)·m/u.

### NAdam

```python
NAdam(params: 'ParamsLike', lr: 'float' = 0.002, betas: 'Tuple[float, float]' = (0.9, 0.999), eps: 'float' = 1e-08, weight_decay: 'float' = 0.0, momentum_decay: '...)
```

Adam com momento de Nesterov e *momentum decay* (mesma fórmula do PyTorch).

### RAdam

```python
RAdam(params: 'ParamsLike', lr: 'float' = 0.001, betas: 'Tuple[float, float]' = (0.9, 0.999), eps: 'float' = 1e-08, weight_decay: 'float' = 0.0) -> 'None'
```

Rectified Adam: usa SGD com momento enquanto a variância de v̂ é instável (ρₜ <= 5) e Adam retificado depois (mesma fórmula do PyTorch).

### RMSprop

```python
RMSprop(params: 'ParamsLike', lr: 'float' = 0.01, alpha: 'float' = 0.99, eps: 'float' = 1e-08, weight_decay: 'float' = 0.0, momentum: 'float' = 0.0, centered: 'bool...)
```

::

### Adadelta

```python
Adadelta(params: 'ParamsLike', lr: 'float' = 1.0, rho: 'float' = 0.9, eps: 'float' = 1e-06, weight_decay: 'float' = 0.0) -> 'None'
```

::

### Adagrad

```python
Adagrad(params: 'ParamsLike', lr: 'float' = 0.01, lr_decay: 'float' = 0.0, weight_decay: 'float' = 0.0, initial_accumulator_value: 'float' = 0.0, eps: 'float' = 1e-...)
```

::

### Adafactor

```python
Adafactor(params: 'ParamsLike', lr: 'float' = 0.01, eps: 'Tuple[float, float]' = (1e-30, 0.001), clip_threshold: 'float' = 1.0, decay_rate: 'float' = -0.8, beta1: 'Op...)
```

Otimizador adaptativo com custo de memória sublinear para parâmetros matriciais.

### Lion

```python
Lion(params: 'ParamsLike', lr: 'float' = 0.0001, betas: 'Tuple[float, float]' = (0.9, 0.99), weight_decay: 'float' = 0.0) -> 'None'
```

EvoLved Sign Momentum (descoberto por busca simbólica)::

### Rprop

```python
Rprop(params: 'ParamsLike', lr: 'float' = 0.01, etas: 'Tuple[float, float]' = (0.5, 1.2), step_sizes: 'Tuple[float, float]' = (1e-06, 50.0)) -> 'None'
```

Rprop (variante "Rprop−" do PyTorch: após troca de sinal o peso não se move).

### LBFGS

```python
LBFGS(params: 'ParamsLike', lr: 'float' = 1.0, max_iter: 'int' = 20, max_eval: 'Optional[int]' = None, tolerance_grad: 'float' = 1e-07, tolerance_change: 'float' ...)
```

L-BFGS (um único grupo de parâmetros).

### SAM

```python
SAM(params: 'ParamsLike', base_optimizer: 'Type[Optimizer]', rho: 'float' = 0.05, adaptive: 'bool' = False, **kwargs: 'Any') -> 'None'
```

Sharpness-Aware Minimization (Foret et al., 2021).

### Lookahead

```python
Lookahead(base_optimizer: 'Optimizer', k: 'int' = 5, alpha: 'float' = 0.5) -> 'None'
```

Lookahead (Zhang et al., 2019): "k passos para frente, 1 para trás".
