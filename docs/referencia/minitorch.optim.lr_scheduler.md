# `minitorch.optim.lr_scheduler` — Agendadores de taxa de aprendizado

Agendadores de taxa de aprendizado (estilo ``torch.optim.lr_scheduler``).

| Nome | Tipo | Descrição |
|---|---|---|
| [`LRScheduler`](#lrscheduler) | classe | Base: ``_lr_at(grupo, passo)`` calcula o lr de um grupo num passo. |
| [`StepLR`](#steplr) | classe | lr = base · γ^⌊passo / step_size⌋. |
| [`MultiStepLR`](#multisteplr) | classe | lr = base · γ^(nº de marcos já atingidos). |
| [`ExponentialLR`](#exponentiallr) | classe | lr = base · γ^passo. |
| [`ConstantLR`](#constantlr) | classe | lr = base · factor durante ``total_iters`` passos, depois base. |
| [`LinearLR`](#linearlr) | classe | Fator que vai de ``start_factor`` a ``end_factor`` em ``total_iters`` passos (warmup). |
| [`PolynomialLR`](#polynomiallr) | classe | lr = base · (1 - min(passo, total)/total)^power. |
| [`CosineAnnealingLR`](#cosineannealinglr) | classe | lr = η_min + (base - η_min)·(1 + cos(π·passo/T_max))/2 (Loshchilov & Hutter, 2017). |
| [`CosineAnnealingWarmRestarts`](#cosineannealingwarmrestarts) | classe | Cosseno com reinícios (SGDR): ciclos de ``T_0``, ``T_0·T_mult``, ``T_0·T_mult²``... |
| [`CyclicLR`](#cycliclr) | classe | Taxa cíclica (Smith, 2017) entre ``base_lr`` e ``max_lr``; chame ``step()`` por lote. |
| [`OneCycleLR`](#onecyclelr) | classe | Política 1cycle (Smith & Topin, 2018): sobe de ``max_lr/div_factor`` até ``max_lr`` e desce até ``max_lr/(div_factor·final_div_factor)``; chame ``step()`` por lote. |
| [`LambdaLR`](#lambdalr) | classe | lr = base · lr_lambda(passo); aceita uma função ou uma por grupo. |
| [`SequentialLR`](#sequentiallr) | classe | Usa ``schedulers[i]`` entre os marcos ``milestones[i-1]`` e ``milestones[i]`` (cada um contando passos a partir do próprio início), ex.: warmup + cosseno:: |
| [`ReduceLROnPlateau`](#reducelronplateau) | classe | Reduz o lr por ``factor`` quando a métrica para de melhorar por ``patience`` épocas. |

## Detalhes

### LRScheduler

```python
LRScheduler(optimizer: 'Optimizer') -> 'None'
```

Base: ``_lr_at(grupo, passo)`` calcula o lr de um grupo num passo.

### StepLR

```python
StepLR(optimizer: 'Optimizer', step_size: 'int', gamma: 'float' = 0.1) -> 'None'
```

lr = base · γ^⌊passo / step_size⌋.

### MultiStepLR

```python
MultiStepLR(optimizer: 'Optimizer', milestones: 'Iterable[int]', gamma: 'float' = 0.1) -> 'None'
```

lr = base · γ^(nº de marcos já atingidos).

### ExponentialLR

```python
ExponentialLR(optimizer: 'Optimizer', gamma: 'float') -> 'None'
```

lr = base · γ^passo.

### ConstantLR

```python
ConstantLR(optimizer: 'Optimizer', factor: 'float' = 0.3333333333333333, total_iters: 'int' = 5) -> 'None'
```

lr = base · factor durante ``total_iters`` passos, depois base.

### LinearLR

```python
LinearLR(optimizer: 'Optimizer', start_factor: 'float' = 0.3333333333333333, end_factor: 'float' = 1.0, total_iters: 'int' = 5) -> 'None'
```

Fator que vai de ``start_factor`` a ``end_factor`` em ``total_iters`` passos (warmup).

### PolynomialLR

```python
PolynomialLR(optimizer: 'Optimizer', total_iters: 'int' = 5, power: 'float' = 1.0) -> 'None'
```

lr = base · (1 - min(passo, total)/total)^power.

### CosineAnnealingLR

```python
CosineAnnealingLR(optimizer: 'Optimizer', T_max: 'int', eta_min: 'float' = 0.0) -> 'None'
```

lr = η_min + (base - η_min)·(1 + cos(π·passo/T_max))/2 (Loshchilov & Hutter, 2017).

### CosineAnnealingWarmRestarts

```python
CosineAnnealingWarmRestarts(optimizer: 'Optimizer', T_0: 'int', T_mult: 'int' = 1, eta_min: 'float' = 0.0) -> 'None'
```

Cosseno com reinícios (SGDR): ciclos de ``T_0``, ``T_0·T_mult``, ``T_0·T_mult²``...

### CyclicLR

```python
CyclicLR(optimizer: 'Optimizer', base_lr: 'FloatOrList', max_lr: 'FloatOrList', step_size_up: 'int' = 2000, step_size_down: 'int | None' = None, mode: 'str' = 'trian...)
```

Taxa cíclica (Smith, 2017) entre ``base_lr`` e ``max_lr``; chame ``step()`` por lote.

### OneCycleLR

```python
OneCycleLR(optimizer: 'Optimizer', max_lr: 'FloatOrList', total_steps: 'int', pct_start: 'float' = 0.3, anneal_strategy: 'str' = 'cos', div_factor: 'float' = 25.0, fin...)
```

Política 1cycle (Smith & Topin, 2018): sobe de ``max_lr/div_factor`` até ``max_lr`` e desce até ``max_lr/(div_factor·final_div_factor)``; chame ``step()`` por lote.

### LambdaLR

```python
LambdaLR(optimizer: 'Optimizer', lr_lambda: 'Union[Callable[[int], float], Sequence[Callable[[int], float]]]') -> 'None'
```

lr = base · lr_lambda(passo); aceita uma função ou uma por grupo.

### SequentialLR

```python
SequentialLR(optimizer: 'Optimizer', schedulers: 'Sequence[LRScheduler]', milestones: 'Sequence[int]') -> 'None'
```

Usa ``schedulers[i]`` entre os marcos ``milestones[i-1]`` e ``milestones[i]`` (cada um contando passos a partir do próprio início), ex.: warmup + cosseno::

### ReduceLROnPlateau

```python
ReduceLROnPlateau(optimizer: 'Optimizer', mode: 'str' = 'min', factor: 'float' = 0.1, patience: 'int' = 10, threshold: 'float' = 0.0001, cooldown: 'int' = 0, min_lr: 'FloatOr...)
```

Reduz o lr por ``factor`` quando a métrica para de melhorar por ``patience`` épocas.
