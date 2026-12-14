# `minitorch.optim.swa_utils` — SWA e EMA

Médias de pesos: SWA (Izmailov et al., 2018) e EMA.

| Nome | Tipo | Descrição |
|---|---|---|
| [`AveragedModel`](#averagedmodel) | classe | Cópia do modelo com pesos médios. |
| [`SWALR`](#swalr) | classe | Anela o lr de cada grupo até ``swa_lr`` em ``anneal_epochs`` passos (``"cos"`` ou ``"linear"``) e o mantém constante depois. |
| [`update_bn`](#update_bn) | função | Recalcula as estatísticas de todos os BatchNorm com uma passada pelos dados. |
| [`get_ema_avg_fn`](#get_ema_avg_fn) | função | Média móvel exponencial: ``decay·avg + (1 - decay)·novo``. |
| [`get_swa_avg_fn`](#get_swa_avg_fn) | função | Média aritmética incremental: ``avg + (novo - avg)/(n + 1)``. |

## Detalhes

### AveragedModel

```python
AveragedModel(model: 'Module', avg_fn: 'Optional[AvgFn]' = None, decay: 'Optional[float]' = None, use_buffers: 'bool' = False) -> 'None'
```

Cópia do modelo com pesos médios.

### SWALR

```python
SWALR(optimizer: 'Optimizer', swa_lr: 'Any', anneal_epochs: 'int' = 10, anneal_strategy: 'str' = 'cos') -> 'None'
```

Anela o lr de cada grupo até ``swa_lr`` em ``anneal_epochs`` passos (``"cos"`` ou ``"linear"``) e o mantém constante depois.

### update_bn

```python
update_bn(loader: 'Iterable[Any]', model: 'Module') -> 'None'
```

Recalcula as estatísticas de todos os BatchNorm com uma passada pelos dados.

### get_ema_avg_fn

```python
get_ema_avg_fn(decay: 'float' = 0.999) -> 'AvgFn'
```

Média móvel exponencial: ``decay·avg + (1 - decay)·novo``.

### get_swa_avg_fn

```python
get_swa_avg_fn() -> 'AvgFn'
```

Média aritmética incremental: ``avg + (novo - avg)/(n + 1)``.
