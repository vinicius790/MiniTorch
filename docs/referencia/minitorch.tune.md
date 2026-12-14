# `minitorch.tune` — Busca de hiperparâmetros

Busca de hiperparâmetros: grade, aleatória e *successive halving*.

| Nome | Tipo | Descrição |
|---|---|---|
| [`Choice`](#choice) | classe | Escolha uniforme entre opções (também usada na grade). |
| [`Uniform`](#uniform) | classe | Uniforme contínua em [low, high). |
| [`LogUniform`](#loguniform) | classe | Uniforme na escala log (ideal para lr, weight decay...). |
| [`IntUniform`](#intuniform) | classe | Inteiro uniforme em [low, high] (inclusive). |
| [`Trial`](#trial) | classe | Uma avaliação: configuração, score, orçamento e tempo (s). |
| [`TuneResult`](#tuneresult) | classe | TuneResult(trials: 'List[Trial]', mode: 'str' = 'min', extra: 'Dict[str, Any]' = <factory>) |
| [`grid_search`](#grid_search) | função | Avalia todas as combinações (produto cartesiano) das listas do espaço. |
| [`random_search`](#random_search) | função | Amostra ``n_trials`` configurações (Bergstra & Bengio, 2012: em geral mais eficiente que a grade quando poucos hiperparâmetros importam). |
| [`successive_halving`](#successive_halving) | função | Successive halving (Jamieson & Talwalkar, 2016; base do Hyperband). |

## Detalhes

### Choice

```python
Choice(options: 'Sequence[Any]') -> 'None'
```

Escolha uniforme entre opções (também usada na grade).

### Uniform

```python
Uniform(low: 'float', high: 'float') -> 'None'
```

Uniforme contínua em [low, high).

### LogUniform

```python
LogUniform(low: 'float', high: 'float') -> 'None'
```

Uniforme na escala log (ideal para lr, weight decay...).

### IntUniform

```python
IntUniform(low: 'int', high: 'int') -> 'None'
```

Inteiro uniforme em [low, high] (inclusive).

### Trial

```python
Trial(config: 'Dict[str, Any]', score: 'float', budget: 'Optional[float]' = None, seconds: 'float' = 0.0, error: 'str' = '') -> None
```

Uma avaliação: configuração, score, orçamento e tempo (s).

### TuneResult

```python
TuneResult(trials: 'List[Trial]', mode: 'str' = 'min', extra: 'Dict[str, Any]' = <factory>) -> None
```

TuneResult(trials: 'List[Trial]', mode: 'str' = 'min', extra: 'Dict[str, Any]' = <factory>)

### grid_search

```python
grid_search(objective: 'Callable[[Dict[str, Any]], float]', space: 'Mapping[str, Union[Sequence[Any], Choice]]', mode: 'str' = 'min', raise_errors: 'bool' = False) -> '...)
```

Avalia todas as combinações (produto cartesiano) das listas do espaço.

### random_search

```python
random_search(objective: 'Callable[[Dict[str, Any]], float]', space: 'Mapping[str, Any]', n_trials: 'int' = 20, seed: 'Optional[int]' = None, mode: 'str' = 'min', raise_e...)
```

Amostra ``n_trials`` configurações (Bergstra & Bengio, 2012: em geral mais eficiente que a grade quando poucos hiperparâmetros importam).

### successive_halving

```python
successive_halving(objective: 'Callable[[Dict[str, Any], float], float]', space: 'Mapping[str, Any]', n_configs: 'int' = 27, min_budget: 'float' = 1.0, max_budget: 'float' = 2...)
```

Successive halving (Jamieson & Talwalkar, 2016; base do Hyperband).
