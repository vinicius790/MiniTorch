# `minitorch.reproducibility` — Sementes e estados de geradores aleatórios

Controle explícito de sementes e estados aleatórios do MiniTorch.

| Nome | Tipo | Descrição |
|---|---|---|
| [`seed_everything`](#seed_everything) | função | Define uma semente para Python, NumPy, MiniTorch e RNGs do modelo. |
| [`capture_rng_state`](#capture_rng_state) | função | Captura os RNGs globais e os ``Generator`` encontrados em ``model``. |
| [`restore_rng_state`](#restore_rng_state) | função | Restaura atomicamente um estado retornado por :func:`capture_rng_state`. |
| [`reproducibility_context`](#reproducibility_context) | função | Aplica uma semente temporária e restaura todos os RNGs ao sair do bloco. |
| [`environment_report`](#environment_report) | função | Retorna um retrato JSON-safe do ambiente relevante para experimentos. |

## Detalhes

### seed_everything

```python
seed_everything(seed: 'int', model: 'Any' = None) -> 'Dict[str, Any]'
```

Define uma semente para Python, NumPy, MiniTorch e RNGs do modelo.

### capture_rng_state

```python
capture_rng_state(model: 'Any' = None) -> 'Dict[str, Any]'
```

Captura os RNGs globais e os ``Generator`` encontrados em ``model``.

### restore_rng_state

```python
restore_rng_state(state: 'Dict[str, Any]', model: 'Any' = None, *, strict: 'bool' = True) -> 'None'
```

Restaura atomicamente um estado retornado por :func:`capture_rng_state`.

### reproducibility_context

```python
reproducibility_context(seed: 'int', model: 'Any' = None) -> 'Iterator[Dict[str, Any]]'
```

Aplica uma semente temporária e restaura todos os RNGs ao sair do bloco.

### environment_report

```python
environment_report() -> 'Dict[str, Any]'
```

Retorna um retrato JSON-safe do ambiente relevante para experimentos.
