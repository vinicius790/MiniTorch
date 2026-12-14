# `minitorch.model_selection` — Divisores de validação cruzada

Validadores de partições para avaliação robusta de modelos.

| Nome | Tipo | Descrição |
|---|---|---|
| [`KFold`](#kfold) | classe | Divide amostras em ``n_splits`` folds sem sobreposição. |
| [`StratifiedKFold`](#stratifiedkfold) | classe | K-Fold que preserva aproximadamente a proporção de cada classe. |
| [`GroupKFold`](#groupkfold) | classe | K-Fold que mantém todas as amostras de um mesmo grupo no mesmo fold. |
| [`TimeSeriesSplit`](#timeseriessplit) | classe | Validação temporal expansiva; nunca treina em amostras posteriores ao teste. |

## Detalhes

### KFold

```python
KFold(n_splits: 'int' = 5, *, shuffle: 'bool' = False, random_state: 'Optional[int]' = None) -> 'None'
```

Divide amostras em ``n_splits`` folds sem sobreposição.

### StratifiedKFold

```python
StratifiedKFold(n_splits: 'int' = 5, *, shuffle: 'bool' = False, random_state: 'Optional[int]' = None) -> 'None'
```

K-Fold que preserva aproximadamente a proporção de cada classe.

### GroupKFold

```python
GroupKFold(n_splits: 'int' = 5) -> 'None'
```

K-Fold que mantém todas as amostras de um mesmo grupo no mesmo fold.

### TimeSeriesSplit

```python
TimeSeriesSplit(n_splits: 'int' = 5, *, test_size: 'Optional[int]' = None, gap: 'int' = 0, max_train_size: 'Optional[int]' = None) -> 'None'
```

Validação temporal expansiva; nunca treina em amostras posteriores ao teste.
