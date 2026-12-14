# `minitorch.nn.utils` — Utilitários de nn

Utilitários: clipping de gradiente, parâmetros ↔ vetor, ``summary`` e poda (``prune``).

| Nome | Tipo | Descrição |
|---|---|---|
| [`clip_grad_norm_`](#clip_grad_norm_) | função | Limita a norma global dos gradientes sem consumir iteradores duas vezes. |
| [`clip_grad_value_`](#clip_grad_value_) | função | Satura cada componente de ``.grad`` em ``[-clip_value, clip_value]``. |
| [`parameters_to_vector`](#parameters_to_vector) | função | Concatena os dados de todos os parâmetros num vetor 1-D. |
| [`vector_to_parameters`](#vector_to_parameters) | função | Copia um vetor 1-D de volta para os parâmetros (inverso de parameters_to_vector). |
| [`summary`](#summary) | função | Tabela com cada submódulo, o shape da sua saída e a contagem de parâmetros. |
| `prune` | módulo | Poda (pruning) de pesos no estilo ``torch.nn.utils.prune``. |

## Detalhes

### clip_grad_norm_

```python
clip_grad_norm_(parameters: 'Params', max_norm: 'float', norm_type: 'float' = 2.0, error_if_nonfinite: 'bool' = False) -> 'float'
```

Limita a norma global dos gradientes sem consumir iteradores duas vezes.

### clip_grad_value_

```python
clip_grad_value_(parameters: 'Params', clip_value: 'float') -> 'None'
```

Satura cada componente de ``.grad`` em ``[-clip_value, clip_value]``.

### parameters_to_vector

```python
parameters_to_vector(parameters: 'Params') -> 'np.ndarray'
```

Concatena os dados de todos os parâmetros num vetor 1-D.

### vector_to_parameters

```python
vector_to_parameters(vec: 'np.ndarray', parameters: 'Params') -> 'None'
```

Copia um vetor 1-D de volta para os parâmetros (inverso de parameters_to_vector).

### summary

```python
summary(model: 'Any', *inputs: 'Any', max_depth: 'Optional[int]' = None) -> 'str'
```

Tabela com cada submódulo, o shape da sua saída e a contagem de parâmetros.
