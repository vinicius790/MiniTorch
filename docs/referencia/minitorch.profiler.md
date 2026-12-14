# `minitorch.profiler` — Profiler

Profiler de operações: tempo e memória por ``Function`` (forward e backward).

| Nome | Tipo | Descrição |
|---|---|---|
| [`profile`](#profile) | classe | Contexto que mede cada operação executada dentro dele. |
| [`record_function`](#record_function) | classe | Marca um trecho com nome próprio dentro de um ``profile`` ativo:: |
| [`OpStats`](#opstats) | classe | Agregado por operação (e por shapes, com ``record_shapes=True``). |
| [`Event`](#event) | classe | Um intervalo medido (unidades: microssegundos desde o início do perfil). |

## Detalhes

### profile

```python
profile(record_shapes: 'bool' = False, enabled: 'bool' = True) -> 'None'
```

Contexto que mede cada operação executada dentro dele.

### record_function

```python
record_function(name: 'str') -> 'None'
```

Marca um trecho com nome próprio dentro de um ``profile`` ativo::

### OpStats

```python
OpStats(name: 'str', shapes: 'str' = '', forward_calls: 'int' = 0, forward_ms: 'float' = 0.0, forward_self_ms: 'float' = 0.0, backward_calls: 'int' = 0, backward_ms...)
```

Agregado por operação (e por shapes, com ``record_shapes=True``).

### Event

```python
Event(name: 'str', phase: 'str', start_us: 'float', duration_us: 'float', self_us: 'float', nbytes: 'int' = 0, shapes: 'str' = '') -> None
```

Um intervalo medido (unidades: microssegundos desde o início do perfil).
