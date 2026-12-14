# `minitorch.utils.checkpoint` — Checkpoint de gradiente

Gradient checkpointing: troca memória por computação.

| Nome | Tipo | Descrição |
|---|---|---|
| [`checkpoint`](#checkpoint) | função | Executa ``fn(*args)`` sem guardar ativações intermediárias. |
| [`checkpoint_sequential`](#checkpoint_sequential) | função | Divide uma sequência de módulos em ``segments`` blocos com checkpoint. |

## Detalhes

### checkpoint

```python
checkpoint(fn: 'Any', *args: 'Any', params: 'Optional[Sequence[Tensor]]' = None, preserve_rng_state: 'bool' = True) -> 'Tensor'
```

Executa ``fn(*args)`` sem guardar ativações intermediárias.

### checkpoint_sequential

```python
checkpoint_sequential(functions: 'Union[Sequence[Module], Module]', segments: 'int', x: 'Tensor', preserve_rng_state: 'bool' = True) -> 'Tensor'
```

Divide uma sequência de módulos em ``segments`` blocos com checkpoint.
