# `minitorch.serialization` — Serialização

Salvar/carregar estados (``state_dict`` de modelos e otimizadores) em ``.npz``.

| Nome | Tipo | Descrição |
|---|---|---|
| [`save`](#save) | função | Grava um mapeamento ``nome → array/Tensor/número`` em ``path`` (.npz). |
| [`load`](#load) | função | Lê um arquivo gravado por :func:`save` e devolve ``nome → np.ndarray``. |

## Detalhes

### save

```python
save(state: 'Mapping[str, Any]', path: 'PathLike') -> 'Path'
```

Grava um mapeamento ``nome → array/Tensor/número`` em ``path`` (.npz).

### load

```python
load(path: 'PathLike') -> 'Dict[str, np.ndarray]'
```

Lê um arquivo gravado por :func:`save` e devolve ``nome → np.ndarray``.
