# `minitorch.viz` — Visualização do grafo

Visualização da fita de autograd.

| Nome | Tipo | Descrição |
|---|---|---|
| [`to_dot`](#to_dot) | função | Grafo de ``root`` em formato DOT. |
| [`save_dot`](#save_dot) | função | Grava ``to_dot(root)`` em ``path`` e devolve o caminho. |
| [`graph_stats`](#graph_stats) | função | Contagens do grafo: nós, arestas, folhas treináveis e operações por tipo. |

## Detalhes

### to_dot

```python
to_dot(root: 'Tensor', show_shapes: 'bool' = True, max_nodes: 'int' = 5000) -> 'str'
```

Grafo de ``root`` em formato DOT.

### save_dot

```python
save_dot(root: 'Tensor', path: 'Union[str, os.PathLike]', show_shapes: 'bool' = True) -> 'Path'
```

Grava ``to_dot(root)`` em ``path`` e devolve o caminho.

### graph_stats

```python
graph_stats(root: 'Tensor', max_nodes: 'int' = 100000) -> 'Dict[str, object]'
```

Contagens do grafo: nós, arestas, folhas treináveis e operações por tipo.
