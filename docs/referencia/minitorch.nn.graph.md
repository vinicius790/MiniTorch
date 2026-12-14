# `minitorch.nn.graph` — Redes de grafos

Redes neurais de grafos por passagem de mensagens.

| Nome | Tipo | Descrição |
|---|---|---|
| [`GCNConv`](#gcnconv) | classe | Convolução de grafo com normalização simétrica e laços próprios. |
| [`SAGEConv`](#sageconv) | classe | GraphSAGE: ``W_self·xᵢ + W_vizinhos·agg_{j→i}(xⱼ)``, ``aggr`` em mean/sum/max. |
| [`GATConv`](#gatconv) | classe | Atenção em grafos com ``heads`` cabeças. |
| [`GINConv`](#ginconv) | classe | Graph Isomorphism Network: ``mlp((1 + ε)·xᵢ + Σ_{j→i} xⱼ)``. |
| [`global_add_pool`](#global_add_pool) | função | Soma os nós de cada grafo do lote (``batch[i]`` = grafo do nó i). |
| [`global_mean_pool`](#global_mean_pool) | função | Média dos nós de cada grafo do lote. |
| [`global_max_pool`](#global_max_pool) | função | Máximo dos nós de cada grafo do lote. |
| [`batch_graphs`](#batch_graphs) | função | Junta grafos ``(x, edge_index)`` num grafo desconexo único. |

## Detalhes

### GCNConv

```python
GCNConv(in_features: 'int', out_features: 'int', bias: 'bool' = True, add_self_loops: 'bool' = True, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Convolução de grafo com normalização simétrica e laços próprios.

### SAGEConv

```python
SAGEConv(in_features: 'int', out_features: 'int', aggr: 'str' = 'mean', normalize: 'bool' = False, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

GraphSAGE: ``W_self·xᵢ + W_vizinhos·agg_{j→i}(xⱼ)``, ``aggr`` em mean/sum/max.

### GATConv

```python
GATConv(in_features: 'int', out_features: 'int', heads: 'int' = 1, concat: 'bool' = True, negative_slope: 'float' = 0.2, dropout: 'float' = 0.0, add_self_loops: 'bo...)
```

Atenção em grafos com ``heads`` cabeças.

### GINConv

```python
GINConv(mlp: 'Module', eps: 'float' = 0.0, train_eps: 'bool' = False) -> 'None'
```

Graph Isomorphism Network: ``mlp((1 + ε)·xᵢ + Σ_{j→i} xⱼ)``.

### global_add_pool

```python
global_add_pool(x: 'Tensor', batch: 'np.ndarray', num_graphs: 'Optional[int]' = None) -> 'Tensor'
```

Soma os nós de cada grafo do lote (``batch[i]`` = grafo do nó i).

### global_mean_pool

```python
global_mean_pool(x: 'Tensor', batch: 'np.ndarray', num_graphs: 'Optional[int]' = None) -> 'Tensor'
```

Média dos nós de cada grafo do lote.

### global_max_pool

```python
global_max_pool(x: 'Tensor', batch: 'np.ndarray', num_graphs: 'Optional[int]' = None) -> 'Tensor'
```

Máximo dos nós de cada grafo do lote.

### batch_graphs

```python
batch_graphs(graphs: 'Sequence[Tuple[np.ndarray, np.ndarray]]') -> 'Tuple[np.ndarray, np.ndarray, np.ndarray]'
```

Junta grafos ``(x, edge_index)`` num grafo desconexo único.
