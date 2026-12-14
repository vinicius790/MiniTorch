# `minitorch.data` — Datasets, samplers e DataLoader

Datasets, samplers e DataLoader (estilo ``torch.utils.data``).

| Nome | Tipo | Descrição |
|---|---|---|
| [`Dataset`](#dataset) | classe | Interface: ``__len__`` e ``__getitem__(i)`` (uma amostra). |
| [`TensorDataset`](#tensordataset) | classe | Envolve arrays/tensores alinhados na dimensão 0; cada amostra é uma tupla. |
| [`TransformDataset`](#transformdataset) | classe | Aplica ``transform`` à entrada (e ``target_transform`` ao alvo) de cada amostra. |
| [`Subset`](#subset) | classe | Visão de um dataset restrita a ``indices``. |
| [`ConcatDataset`](#concatdataset) | classe | Concatena vários datasets em sequência. |
| [`random_split`](#random_split) | função | Divide aleatoriamente em subconjuntos disjuntos. |
| [`Sampler`](#sampler) | classe | Gera a ordem dos índices de uma época. |
| [`SequentialSampler`](#sequentialsampler) | classe | Índices 0, 1, …, N−1 em ordem. |
| [`RandomSampler`](#randomsampler) | classe | Permutação aleatória (ou sorteio com reposição) a cada época. |
| [`SubsetRandomSampler`](#subsetrandomsampler) | classe | Permuta só os ``indices`` dados (ex.: separar validação sem copiar dados). |
| [`WeightedRandomSampler`](#weightedrandomsampler) | classe | Sorteia índices com probabilidade proporcional a ``weights`` (classes desbalanceadas). |
| [`BatchSampler`](#batchsampler) | classe | Agrupa os índices de outro sampler em listas de ``batch_size``. |
| [`default_collate`](#default_collate) | função | Empilha amostras: tuplas viram tupla de Tensors; amostras simples, um Tensor. |
| [`DataLoader`](#dataloader) | classe | Iterador de mini-batches. |

## Detalhes

### Dataset

```python
Dataset()
```

Interface: ``__len__`` e ``__getitem__(i)`` (uma amostra).

### TensorDataset

```python
TensorDataset(*tensors: 'Union[Tensor, np.ndarray]') -> 'None'
```

Envolve arrays/tensores alinhados na dimensão 0; cada amostra é uma tupla.

### TransformDataset

```python
TransformDataset(dataset: 'Dataset', transform: 'Optional[Callable[[Any], Any]]' = None, target_transform: 'Optional[Callable[[Any], Any]]' = None) -> 'None'
```

Aplica ``transform`` à entrada (e ``target_transform`` ao alvo) de cada amostra.

### Subset

```python
Subset(dataset: 'Dataset', indices: 'Sequence[int]') -> 'None'
```

Visão de um dataset restrita a ``indices``.

### ConcatDataset

```python
ConcatDataset(datasets: 'Sequence[Dataset]') -> 'None'
```

Concatena vários datasets em sequência.

### random_split

```python
random_split(dataset: 'Dataset', lengths: 'Sequence[Union[int, float]]', seed: 'Optional[int]' = None) -> 'List[Subset]'
```

Divide aleatoriamente em subconjuntos disjuntos.

### Sampler

```python
Sampler()
```

Gera a ordem dos índices de uma época.

### SequentialSampler

```python
SequentialSampler(data_source: 'Any') -> 'None'
```

Índices 0, 1, …, N−1 em ordem.

### RandomSampler

```python
RandomSampler(data_source: 'Any', replacement: 'bool' = False, num_samples: 'Optional[int]' = None, seed: 'Optional[int]' = None) -> 'None'
```

Permutação aleatória (ou sorteio com reposição) a cada época.

### SubsetRandomSampler

```python
SubsetRandomSampler(indices: 'Sequence[int]', seed: 'Optional[int]' = None) -> 'None'
```

Permuta só os ``indices`` dados (ex.: separar validação sem copiar dados).

### WeightedRandomSampler

```python
WeightedRandomSampler(weights: 'Sequence[float]', num_samples: 'int', replacement: 'bool' = True, seed: 'Optional[int]' = None) -> 'None'
```

Sorteia índices com probabilidade proporcional a ``weights`` (classes desbalanceadas).

### BatchSampler

```python
BatchSampler(sampler: 'Union[Sampler, Sequence[int]]', batch_size: 'int', drop_last: 'bool') -> 'None'
```

Agrupa os índices de outro sampler em listas de ``batch_size``.

### default_collate

```python
default_collate(samples: 'List[Any]') -> 'Union[Tensor, Tuple[Tensor, ...]]'
```

Empilha amostras: tuplas viram tupla de Tensors; amostras simples, um Tensor.

### DataLoader

```python
DataLoader(dataset: 'Dataset', batch_size: 'int' = 32, shuffle: 'bool' = False, drop_last: 'bool' = False, seed: 'Optional[int]' = None, collate_fn: 'Optional[Callable...)
```

Iterador de mini-batches.
