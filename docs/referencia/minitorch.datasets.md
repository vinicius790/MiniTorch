# `minitorch.datasets` — Datasets sintéticos

Datasets sintéticos (sem rede) para exemplos e testes, e atalho para o MNIST.

| Nome | Tipo | Descrição |
|---|---|---|
| [`make_moons`](#make_moons) | função | Duas meias-luas entrelaçadas (2 classes, 2 features). |
| [`make_circles`](#make_circles) | função | Dois círculos concêntricos (classe 1 = círculo interno de raio ``factor``). |
| [`make_spirals`](#make_spirals) | função | Espirais entrelaçadas (clássico do CS231n) — não linearmente separáveis. |
| [`make_blobs`](#make_blobs) | função | Nuvens gaussianas isotrópicas ao redor de ``centers`` centros aleatórios. |
| [`make_regression`](#make_regression) | função | Regressão linear y = X·w + b + ruído. Devolve (X, y (N, 1), w verdadeiro, b verdadeiro). |
| [`make_sine_sequences`](#make_sine_sequences) | função | Janelas de senoides com fase/frequência aleatórias. |
| [`make_shapes`](#make_shapes) | função | Imagens (N, 1, size, size) em [0, 1] de três formas — quadrado (contorno), cruz e anel — com posição e tamanho aleatórios: um "mini-MNIST" offline para CNNs. |
| [`SHAPE_CLASSES`](#shape_classes) | constante |  |
| [`make_sbm`](#make_sbm) | função | Grafo de **blocos estocásticos**: nós da mesma comunidade se ligam com probabilidade ``p_in`` e de comunidades diferentes com ``p_out``. |
| [`make_graph_classification`](#make_graph_classification) | função | Grafos pequenos de três famílias — **ciclo** (0), **estrela** (1) e **caminho** (2) — com atributo constante 1 em todo nó: só a estrutura distingue as classes (pede agregação por soma, como na GIN). |
| [`load_mnist`](#load_mnist) | função | Retorna X_train, y_train, X_test, y_test do MNIST, com X normalizado em [0, 1]. X shape: (N, 784). ``verify=False`` desliga a checagem SHA-256 (dados próprios). |
| [`load_fashion_mnist`](#load_fashion_mnist) | função | Mesmo formato do MNIST, com 10 classes de roupas (ver ``FASHION_MNIST_CLASSES``). |

## Detalhes

### make_moons

```python
make_moons(n_samples: 'int' = 200, noise: 'float' = 0.1, rng: 'Optional[np.random.Generator]' = None, seed: 'Optional[int]' = None) -> 'Arrays'
```

Duas meias-luas entrelaçadas (2 classes, 2 features).

### make_circles

```python
make_circles(n_samples: 'int' = 200, noise: 'float' = 0.05, factor: 'float' = 0.5, rng: 'Optional[np.random.Generator]' = None, seed: 'Optional[int]' = None) -> 'Arrays'
```

Dois círculos concêntricos (classe 1 = círculo interno de raio ``factor``).

### make_spirals

```python
make_spirals(n_samples: 'int' = 300, n_classes: 'int' = 3, noise: 'float' = 0.2, rng: 'Optional[np.random.Generator]' = None, seed: 'Optional[int]' = None) -> 'Arrays'
```

Espirais entrelaçadas (clássico do CS231n) — não linearmente separáveis.

### make_blobs

```python
make_blobs(n_samples: 'int' = 300, centers: 'int' = 3, n_features: 'int' = 2, std: 'float' = 1.0, box: 'Tuple[float, float]' = (-8.0, 8.0), rng: 'Optional[np.random.Ge...)
```

Nuvens gaussianas isotrópicas ao redor de ``centers`` centros aleatórios.

### make_regression

```python
make_regression(n_samples: 'int' = 100, n_features: 'int' = 1, noise: 'float' = 0.1, rng: 'Optional[np.random.Generator]' = None, seed: 'Optional[int]' = None) -> 'Tuple[np...)
```

Regressão linear y = X·w + b + ruído. Devolve (X, y (N, 1), w verdadeiro, b verdadeiro).

### make_sine_sequences

```python
make_sine_sequences(n_sequences: 'int' = 200, seq_len: 'int' = 20, noise: 'float' = 0.0, rng: 'Optional[np.random.Generator]' = None, seed: 'Optional[int]' = None) -> 'Arrays'
```

Janelas de senoides com fase/frequência aleatórias.

### make_shapes

```python
make_shapes(n_samples: 'int' = 300, size: 'int' = 12, noise: 'float' = 0.05, rng: 'Optional[np.random.Generator]' = None, seed: 'Optional[int]' = None) -> 'Arrays'
```

Imagens (N, 1, size, size) em [0, 1] de três formas — quadrado (contorno), cruz e anel — com posição e tamanho aleatórios: um "mini-MNIST" offline para CNNs.

### SHAPE_CLASSES

```python
SHAPE_CLASSES
```

### make_sbm

```python
make_sbm(block_sizes: 'Tuple[int, ...]' = (40, 40, 40), p_in: 'float' = 0.25, p_out: 'float' = 0.02, feature_dim: 'int' = 8, feature_noise: 'float' = 1.0, rng: 'Opti...)
```

Grafo de **blocos estocásticos**: nós da mesma comunidade se ligam com probabilidade ``p_in`` e de comunidades diferentes com ``p_out``.

### make_graph_classification

```python
make_graph_classification(n_graphs: 'int' = 200, min_nodes: 'int' = 6, max_nodes: 'int' = 14, rng: 'Optional[np.random.Generator]' = None, seed: 'Optional[int]' = None) -> 'Tuple[Lis...)
```

Grafos pequenos de três famílias — **ciclo** (0), **estrela** (1) e **caminho** (2) — com atributo constante 1 em todo nó: só a estrutura distingue as classes (pede agregação por soma, como na GIN).

### load_mnist

```python
load_mnist(cache_dir: 'Optional[Union[str, Path]]' = None, max_train: 'Optional[int]' = None, max_test: 'Optional[int]' = None, verify: 'bool' = True) -> 'Arrays'
```

Retorna X_train, y_train, X_test, y_test do MNIST, com X normalizado em [0, 1]. X shape: (N, 784). ``verify=False`` desliga a checagem SHA-256 (dados próprios).

### load_fashion_mnist

```python
load_fashion_mnist(cache_dir: 'Optional[Union[str, Path]]' = None, max_train: 'Optional[int]' = None, max_test: 'Optional[int]' = None, verify: 'bool' = True) -> 'Arrays'
```

Mesmo formato do MNIST, com 10 classes de roupas (ver ``FASHION_MNIST_CLASSES``).
