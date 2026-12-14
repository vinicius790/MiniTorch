# `minitorch.nn.geometric` — Redes geométricas 3D (DeepSets, PointNet, EGNN)

Redes geométricas 3D e equivariantes: DeepSets, TNet, PointNet, EGNN e Chamfer.

| Nome | Tipo | Descrição |
|---|---|---|
| [`DeepSets`](#deepsets) | classe | Rede invariante a permutações ``rho(pool(phi(x)))`` sobre conjuntos ``(B, N, F)``. |
| [`TNet`](#tnet) | classe | Transformador espacial do PointNet prevendo matriz ``(B, k, k)`` na identidade. |
| [`orthogonality_loss`](#orthogonality_loss) | função | Regularização ``\|\|I - A A^T\|\|_F^2 / B`` incentivando transformações quase ortogonais. |
| [`PointNetClassifier`](#pointnetclassifier) | classe | Classificador PointNet invariante a permutação para nuvens de pontos ``(B, N, D)``. |
| [`EGNNLayer`](#egnnlayer) | classe | Camada E(n)-Equivariante (Satorras et al.): ``h`` invariante e ``x`` equivariante. |
| [`chamfer_distance`](#chamfer_distance) | função | Distância de Chamfer bidirecional diferenciável entre ``(B, N, D)`` e ``(B, M, D)``. |

## Detalhes

### DeepSets

```python
DeepSets(in_features: int, hidden_features: int, out_features: int, pool: str = 'sum', rng: Optional[np.random.Generator] = None)
```

Rede invariante a permutações ``rho(pool(phi(x)))`` sobre conjuntos ``(B, N, F)``.

### TNet

```python
TNet(k: int = 3, hidden_dim: int = 32, rng: Optional[np.random.Generator] = None)
```

Transformador espacial do PointNet prevendo matriz ``(B, k, k)`` na identidade.

### orthogonality_loss

```python
orthogonality_loss(mat: Tensor) -> Tensor
```

Regularização ``||I - A A^T||_F^2 / B`` incentivando transformações quase ortogonais.

### PointNetClassifier

```python
PointNetClassifier(in_dims: int = 3, num_classes: int = 4, hidden_dim: int = 32, use_tnet: bool = True, dropout: float = 0.0, rng: Optional[np.random.Generator] = None)
```

Classificador PointNet invariante a permutação para nuvens de pontos ``(B, N, D)``.

### EGNNLayer

```python
EGNNLayer(node_dim: int, hidden_dim: int = 16, edge_dim: int = 0, update_coords: bool = True, coords_agg: str = 'mean', rng: Optional[np.random.Generator] = None)
```

Camada E(n)-Equivariante (Satorras et al.): ``h`` invariante e ``x`` equivariante.

### chamfer_distance

```python
chamfer_distance(pc1: Tensor, pc2: Tensor) -> Tensor
```

Distância de Chamfer bidirecional diferenciável entre ``(B, N, D)`` e ``(B, M, D)``.
