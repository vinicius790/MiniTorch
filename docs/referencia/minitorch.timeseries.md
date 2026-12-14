# `minitorch.timeseries` — Séries temporais (RevIN, NLinear, DLinear, PatchTST)

Arquiteturas modernas, normalização reversível e métricas de séries temporais.

| Nome | Tipo | Descrição |
|---|---|---|
| [`RevIN`](#revin) | classe | Reversible Instance Normalization (Kim et al.) para séries ``(B, L, C)``. |
| [`MovingAvgDecomposition`](#movingavgdecomposition) | classe | Decompõe série ``(B, L, C)`` em ``(seasonal, trend)`` via média móvel replicada. |
| [`NLinear`](#nlinear) | classe | Modelo NLinear (Zeng et al.): subtrai o último valor, projeta no tempo e soma de volta. |
| [`DLinear`](#dlinear) | classe | Modelo DLinear: aplica projeções lineares separadas às componentes sazonal e de tendência. |
| [`PatchTST`](#patchtst) | classe | Patch Time-Series Transformer independente por canal (Nie et al., ICLR 2023). |
| [`pinball_loss`](#pinball_loss) | função | Perda pinball (regressão quantílica) diferenciável para um ou múltiplos quantis. |
| [`smape`](#smape) | função | Symmetric Mean Absolute Percentage Error em escala percentual ``[0, 200]``. |
| [`mase`](#mase) | função | Mean Absolute Scaled Error (Hyndman) relativo ao baseline ingênuo sazonal. |

## Detalhes

### RevIN

```python
RevIN(num_features: int, eps: float = 1e-05, affine: bool = True)
```

Reversible Instance Normalization (Kim et al.) para séries ``(B, L, C)``.

### MovingAvgDecomposition

```python
MovingAvgDecomposition(kernel_size: int = 5)
```

Decompõe série ``(B, L, C)`` em ``(seasonal, trend)`` via média móvel replicada.

### NLinear

```python
NLinear(seq_len: int, pred_len: int, channels: int = 1, individual: bool = False, rng: Optional[np.random.Generator] = None)
```

Modelo NLinear (Zeng et al.): subtrai o último valor, projeta no tempo e soma de volta.

### DLinear

```python
DLinear(seq_len: int, pred_len: int, kernel_size: int = 5, channels: int = 1, individual: bool = False, rng: Optional[np.random.Generator] = None)
```

Modelo DLinear: aplica projeções lineares separadas às componentes sazonal e de tendência.

### PatchTST

```python
PatchTST(seq_len: int, pred_len: int, channels: int = 1, patch_len: int = 8, stride: int = 4, d_model: int = 32, n_heads: int = 4, n_layers: int = 2, use_revin: bool...)
```

Patch Time-Series Transformer independente por canal (Nie et al., ICLR 2023).

### pinball_loss

```python
pinball_loss(pred: Tensor, target: Tensor, quantiles: Union[float, Sequence[float]] = 0.5) -> Tensor
```

Perda pinball (regressão quantílica) diferenciável para um ou múltiplos quantis.

### smape

```python
smape(pred: Any, target: Any, eps: float = 1e-08) -> float
```

Symmetric Mean Absolute Percentage Error em escala percentual ``[0, 200]``.

### mase

```python
mase(pred: Any, target: Any, insample: Any, seasonality: int = 1, eps: float = 1e-08) -> float
```

Mean Absolute Scaled Error (Hyndman) relativo ao baseline ingênuo sazonal.
