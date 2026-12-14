# `minitorch.quantization` — Quantização

Quantização int8: pós-treino (dinâmica), treino consciente de quantização (QAT) e inferência com aritmética inteira.

| Nome | Tipo | Descrição |
|---|---|---|
| [`qrange`](#qrange) | função | Intervalo inteiro (qmin, qmax). Simétrica em int8 usa [-127, 127] (sem -128). |
| [`calculate_qparams`](#calculate_qparams) | função | Escala e ponto zero para o intervalo ``[min_val, max_val]`` (escalar ou por canal). |
| [`quantize`](#quantize) | função | ``clip(round(x/s) + z, qmin, qmax)`` como array inteiro (por canal com ``axis``). |
| [`dequantize`](#dequantize) | função | ``(q - z) · s`` em float64. |
| [`QuantizedTensor`](#quantizedtensor) | classe | Representação inteira + parâmetros de quantização. |
| [`quantize_tensor`](#quantize_tensor) | função | Quantiza com min/max do próprio tensor (por tensor ou por canal em ``axis``). |
| [`MinMaxObserver`](#minmaxobserver) | classe | Acompanha o mínimo e o máximo globais vistos. |
| [`MovingAverageMinMaxObserver`](#movingaverageminmaxobserver) | classe | Média móvel exponencial do min/max (estável para ativações durante o treino). |
| [`PerChannelMinMaxObserver`](#perchannelminmaxobserver) | classe | Min/max por canal ao longo de ``axis`` (padrão: canais de saída dos pesos). |
| [`fake_quantize`](#fake_quantize) | função | Quantiza e desquantiza no forward; no backward deixa o gradiente passar onde o valor está dentro do intervalo representável (estimador *straight-through*). |
| [`FakeQuantize`](#fakequantize) | classe | Observer + fake quantize. Em treino observa e simula; em ``eval()`` só simula com os parâmetros congelados. |
| [`QATLinear`](#qatlinear) | classe | ``Linear`` com fake-quant da entrada (afim, por tensor) e dos pesos (simétrica int8 por canal de saída), para treino consciente de quantização. |
| [`QuantizedLinear`](#quantizedlinear) | classe | Linear int8 **estática**: escala/ponto zero da entrada fixados na calibração. |
| [`DynamicQuantizedLinear`](#dynamicquantizedlinear) | classe | Linear int8 **dinâmica**: a entrada é quantizada (uint8 afim) a cada chamada. |
| [`quantize_dynamic`](#quantize_dynamic) | função | Troca (no lugar) cada ``Linear`` por ``DynamicQuantizedLinear``; devolve o modelo. |
| [`prepare_qat`](#prepare_qat) | função | Troca (no lugar) cada ``Linear`` por ``QATLinear`` para treino com fake-quant. |
| [`convert`](#convert) | função | Converte (no lugar) cada ``QATLinear`` em ``QuantizedLinear`` com aritmética inteira. |
| [`model_size_bytes`](#model_size_bytes) | função | Tamanho do ``state_dict`` em bytes (parâmetros + buffers). |

## Detalhes

### qrange

```python
qrange(dtype: 'str' = 'int8', symmetric: 'bool' = False) -> 'Tuple[int, int]'
```

Intervalo inteiro (qmin, qmax). Simétrica em int8 usa [-127, 127] (sem -128).

### calculate_qparams

```python
calculate_qparams(min_val: 'ArrayOrFloat', max_val: 'ArrayOrFloat', dtype: 'str' = 'int8', symmetric: 'bool' = False, eps: 'float' = 1e-12) -> 'Tuple[np.ndarray, np.ndarray]'
```

Escala e ponto zero para o intervalo ``[min_val, max_val]`` (escalar ou por canal).

### quantize

```python
quantize(x: 'np.ndarray', scale: 'ArrayOrFloat', zero_point: 'ArrayOrFloat', dtype: 'str' = 'int8', axis: 'Optional[int]' = None, symmetric: 'bool' = False) -> 'np.n...)
```

``clip(round(x/s) + z, qmin, qmax)`` como array inteiro (por canal com ``axis``).

### dequantize

```python
dequantize(q: 'np.ndarray', scale: 'ArrayOrFloat', zero_point: 'ArrayOrFloat', axis: 'Optional[int]' = None) -> 'np.ndarray'
```

``(q - z) · s`` em float64.

### QuantizedTensor

```python
QuantizedTensor(int_repr: 'np.ndarray', scale: 'np.ndarray', zero_point: 'np.ndarray', dtype: 'str', axis: 'Optional[int]' = None) -> None
```

Representação inteira + parâmetros de quantização.

### quantize_tensor

```python
quantize_tensor(x: 'Union[Tensor, np.ndarray]', dtype: 'str' = 'int8', symmetric: 'bool' = False, axis: 'Optional[int]' = None) -> 'QuantizedTensor'
```

Quantiza com min/max do próprio tensor (por tensor ou por canal em ``axis``).

### MinMaxObserver

```python
MinMaxObserver(dtype: 'str' = 'int8', symmetric: 'bool' = False) -> 'None'
```

Acompanha o mínimo e o máximo globais vistos.

### MovingAverageMinMaxObserver

```python
MovingAverageMinMaxObserver(averaging_constant: 'float' = 0.01, dtype: 'str' = 'int8', symmetric: 'bool' = False) -> 'None'
```

Média móvel exponencial do min/max (estável para ativações durante o treino).

### PerChannelMinMaxObserver

```python
PerChannelMinMaxObserver(axis: 'int' = 0, dtype: 'str' = 'int8', symmetric: 'bool' = True) -> 'None'
```

Min/max por canal ao longo de ``axis`` (padrão: canais de saída dos pesos).

### fake_quantize

```python
fake_quantize(x: 'Tensor', scale: 'ArrayOrFloat', zero_point: 'ArrayOrFloat', dtype: 'str' = 'int8', axis: 'Optional[int]' = None, symmetric: 'bool' = False) -> 'Tensor'
```

Quantiza e desquantiza no forward; no backward deixa o gradiente passar onde o valor está dentro do intervalo representável (estimador *straight-through*).

### FakeQuantize

```python
FakeQuantize(observer: 'Optional[MinMaxObserver]' = None) -> 'None'
```

Observer + fake quantize. Em treino observa e simula; em ``eval()`` só simula com os parâmetros congelados.

### QATLinear

```python
QATLinear(linear: 'Linear', act_dtype: 'str' = 'int8') -> 'None'
```

``Linear`` com fake-quant da entrada (afim, por tensor) e dos pesos (simétrica int8 por canal de saída), para treino consciente de quantização.

### QuantizedLinear

```python
QuantizedLinear(weight: 'np.ndarray', bias: 'Optional[np.ndarray]', input_scale: 'ArrayOrFloat', input_zero_point: 'ArrayOrFloat', input_dtype: 'str' = 'int8') -> 'None'
```

Linear int8 **estática**: escala/ponto zero da entrada fixados na calibração.

### DynamicQuantizedLinear

```python
DynamicQuantizedLinear(weight: 'np.ndarray', bias: 'Optional[np.ndarray]') -> 'None'
```

Linear int8 **dinâmica**: a entrada é quantizada (uint8 afim) a cada chamada.

### quantize_dynamic

```python
quantize_dynamic(model: 'Module') -> 'Module'
```

Troca (no lugar) cada ``Linear`` por ``DynamicQuantizedLinear``; devolve o modelo.

### prepare_qat

```python
prepare_qat(model: 'Module', act_dtype: 'str' = 'int8') -> 'Module'
```

Troca (no lugar) cada ``Linear`` por ``QATLinear`` para treino com fake-quant.

### convert

```python
convert(model: 'Module') -> 'Module'
```

Converte (no lugar) cada ``QATLinear`` em ``QuantizedLinear`` com aritmética inteira.

### model_size_bytes

```python
model_size_bytes(model: 'Module') -> 'int'
```

Tamanho do ``state_dict`` em bytes (parâmetros + buffers).
