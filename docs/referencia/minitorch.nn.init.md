# `minitorch.nn.init` — Inicialização de pesos

Inicializações de pesos (estilo ``torch.nn.init``).

| Nome | Tipo | Descrição |
|---|---|---|
| [`calculate_gain`](#calculate_gain) | função | Ganho recomendado para cada não-linearidade (mesmos valores do PyTorch). |
| [`uniform_`](#uniform_) | função | Preenche com U(a, b) no lugar. |
| [`normal_`](#normal_) | função | Preenche com N(mean, std²) no lugar. |
| [`constant_`](#constant_) | função | Preenche com um valor constante. |
| [`zeros_`](#zeros_) | função | Preenche com zeros. |
| [`ones_`](#ones_) | função | Preenche com uns. |
| [`eye_`](#eye_) | função | Preenche uma matriz 2-D com a identidade. |
| [`xavier_uniform_`](#xavier_uniform_) | função | U(-a, a) com a = gain·sqrt(6 / (fan_in + fan_out)) (Glorot & Bengio, 2010). |
| [`xavier_normal_`](#xavier_normal_) | função | Glorot normal: N(0, gain² · 2/(fan_in + fan_out)). |
| [`kaiming_uniform_`](#kaiming_uniform_) | função | He et al. (2015), uniforme: U(-b, b) com b = sqrt(3)·gain/sqrt(fan). |
| [`kaiming_normal_`](#kaiming_normal_) | função | He et al. (2015), normal: N(0, gain²/fan). |
| [`orthogonal_`](#orthogonal_) | função | Matriz (semi-)ortogonal via QR de uma matriz gaussiana (Saxe et al., 2013). |

## Detalhes

### calculate_gain

```python
calculate_gain(nonlinearity: 'str', param: 'Optional[float]' = None) -> 'float'
```

Ganho recomendado para cada não-linearidade (mesmos valores do PyTorch).

### uniform_

```python
uniform_(tensor: 'Tensor', a: 'float' = 0.0, b: 'float' = 1.0, rng: 'Optional[np.random.Generator]' = None) -> 'Tensor'
```

Preenche com U(a, b) no lugar.

### normal_

```python
normal_(tensor: 'Tensor', mean: 'float' = 0.0, std: 'float' = 1.0, rng: 'Optional[np.random.Generator]' = None) -> 'Tensor'
```

Preenche com N(mean, std²) no lugar.

### constant_

```python
constant_(tensor: 'Tensor', val: 'float') -> 'Tensor'
```

Preenche com um valor constante.

### zeros_

```python
zeros_(tensor: 'Tensor') -> 'Tensor'
```

Preenche com zeros.

### ones_

```python
ones_(tensor: 'Tensor') -> 'Tensor'
```

Preenche com uns.

### eye_

```python
eye_(tensor: 'Tensor') -> 'Tensor'
```

Preenche uma matriz 2-D com a identidade.

### xavier_uniform_

```python
xavier_uniform_(tensor: 'Tensor', gain: 'float' = 1.0, rng: 'Optional[np.random.Generator]' = None) -> 'Tensor'
```

U(-a, a) com a = gain·sqrt(6 / (fan_in + fan_out)) (Glorot & Bengio, 2010).

### xavier_normal_

```python
xavier_normal_(tensor: 'Tensor', gain: 'float' = 1.0, rng: 'Optional[np.random.Generator]' = None) -> 'Tensor'
```

Glorot normal: N(0, gain² · 2/(fan_in + fan_out)).

### kaiming_uniform_

```python
kaiming_uniform_(tensor: 'Tensor', a: 'float' = 0.0, mode: 'str' = 'fan_in', nonlinearity: 'str' = 'leaky_relu', rng: 'Optional[np.random.Generator]' = None) -> 'Tensor'
```

He et al. (2015), uniforme: U(-b, b) com b = sqrt(3)·gain/sqrt(fan).

### kaiming_normal_

```python
kaiming_normal_(tensor: 'Tensor', a: 'float' = 0.0, mode: 'str' = 'fan_in', nonlinearity: 'str' = 'leaky_relu', rng: 'Optional[np.random.Generator]' = None) -> 'Tensor'
```

He et al. (2015), normal: N(0, gain²/fan).

### orthogonal_

```python
orthogonal_(tensor: 'Tensor', gain: 'float' = 1.0, rng: 'Optional[np.random.Generator]' = None) -> 'Tensor'
```

Matriz (semi-)ortogonal via QR de uma matriz gaussiana (Saxe et al., 2013).
