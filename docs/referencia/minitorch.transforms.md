# `minitorch.transforms` — Transformações de dados

Transformações de dados por amostra (estilo ``torchvision.transforms``), em NumPy.

| Nome | Tipo | Descrição |
|---|---|---|
| [`Compose`](#compose) | classe | Aplica as transformações em sequência. |
| [`Lambda`](#lambda) | classe | Envolve uma função qualquer. |
| [`Normalize`](#normalize) | classe | (x - mean) / std, com mean/std escalares ou um por canal (eixo 0). |
| [`Reshape`](#reshape) | classe | Muda o shape da amostra (ex.: 784 → (1, 28, 28)). |
| [`RandomHorizontalFlip`](#randomhorizontalflip) | classe | Espelha a imagem horizontalmente com probabilidade ``p``. |
| [`RandomVerticalFlip`](#randomverticalflip) | classe | Espelha a imagem verticalmente com probabilidade ``p``. |
| [`RandomRotation90`](#randomrotation90) | classe | Gira por um múltiplo aleatório de 90° (imagens quadradas). |
| [`RandomCrop`](#randomcrop) | classe | Recorte aleatório de ``size`` após preencher ``padding`` zeros nas bordas. |
| [`GaussianNoise`](#gaussiannoise) | classe | Soma ruído gaussiano N(0, std²). |
| [`RandomErasing`](#randomerasing) | classe | Cutout (DeVries & Taylor, 2017): apaga um retângulo aleatório com prob. ``p``. |

## Detalhes

### Compose

```python
Compose(transforms: 'Sequence[Callable[[Any], Any]]') -> 'None'
```

Aplica as transformações em sequência.

### Lambda

```python
Lambda(fn: 'Callable[[Any], Any]') -> 'None'
```

Envolve uma função qualquer.

### Normalize

```python
Normalize(mean: 'Union[float, Sequence[float]]', std: 'Union[float, Sequence[float]]') -> 'None'
```

(x - mean) / std, com mean/std escalares ou um por canal (eixo 0).

### Reshape

```python
Reshape(shape: 'Sequence[int]') -> 'None'
```

Muda o shape da amostra (ex.: 784 → (1, 28, 28)).

### RandomHorizontalFlip

```python
RandomHorizontalFlip(p: 'float' = 0.5, rng: 'Generator' = None) -> 'None'
```

Espelha a imagem horizontalmente com probabilidade ``p``.

### RandomVerticalFlip

```python
RandomVerticalFlip(p: 'float' = 0.5, rng: 'Generator' = None) -> 'None'
```

Espelha a imagem verticalmente com probabilidade ``p``.

### RandomRotation90

```python
RandomRotation90(rng: 'Generator' = None) -> 'None'
```

Gira por um múltiplo aleatório de 90° (imagens quadradas).

### RandomCrop

```python
RandomCrop(size: 'Union[int, Tuple[int, int]]', padding: 'int' = 0, rng: 'Generator' = None) -> 'None'
```

Recorte aleatório de ``size`` após preencher ``padding`` zeros nas bordas.

### GaussianNoise

```python
GaussianNoise(std: 'float' = 0.1, rng: 'Generator' = None) -> 'None'
```

Soma ruído gaussiano N(0, std²).

### RandomErasing

```python
RandomErasing(p: 'float' = 0.5, scale: 'Tuple[float, float]' = (0.02, 0.2), value: 'float' = 0.0, rng: 'Generator' = None) -> 'None'
```

Cutout (DeVries & Taylor, 2017): apaga um retângulo aleatório com prob. ``p``.
