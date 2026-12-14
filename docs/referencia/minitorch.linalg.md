# `minitorch.linalg` — Álgebra linear diferenciável

Álgebra linear diferenciável (traço, solve, inversa, logdet, potência).

| Nome | Tipo | Descrição |
|---|---|---|
| [`trace`](#trace) | função | Traço de ``a`` (matriz quadrada). |
| [`solve`](#solve) | função | Resolve ``a @ x = b`` (``b`` vetor ou matriz). |
| [`inv`](#inv) | função | Inversa da matriz quadrada ``a``. |
| [`logdet`](#logdet) | função | Logaritmo do módulo do determinante de ``a``. |
| [`matrix_power`](#matrix_power) | função | ``a`` elevada ao inteiro ``n >= 0`` por multiplicações matriciais. |

## Detalhes

### trace

```python
trace(a: 'Tensor') -> 'Tensor'
```

Traço de ``a`` (matriz quadrada).

### solve

```python
solve(a: 'Tensor', b: 'Tensor') -> 'Tensor'
```

Resolve ``a @ x = b`` (``b`` vetor ou matriz).

### inv

```python
inv(a: 'Tensor') -> 'Tensor'
```

Inversa da matriz quadrada ``a``.

### logdet

```python
logdet(a: 'Tensor') -> 'Tensor'
```

Logaritmo do módulo do determinante de ``a``.

### matrix_power

```python
matrix_power(a: 'Tensor', n: 'int') -> 'Tensor'
```

``a`` elevada ao inteiro ``n >= 0`` por multiplicações matriciais.
