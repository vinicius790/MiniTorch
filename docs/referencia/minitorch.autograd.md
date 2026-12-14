# `minitorch.autograd` — Ferramentas de autograd

Ferramentas de autograd: ``grad`` funcional, gradiente numérico e ``gradcheck``.

| Nome | Tipo | Descrição |
|---|---|---|
| [`Function`](#function) | classe | Nó da fita de autograd. |
| [`GradcheckError`](#gradcheckerror) | classe | Gradiente analítico e numérico divergiram. |
| [`grad`](#grad) | função | Calcula d(outputs)/d(inputs) **sem** acumular em ``.grad``. |
| [`numerical_grad`](#numerical_grad) | função | Gradiente de ``f`` (escalar) em ``x`` por diferenças centrais. |
| [`gradcheck`](#gradcheck) | função | Confere o gradiente de ``fn(*inputs)`` contra diferenças centrais. |
| [`vjp`](#vjp) | função | Produto vetor-Jacobiano ``vᵀ·J``: devolve ``(fn(x), vᵀ J)`` com um único backward. |
| [`jacobian`](#jacobian) | função | Jacobiano exato ``J[saída..., entrada...] = ∂fn(x)[saída] / ∂x[entrada]``. |
| [`hessian`](#hessian) | função | Hessiana de uma função escalar. |
| [`hvp`](#hvp) | função | Produto Hessiana-vetor ``H(x)·v`` sem montar a Hessiana. |
| [`detect_anomaly`](#detect_anomaly) | função | Contexto de depuração: ``with detect_anomaly(): loss.backward()``. |
| [`set_detect_anomaly`](#set_detect_anomaly) | classe | Liga/desliga a detecção de anomalias (contexto ou chamada direta). |
| [`is_anomaly_enabled`](#is_anomaly_enabled) | função | True dentro de ``autograd.detect_anomaly()``. |

## Detalhes

### Function

```python
Function(*parents: 'Tensor') -> 'None'
```

Nó da fita de autograd.

### GradcheckError

```python
GradcheckError
```

Gradiente analítico e numérico divergiram.

### grad

```python
grad(outputs: 'Tensor', inputs: 'Union[Tensor, Sequence[Tensor]]', grad_outputs: 'Optional[Union[Tensor, np.ndarray, float]]' = None, allow_unused: 'bool' = Fals...)
```

Calcula d(outputs)/d(inputs) **sem** acumular em ``.grad``.

### numerical_grad

```python
numerical_grad(f: 'Callable[[np.ndarray], float]', x: 'np.ndarray', eps: 'float' = 1e-06) -> 'np.ndarray'
```

Gradiente de ``f`` (escalar) em ``x`` por diferenças centrais.

### gradcheck

```python
gradcheck(fn: 'Callable[..., Tensor]', inputs: 'Sequence[Tensor]', eps: 'float' = 1e-06, atol: 'float' = 1e-05, rtol: 'float' = 0.001, seed: 'int' = 0, raise_exceptio...)
```

Confere o gradiente de ``fn(*inputs)`` contra diferenças centrais.

### vjp

```python
vjp(fn: 'Callable[[Tensor], Tensor]', x: 'Union[Tensor, np.ndarray]', v: 'Union[np.ndarray, float]') -> 'Tuple[np.ndarray, np.ndarray]'
```

Produto vetor-Jacobiano ``vᵀ·J``: devolve ``(fn(x), vᵀ J)`` com um único backward.

### jacobian

```python
jacobian(fn: 'Callable[[Tensor], Tensor]', x: 'Union[Tensor, np.ndarray]') -> 'np.ndarray'
```

Jacobiano exato ``J[saída..., entrada...] = ∂fn(x)[saída] / ∂x[entrada]``.

### hessian

```python
hessian(fn: 'Callable[[Tensor], Tensor]', x: 'Union[Tensor, np.ndarray]', eps: 'float' = 1e-05) -> 'np.ndarray'
```

Hessiana de uma função escalar.

### hvp

```python
hvp(fn: 'Callable[[Tensor], Tensor]', x: 'Union[Tensor, np.ndarray]', v: 'Union[Tensor, np.ndarray]', eps: 'float' = 1e-05) -> 'np.ndarray'
```

Produto Hessiana-vetor ``H(x)·v`` sem montar a Hessiana.

### detect_anomaly

```python
detect_anomaly(check_forward: 'bool' = False) -> 'set_detect_anomaly'
```

Contexto de depuração: ``with detect_anomaly(): loss.backward()``.

### set_detect_anomaly

```python
set_detect_anomaly(mode: 'bool' = True, check_forward: 'bool' = False) -> 'None'
```

Liga/desliga a detecção de anomalias (contexto ou chamada direta).

### is_anomaly_enabled

```python
is_anomaly_enabled() -> 'bool'
```

True dentro de ``autograd.detect_anomaly()``.
