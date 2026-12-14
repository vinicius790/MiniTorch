# `minitorch.explain` — Explicabilidade

Explicabilidade: atribuição de importância às entradas via gradientes.

| Nome | Tipo | Descrição |
|---|---|---|
| [`saliency`](#saliency) | função | Gradiente do score da classe-alvo em relação à entrada (\|·\| por padrão). |
| [`input_x_gradient`](#input_x_gradient) | função | Entrada ⊙ gradiente do score da classe-alvo. |
| [`integrated_gradients`](#integrated_gradients) | função | Integrated Gradients com regra do trapézio em ``steps`` intervalos. |
| [`smoothgrad`](#smoothgrad) | função | Média da saliência sobre ``n_samples`` cópias com ruído gaussiano (desvio ``noise_level · (max − min)`` de cada amostra). |
| [`grad_cam`](#grad_cam) | função | Grad-CAM sobre a saída (N, K, h, w) de ``layer``. |
| [`occlusion`](#occlusion) | função | Mapa (N, H, W) com a queda média do score quando cada pixel é coberto por uma janela ``window × window`` preenchida com ``baseline``. |

## Detalhes

### saliency

```python
saliency(model: 'Model', x: 'Union[Tensor, np.ndarray]', target: 'Target' = None, absolute: 'bool' = True) -> 'np.ndarray'
```

Gradiente do score da classe-alvo em relação à entrada (|·| por padrão).

### input_x_gradient

```python
input_x_gradient(model: 'Model', x: 'Union[Tensor, np.ndarray]', target: 'Target' = None) -> 'np.ndarray'
```

Entrada ⊙ gradiente do score da classe-alvo.

### integrated_gradients

```python
integrated_gradients(model: 'Model', x: 'Union[Tensor, np.ndarray]', target: 'Target' = None, baseline: 'Optional[np.ndarray]' = None, steps: 'int' = 50, return_delta: 'bool' = ...)
```

Integrated Gradients com regra do trapézio em ``steps`` intervalos.

### smoothgrad

```python
smoothgrad(model: 'Model', x: 'Union[Tensor, np.ndarray]', target: 'Target' = None, n_samples: 'int' = 25, noise_level: 'float' = 0.15, absolute: 'bool' = True, rng: '...)
```

Média da saliência sobre ``n_samples`` cópias com ruído gaussiano (desvio ``noise_level · (max − min)`` de cada amostra).

### grad_cam

```python
grad_cam(model: 'Model', layer: 'Module', x: 'Union[Tensor, np.ndarray]', target: 'Target' = None, upsample: 'bool' = True, normalize: 'bool' = True) -> 'np.ndarray'
```

Grad-CAM sobre a saída (N, K, h, w) de ``layer``.

### occlusion

```python
occlusion(model: 'Model', x: 'Union[Tensor, np.ndarray]', target: 'Target' = None, window: 'int' = 3, stride: 'int' = 1, baseline: 'float' = 0.0) -> 'np.ndarray'
```

Mapa (N, H, W) com a queda média do score quando cada pixel é coberto por uma janela ``window × window`` preenchida com ``baseline``.
