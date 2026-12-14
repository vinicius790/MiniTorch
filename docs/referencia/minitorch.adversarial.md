# `minitorch.adversarial` — Ataques adversariais

Ataques adversariais por gradiente e avaliação de robustez.

| Nome | Tipo | Descrição |
|---|---|---|
| [`fgsm`](#fgsm) | função | Um passo de tamanho ``epsilon`` na direção do sinal do gradiente da perda. |
| [`pgd`](#pgd) | função | PGD com ``steps`` passos de tamanho ``alpha`` (padrão 2.5·ε/steps). |
| [`adversarial_accuracy`](#adversarial_accuracy) | função | Acurácia em exemplos atacados com ``"fgsm"`` ou ``"pgd"`` (kwargs vão ao ataque). |

## Detalhes

### fgsm

```python
fgsm(model: 'Model', x: 'Union[Tensor, np.ndarray]', y: 'np.ndarray', epsilon: 'float', loss_fn: 'LossFn' = <function cross_entropy>, clip: 'Optional[Tuple[float...)
```

Um passo de tamanho ``epsilon`` na direção do sinal do gradiente da perda.

### pgd

```python
pgd(model: 'Model', x: 'Union[Tensor, np.ndarray]', y: 'np.ndarray', epsilon: 'float', alpha: 'Optional[float]' = None, steps: 'int' = 10, norm: 'str' = 'linf',...)
```

PGD com ``steps`` passos de tamanho ``alpha`` (padrão 2.5·ε/steps).

### adversarial_accuracy

```python
adversarial_accuracy(model: 'Model', x: 'Union[Tensor, np.ndarray]', y: 'np.ndarray', attack: 'str' = 'pgd', **kwargs: 'object') -> 'float'
```

Acurácia em exemplos atacados com ``"fgsm"`` ou ``"pgd"`` (kwargs vão ao ataque).
