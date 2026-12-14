# `minitorch.batch_augment` — MixUp e CutMix em lotes

Aumentos de lote para classificação: MixUp e CutMix.

| Nome | Tipo | Descrição |
|---|---|---|
| [`BatchMixup`](#batchmixup) | classe | Mistura pares aleatórios por combinação convexa de entradas. |
| [`BatchCutMix`](#batchcutmix) | classe | Substitui uma região de cada imagem por outra imagem do mesmo lote. |
| [`mixed_loss`](#mixed_loss) | função | Calcula ``lambda * loss(pred, y_a) + (1-lambda) * loss(pred, y_b)``. |

## Detalhes

### BatchMixup

```python
BatchMixup(alpha: 'float' = 0.2, p: 'float' = 1.0, rng: 'Optional[np.random.Generator]' = None)
```

Mistura pares aleatórios por combinação convexa de entradas.

### BatchCutMix

```python
BatchCutMix(alpha: 'float' = 1.0, p: 'float' = 1.0, rng: 'Optional[np.random.Generator]' = None)
```

Substitui uma região de cada imagem por outra imagem do mesmo lote.

### mixed_loss

```python
mixed_loss(loss_fn: 'Callable[[Tensor, Any], Tensor]', prediction: 'Tensor', target_a: 'Any', target_b: 'Any', lam: 'float') -> 'Tensor'
```

Calcula ``lambda * loss(pred, y_a) + (1-lambda) * loss(pred, y_b)``.
