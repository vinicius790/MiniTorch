# `minitorch.distillation` — Destilação e perdas contrastivas

Perdas de destilação e contrastivas (InfoNCE) compostas de ops diferenciáveis.

| Nome | Tipo | Descrição |
|---|---|---|
| [`info_nce_loss`](#info_nce_loss) | função | Perda InfoNCE com negativos no lote. |
| [`distillation_loss`](#distillation_loss) | função | Perda de destilação de conhecimento (Hinton et al.). |

## Detalhes

### info_nce_loss

```python
info_nce_loss(queries: 'Tensor', keys: 'Tensor', temperature: 'float' = 0.07, normalize: 'bool' = True) -> 'Tensor'
```

Perda InfoNCE com negativos no lote.

### distillation_loss

```python
distillation_loss(student_logits: 'Tensor', teacher_logits: 'Tensor', targets: 'Optional[Any]' = None, temperature: 'float' = 2.0, alpha: 'float' = 0.5) -> 'Tensor'
```

Perda de destilação de conhecimento (Hinton et al.).
