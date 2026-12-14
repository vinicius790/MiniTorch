# Guia 15 — Adafactor e estado de otimizador eficiente em memória

`optim.Adafactor` reduz a memória de estado para parâmetros matriciais. Em vez de
manter um segundo momento do mesmo shape do parâmetro, mantém médias por linha e
por coluna e reconstrói uma aproximação fatorada. Vetores e escalares usam estado
não fatorado.

## 1. Exemplo mínimo

```python
import numpy as np
from minitorch import nn, optim
from minitorch.tensor import Tensor

weight = Tensor(np.random.default_rng(0).normal(size=(512, 1024)), requires_grad=True)
optimizer = optim.Adafactor(
    [weight], lr=1e-2, scale_parameter=True,
    relative_step=False, clip_threshold=1.0,
)
loss = (weight * weight).mean()
loss.backward()
optimizer.step()
```

## 2. Parâmetros importantes

| Parâmetro | Papel |
|---|---|
| `lr` | Taxa-base; pode ser combinada com `relative_step`. |
| `eps=(eps1, eps2)` | Estabilização do segundo momento e escala do parâmetro. |
| `clip_threshold` | Limita RMS da atualização. |
| `decay_rate` | Controla a evolução temporal do segundo momento. |
| `beta1` | Opcional; adiciona primeiro momento/momentum. |
| `weight_decay` | Decaimento desacoplado do peso. |
| `scale_parameter` | Escala a taxa pela RMS do parâmetro. |
| `relative_step` | Usa taxa com dependência no passo. |
| `warmup_init` | Aplica aquecimento à taxa relativa. |

## 3. Memória e escolha

Para uma matriz `m × n`, o estado fatorado ocupa aproximadamente `m+n`
valores em vez de `m×n` para o segundo momento. O ganho é maior em matrizes
amplas; em vetores, o estado não fatorado pode ser mais apropriado. Para matrizes
pequenas, compare tempo e qualidade empírica com AdamW: menor estado não implica
automaticamente convergência melhor.

## 4. Uso responsável

- Faça comparação com baseline usando as mesmas seeds, dados, batches e número
  de atualizações.
- Monitore perda e gradientes finitos; Adafactor rejeita gradientes NaN/Inf.
- Salve e restaure `state_dict()` junto dos parâmetros.
- Não copie hiperparâmetros de um modelo Transformer de larga escala sem
  recalibrar para a escala, batch e normalização do seu experimento.

## Referência

Shazeer & Stern, *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost*:
https://arxiv.org/abs/1804.04235
