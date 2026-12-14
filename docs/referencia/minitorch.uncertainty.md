# `minitorch.uncertainty` — Calibração e predição conforme

Quantificação de incerteza: temperature scaling e predição conforme.

| Nome | Tipo | Descrição |
|---|---|---|
| [`TemperatureScaler`](#temperaturescaler) | classe | Calibra logits dividindo-os por uma temperatura T = exp(log_temp) > 0. |
| [`SplitConformalClassifier`](#splitconformalclassifier) | classe | Classificador conforme dividido com score ``1 - p(classe verdadeira)``. |

## Detalhes

### TemperatureScaler

```python
TemperatureScaler() -> 'None'
```

Calibra logits dividindo-os por uma temperatura T = exp(log_temp) > 0.

### SplitConformalClassifier

```python
SplitConformalClassifier(alpha: 'float' = 0.1) -> 'None'
```

Classificador conforme dividido com score ``1 - p(classe verdadeira)``.
