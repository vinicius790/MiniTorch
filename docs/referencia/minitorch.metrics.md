# `minitorch.metrics` — Métricas

Métricas de avaliação sobre Tensors ou arrays.

| Nome | Tipo | Descrição |
|---|---|---|
| [`accuracy`](#accuracy) | função | Fração de acertos; ``output`` pode ser logits (N, C) ou rótulos (N,). |
| [`top_k_accuracy`](#top_k_accuracy) | função | Fração de amostras cujo rótulo está entre os ``k`` maiores logits. |
| [`confusion_matrix`](#confusion_matrix) | função | Matriz (C, C): linhas = classe verdadeira, colunas = classe prevista. |
| [`precision_recall_f1`](#precision_recall_f1) | função | Precisão, revocação e F1 (``average``: 'macro', 'micro' ou 'none'). |
| [`mean_squared_error`](#mean_squared_error) | função | Erro quadrático médio. |
| [`mean_absolute_error`](#mean_absolute_error) | função | Erro absoluto médio. |
| [`r2_score`](#r2_score) | função | Coeficiente de determinação R² = 1 - SS_res / SS_tot. |
| [`balanced_accuracy`](#balanced_accuracy) | função | Média das revocações por classe (robusta a classes desbalanceadas). |
| [`matthews_corrcoef`](#matthews_corrcoef) | função | Coeficiente de correlação de Matthews (multiclasse, Gorodkin 2004): de -1 a 1. |
| [`cohen_kappa`](#cohen_kappa) | função | Concordância além do acaso: κ = (p_o − p_e) / (1 − p_e). |
| [`log_loss`](#log_loss) | função | Entropia cruzada média de probabilidades (N, C) — ou (N,) de P(classe 1). |
| [`classification_report`](#classification_report) | função | Tabela de texto com precisão, revocação, F1 e suporte por classe + médias. |
| [`roc_curve`](#roc_curve) | função | ``(fpr, tpr, limiares)`` para cada limiar distinto (decrescente), a partir de (0, 0). |
| [`roc_auc_score`](#roc_auc_score) | função | Área sob a curva ROC = P(score de um positivo > score de um negativo), com empates valendo 1/2 (estatística U de Mann-Whitney, via postos médios). |
| [`precision_recall_curve`](#precision_recall_curve) | função | ``(precisão, revocação, limiares)`` com limiares decrescentes. |
| [`average_precision_score`](#average_precision_score) | função | AP = Σ (R_n − R_{n−1})·P_n (área sob a curva PR, sem interpolação). |
| [`expected_calibration_error`](#expected_calibration_error) | função | ECE (Guo et al., 2017): média ponderada de \|acurácia − confiança\| por faixa de confiança. ``probs`` (N, C) ou (N,) com P(classe 1). |
| [`mean_absolute_percentage_error`](#mean_absolute_percentage_error) | função | Erro percentual absoluto médio (fração, não %). |
| [`explained_variance`](#explained_variance) | função | 1 − Var(y − ŷ)/Var(y) (ignora viés constante, ao contrário do R²). |
| [`perplexity`](#perplexity) | função | exp(cross-entropy média) de logits (..., V) contra índices (...). |
| [`edit_distance`](#edit_distance) | função | Distância de Levenshtein (inserção, remoção e substituição custam 1). |
| [`bleu_score`](#bleu_score) | função | BLEU de corpus (Papineni et al., 2002): média geométrica das precisões de n-gramas recortadas × penalidade de brevidade. |

## Detalhes

### accuracy

```python
accuracy(output: 'ArrayOrTensor', target: 'ArrayOrTensor') -> 'float'
```

Fração de acertos; ``output`` pode ser logits (N, C) ou rótulos (N,).

### top_k_accuracy

```python
top_k_accuracy(logits: 'ArrayOrTensor', target: 'ArrayOrTensor', k: 'int' = 5) -> 'float'
```

Fração de amostras cujo rótulo está entre os ``k`` maiores logits.

### confusion_matrix

```python
confusion_matrix(output: 'ArrayOrTensor', target: 'ArrayOrTensor', num_classes: 'Optional[int]' = None) -> 'np.ndarray'
```

Matriz (C, C): linhas = classe verdadeira, colunas = classe prevista.

### precision_recall_f1

```python
precision_recall_f1(output: 'ArrayOrTensor', target: 'ArrayOrTensor', num_classes: 'Optional[int]' = None, average: 'str' = 'macro') -> 'Dict[str, Any]'
```

Precisão, revocação e F1 (``average``: 'macro', 'micro' ou 'none').

### mean_squared_error

```python
mean_squared_error(pred: 'ArrayOrTensor', target: 'ArrayOrTensor') -> 'float'
```

Erro quadrático médio.

### mean_absolute_error

```python
mean_absolute_error(pred: 'ArrayOrTensor', target: 'ArrayOrTensor') -> 'float'
```

Erro absoluto médio.

### r2_score

```python
r2_score(pred: 'ArrayOrTensor', target: 'ArrayOrTensor') -> 'float'
```

Coeficiente de determinação R² = 1 - SS_res / SS_tot.

### balanced_accuracy

```python
balanced_accuracy(output: 'ArrayOrTensor', target: 'ArrayOrTensor', num_classes: 'Optional[int]' = None) -> 'float'
```

Média das revocações por classe (robusta a classes desbalanceadas).

### matthews_corrcoef

```python
matthews_corrcoef(output: 'ArrayOrTensor', target: 'ArrayOrTensor', num_classes: 'Optional[int]' = None) -> 'float'
```

Coeficiente de correlação de Matthews (multiclasse, Gorodkin 2004): de -1 a 1.

### cohen_kappa

```python
cohen_kappa(output: 'ArrayOrTensor', target: 'ArrayOrTensor', num_classes: 'Optional[int]' = None) -> 'float'
```

Concordância além do acaso: κ = (p_o − p_e) / (1 − p_e).

### log_loss

```python
log_loss(probs: 'ArrayOrTensor', target: 'ArrayOrTensor', eps: 'float' = 1e-15) -> 'float'
```

Entropia cruzada média de probabilidades (N, C) — ou (N,) de P(classe 1).

### classification_report

```python
classification_report(output: 'ArrayOrTensor', target: 'ArrayOrTensor', class_names: 'Optional[Sequence[str]]' = None, num_classes: 'Optional[int]' = None, digits: 'int' = 3) -> ...)
```

Tabela de texto com precisão, revocação, F1 e suporte por classe + médias.

### roc_curve

```python
roc_curve(scores: 'ArrayOrTensor', target: 'ArrayOrTensor') -> 'Tuple[np.ndarray, np.ndarray, np.ndarray]'
```

``(fpr, tpr, limiares)`` para cada limiar distinto (decrescente), a partir de (0, 0).

### roc_auc_score

```python
roc_auc_score(scores: 'ArrayOrTensor', target: 'ArrayOrTensor') -> 'float'
```

Área sob a curva ROC = P(score de um positivo > score de um negativo), com empates valendo 1/2 (estatística U de Mann-Whitney, via postos médios).

### precision_recall_curve

```python
precision_recall_curve(scores: 'ArrayOrTensor', target: 'ArrayOrTensor') -> 'Tuple[np.ndarray, np.ndarray, np.ndarray]'
```

``(precisão, revocação, limiares)`` com limiares decrescentes.

### average_precision_score

```python
average_precision_score(scores: 'ArrayOrTensor', target: 'ArrayOrTensor') -> 'float'
```

AP = Σ (R_n − R_{n−1})·P_n (área sob a curva PR, sem interpolação).

### expected_calibration_error

```python
expected_calibration_error(probs: 'ArrayOrTensor', target: 'ArrayOrTensor', n_bins: 'int' = 10) -> 'float'
```

ECE (Guo et al., 2017): média ponderada de |acurácia − confiança| por faixa de confiança. ``probs`` (N, C) ou (N,) com P(classe 1).

### mean_absolute_percentage_error

```python
mean_absolute_percentage_error(pred: 'ArrayOrTensor', target: 'ArrayOrTensor', eps: 'float' = 1e-12) -> 'float'
```

Erro percentual absoluto médio (fração, não %).

### explained_variance

```python
explained_variance(pred: 'ArrayOrTensor', target: 'ArrayOrTensor') -> 'float'
```

1 − Var(y − ŷ)/Var(y) (ignora viés constante, ao contrário do R²).

### perplexity

```python
perplexity(logits: 'ArrayOrTensor', target: 'ArrayOrTensor') -> 'float'
```

exp(cross-entropy média) de logits (..., V) contra índices (...).

### edit_distance

```python
edit_distance(a: 'Sequence[Any]', b: 'Sequence[Any]') -> 'int'
```

Distância de Levenshtein (inserção, remoção e substituição custam 1).

### bleu_score

```python
bleu_score(candidates: 'Sequence[Sequence[Any]]', references: 'Sequence[Sequence[Sequence[Any]]]', max_n: 'int' = 4, smooth: 'bool' = False) -> 'float'
```

BLEU de corpus (Papineni et al., 2002): média geométrica das precisões de n-gramas recortadas × penalidade de brevidade.
