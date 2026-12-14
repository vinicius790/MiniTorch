# `minitorch.evaluation` — Ranking, drift e equidade

Métricas de avaliação: ranking, calibração, deriva de dados e justiça.

| Nome | Tipo | Descrição |
|---|---|---|
| [`ndcg_score`](#ndcg_score) | função | Calcula o NDCG@k médio; retorna 0.0 se todas as relevâncias forem zero. |
| [`mean_reciprocal_rank`](#mean_reciprocal_rank) | função | Calcula o MRR: média de 1/posição do primeiro item relevante (>0). |
| [`brier_score`](#brier_score) | função | Calcula o Brier score, binário (1D) ou multiclasse (2D, alvos inteiros ou one-hot). |
| [`psi_score`](#psi_score) | função | Calcula o Population Stability Index com bins por quantis da referência. |
| [`wasserstein_1d`](#wasserstein_1d) | função | Calcula a distância de Wasserstein-1 exata entre duas amostras 1D. |
| [`demographic_parity_difference`](#demographic_parity_difference) | função | Diferença máxima entre taxas de predição positiva dos grupos. |
| [`equalized_odds_difference`](#equalized_odds_difference) | função | Maior diferença entre grupos em TPR ou FPR (grupos sem a classe são ignorados). |

## Detalhes

### ndcg_score

```python
ndcg_score(y_true, y_score, k=None) -> 'float'
```

Calcula o NDCG@k médio; retorna 0.0 se todas as relevâncias forem zero.

### mean_reciprocal_rank

```python
mean_reciprocal_rank(y_true, y_score) -> 'float'
```

Calcula o MRR: média de 1/posição do primeiro item relevante (>0).

### brier_score

```python
brier_score(probs, targets) -> 'float'
```

Calcula o Brier score, binário (1D) ou multiclasse (2D, alvos inteiros ou one-hot).

### psi_score

```python
psi_score(reference, current, bins: 'int' = 10, eps: 'float' = 1e-06) -> 'float'
```

Calcula o Population Stability Index com bins por quantis da referência.

### wasserstein_1d

```python
wasserstein_1d(u, v) -> 'float'
```

Calcula a distância de Wasserstein-1 exata entre duas amostras 1D.

### demographic_parity_difference

```python
demographic_parity_difference(y_pred, sensitive) -> 'float'
```

Diferença máxima entre taxas de predição positiva dos grupos.

### equalized_odds_difference

```python
equalized_odds_difference(y_true, y_pred, sensitive) -> 'float'
```

Maior diferença entre grupos em TPR ou FPR (grupos sem a classe são ignorados).
