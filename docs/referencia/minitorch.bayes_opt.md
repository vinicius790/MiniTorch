# `minitorch.bayes_opt` — Otimização bayesiana com Processos Gaussianos

Otimização bayesiana de hiperparâmetros com Processos Gaussianos em NumPy puro.

| Nome | Tipo | Descrição |
|---|---|---|
| [`SearchDimension`](#searchdimension) | classe | Especificação de uma dimensão do espaço de busca (contínua, inteira ou categórica). |
| [`latin_hypercube_sample`](#latin_hypercube_sample) | função | Amostragem estratificada Latin Hypercube em ``[0, 1]^(n_samples, n_dims)``. |
| [`GaussianProcessSurrogate`](#gaussianprocesssurrogate) | classe | Processo Gaussiano exato (kernels RBF e Matérn 5/2) via fatoração de Cholesky. |
| [`expected_improvement`](#expected_improvement) | função | Expected Improvement para maximização (0 seguro onde ``std == 0``). |
| [`upper_confidence_bound`](#upper_confidence_bound) | função | Aquisição Upper Confidence Bound ``mean + kappa * std``. |
| [`probability_of_improvement`](#probability_of_improvement) | função | Probability of Improvement para maximização (0 seguro onde ``std == 0``). |
| [`BayesianOptimizer`](#bayesianoptimizer) | classe | Otimizador bayesiano com interface ask-and-tell e ``optimize()`` em lote. |

## Detalhes

### SearchDimension

```python
SearchDimension()
```

Especificação de uma dimensão do espaço de busca (contínua, inteira ou categórica).

### latin_hypercube_sample

```python
latin_hypercube_sample(n_samples: int, n_dims: int, rng: Optional[np.random.Generator] = None) -> np.ndarray
```

Amostragem estratificada Latin Hypercube em ``[0, 1]^(n_samples, n_dims)``.

### GaussianProcessSurrogate

```python
GaussianProcessSurrogate(length_scale: float = 0.25, noise: float = 1e-06, kernel: str = 'matern52')
```

Processo Gaussiano exato (kernels RBF e Matérn 5/2) via fatoração de Cholesky.

### expected_improvement

```python
expected_improvement(mean: np.ndarray, std: np.ndarray, best_y: float, xi: float = 0.01) -> np.ndarray
```

Expected Improvement para maximização (0 seguro onde ``std == 0``).

### upper_confidence_bound

```python
upper_confidence_bound(mean: np.ndarray, std: np.ndarray, kappa: float = 2.0) -> np.ndarray
```

Aquisição Upper Confidence Bound ``mean + kappa * std``.

### probability_of_improvement

```python
probability_of_improvement(mean: np.ndarray, std: np.ndarray, best_y: float, xi: float = 0.01) -> np.ndarray
```

Probability of Improvement para maximização (0 seguro onde ``std == 0``).

### BayesianOptimizer

```python
BayesianOptimizer(space: Mapping[str, Any], mode: str = 'min', acquisition: str = 'ei', n_initial: int = 5, n_candidates: int = 256, fit_gp_hyperparams: bool = True, seed: Op...)
```

Otimizador bayesiano com interface ask-and-tell e ``optimize()`` em lote.
