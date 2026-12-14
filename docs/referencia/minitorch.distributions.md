# `minitorch.distributions` — Distribuições de probabilidade

Distribuições de probabilidade diferenciáveis (estilo ``torch.distributions``).

| Nome | Tipo | Descrição |
|---|---|---|
| [`Distribution`](#distribution) | classe | Base das distribuições. |
| [`Normal`](#normal) | classe | Normal (gaussiana) N(loc, scale²). |
| [`LogNormal`](#lognormal) | classe | exp(X) com X ~ N(loc, scale²). |
| [`Uniform`](#uniform) | classe | Uniforme contínua em [low, high). |
| [`Exponential`](#exponential) | classe | Exponencial com taxa ``rate`` (média 1/rate). |
| [`Laplace`](#laplace) | classe | Laplace (exponencial dupla) com posição ``loc`` e escala ``scale``. |
| [`Gumbel`](#gumbel) | classe | Gumbel (valor extremo tipo I) — base do truque Gumbel-max/softmax. |
| [`Bernoulli`](#bernoulli) | classe | Bernoulli com ``probs`` (P(X=1)) **ou** ``logits`` (log-odds). |
| [`Categorical`](#categorical) | classe | Categórica sobre {0, …, K-1}; parâmetros na última dimensão. |
| [`OneHotCategorical`](#onehotcategorical) | classe | Categórica com amostras em codificação one-hot (``event_shape = (K,)``). |
| [`Independent`](#independent) | classe | Reinterpreta as últimas ``reinterpreted_batch_ndims`` dimensões de lote como dimensões de evento: ``Independent(Normal(mu, sigma), 1)`` é uma gaussiana diagonal multivariada (``log_prob`` soma sobre a última dimensão). |
| [`kl_divergence`](#kl_divergence) | função | KL(p ‖ q) analítica (diferenciável). Procura o par mais específico pela MRO. |
| [`register_kl`](#register_kl) | função | Decorador que registra ``fn(p, q)`` como KL(p ‖ q) para o par de tipos. |

## Detalhes

### Distribution

```python
Distribution(batch_shape: 'Tuple[int, ...]' = (), event_shape: 'Tuple[int, ...]' = ()) -> 'None'
```

Base das distribuições.

### Normal

```python
Normal(loc: 'ParamLike', scale: 'ParamLike') -> 'None'
```

Normal (gaussiana) N(loc, scale²).

### LogNormal

```python
LogNormal(loc: 'ParamLike', scale: 'ParamLike') -> 'None'
```

exp(X) com X ~ N(loc, scale²).

### Uniform

```python
Uniform(low: 'ParamLike', high: 'ParamLike') -> 'None'
```

Uniforme contínua em [low, high).

### Exponential

```python
Exponential(rate: 'ParamLike') -> 'None'
```

Exponencial com taxa ``rate`` (média 1/rate).

### Laplace

```python
Laplace(loc: 'ParamLike', scale: 'ParamLike') -> 'None'
```

Laplace (exponencial dupla) com posição ``loc`` e escala ``scale``.

### Gumbel

```python
Gumbel(loc: 'ParamLike', scale: 'ParamLike') -> 'None'
```

Gumbel (valor extremo tipo I) — base do truque Gumbel-max/softmax.

### Bernoulli

```python
Bernoulli(probs: 'Optional[ParamLike]' = None, logits: 'Optional[ParamLike]' = None) -> 'None'
```

Bernoulli com ``probs`` (P(X=1)) **ou** ``logits`` (log-odds).

### Categorical

```python
Categorical(probs: 'Optional[ParamLike]' = None, logits: 'Optional[ParamLike]' = None) -> 'None'
```

Categórica sobre {0, …, K-1}; parâmetros na última dimensão.

### OneHotCategorical

```python
OneHotCategorical(probs: 'Optional[ParamLike]' = None, logits: 'Optional[ParamLike]' = None) -> 'None'
```

Categórica com amostras em codificação one-hot (``event_shape = (K,)``).

### Independent

```python
Independent(base: 'Distribution', reinterpreted_batch_ndims: 'int') -> 'None'
```

Reinterpreta as últimas ``reinterpreted_batch_ndims`` dimensões de lote como dimensões de evento: ``Independent(Normal(mu, sigma), 1)`` é uma gaussiana diagonal multivariada (``log_prob`` soma sobre a última dimensão).

### kl_divergence

```python
kl_divergence(p: 'Distribution', q: 'Distribution') -> 'Tensor'
```

KL(p ‖ q) analítica (diferenciável). Procura o par mais específico pela MRO.

### register_kl

```python
register_kl(type_p: 'Type[Distribution]', type_q: 'Type[Distribution]') -> 'Callable'
```

Decorador que registra ``fn(p, q)`` como KL(p ‖ q) para o par de tipos.
