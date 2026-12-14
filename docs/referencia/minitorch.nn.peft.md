# `minitorch.nn.peft` — Adaptadores PEFT (IA3, bottleneck)

PEFT extra: IA³ (Liu et al., 2022) e adaptador gargalo (Houlsby et al., 2019).

| Nome | Tipo | Descrição |
|---|---|---|
| [`IA3Linear`](#ia3linear) | classe | Envolve uma ``Linear`` congelada com um vetor de escala aprendido ``ia3_l``. |
| [`BottleneckAdapter`](#bottleneckadapter) | classe | Adaptador gargalo: ``x + up(silu(down(x)))``, com ``up`` zerado (identidade inicial). |
| [`trainable_parameter_summary`](#trainable_parameter_summary) | função | Resumo: ``trainable_params``, ``all_params`` e ``trainable_pct``. |

## Detalhes

### IA3Linear

```python
IA3Linear(base: 'Linear', is_feedforward: 'bool' = False) -> 'None'
```

Envolve uma ``Linear`` congelada com um vetor de escala aprendido ``ia3_l``.

### BottleneckAdapter

```python
BottleneckAdapter(d_model: 'int', bottleneck_dim: 'int' = 16) -> 'None'
```

Adaptador gargalo: ``x + up(silu(down(x)))``, com ``up`` zerado (identidade inicial).

### trainable_parameter_summary

```python
trainable_parameter_summary(model: 'Module') -> 'Dict[str, float]'
```

Resumo: ``trainable_params``, ``all_params`` e ``trainable_pct``.
