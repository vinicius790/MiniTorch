# `minitorch.nn.ssm_moe` — ALiBi, LayerScale e roteador MoE

Blocos auxiliares para SSM/MoE: LayerScale, viés ALiBi e roteador top-k.

| Nome | Tipo | Descrição |
|---|---|---|
| [`LayerScale`](#layerscale) | classe | Escala por canal aprendida: ``x * gamma`` (gamma inicia pequeno). |
| [`ALiBiPositionalBias`](#alibipositionalbias) | classe | Viés linear de atenção (ALiBi) com máscara causal embutida. |
| [`TopKRouter`](#topkrouter) | classe | Roteador de MoE: softmax sobre especialistas e seleção top-k. |

## Detalhes

### LayerScale

```python
LayerScale(dim: 'int', init_values: 'float' = 0.0001) -> 'None'
```

Escala por canal aprendida: ``x * gamma`` (gamma inicia pequeno).

### ALiBiPositionalBias

```python
ALiBiPositionalBias(num_heads: 'int') -> 'None'
```

Viés linear de atenção (ALiBi) com máscara causal embutida.

### TopKRouter

```python
TopKRouter(d_model: 'int', num_experts: 'int', top_k: 'int' = 2) -> 'None'
```

Roteador de MoE: softmax sobre especialistas e seleção top-k.
