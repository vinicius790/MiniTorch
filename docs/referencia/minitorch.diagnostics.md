# `minitorch.diagnostics` — Diagnóstico de modelos

Diagnósticos de treino: fluxo de gradientes e estatísticas de ativações.

| Nome | Tipo | Descrição |
|---|---|---|
| [`gradient_flow_report`](#gradient_flow_report) | função | Relatório por parâmetro: normas, razão atualização/peso e status. |
| [`activation_stats`](#activation_stats) | função | Executa o forward com hooks temporários e coleta estatísticas das folhas. |

## Detalhes

### gradient_flow_report

```python
gradient_flow_report(model, lr=0.001, vanishing_threshold=1e-07, exploding_threshold=100.0)
```

Relatório por parâmetro: normas, razão atualização/peso e status.

### activation_stats

```python
activation_stats(model, *inputs)
```

Executa o forward com hooks temporários e coleta estatísticas das folhas.
