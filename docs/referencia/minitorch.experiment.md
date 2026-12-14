# `minitorch.experiment` — Diretórios offline de experimentos

Diretórios de experimento offline, com configuração e proveniência auditáveis.

| Nome | Tipo | Descrição |
|---|---|---|
| [`ExperimentRun`](#experimentrun) | classe | Uma execução isolada com configuração, ambiente e manifesto de artefatos. |

## Detalhes

### ExperimentRun

```python
ExperimentRun(root: 'Union[str, os.PathLike]', name: 'str', config: 'Optional[Dict[str, Any]]' = None, seed: 'Optional[int]' = None, *, run_id: 'Optional[str]' = None, ex...)
```

Uma execução isolada com configuração, ambiente e manifesto de artefatos.
