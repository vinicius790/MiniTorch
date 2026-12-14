# ADR 0029 — Interoperabilidade opcional com Pandas e PyTorch

- **Status:** Aceito
- **Data:** 2026-12-14

## Contexto

Embora o núcleo do MiniTorch deva permanecer estritamente dependente apenas de NumPy (ADR-0001), fluxos reais de ciência de dados e pesquisa frequentemente recebem tabelas em `pandas.DataFrame` ou precisam validar gradientes e exportar pesos treinados para o ecossistema `torch` (GPU, TorchScript, ONNX).

## Decisão

Adicionar dois adaptadores opcionais com carregamento tardio (*lazy import*):

1. `minitorch.interop_pandas`: `DataFrameDataset`, `timeseries_from_dataframe`, `history_to_dataframe` e `report_to_dataframe` (extra `minitorch[pandas]`).
2. `minitorch.interop_torch`: `to_torch_tensor`, `from_torch_tensor`, `export_state_dict_to_torch`, `load_torch_state_dict`, `verify_forward_backward_parity`, `save_torch_checkpoint` e `load_torch_checkpoint` com `weights_only=True` (extra `minitorch[torch]`, além do grupo combinado `minitorch[interop]`).

## Consequências

- `import minitorch` nunca importa `pandas` nem `torch`; o runtime base continua 100% NumPy.
- O comando `python -m minitorch doctor` informa se `pandas` e `torch` estão disponíveis no ambiente.
- Testes unitários validam os contratos offline via dublês e executam testes reais condicionalmente quando os extras estão instalados.
