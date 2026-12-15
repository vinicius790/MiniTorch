# Bancada multi-domínio da tríade NumPy + Pandas + PyTorch

Projeto de referência unificado que exercita a tríade completa **NumPy + Pandas + PyTorch**
em 5 domínios do MiniTorch dentro de uma única execução reprodutível do `ExperimentRun` com
artefatos verificados por SHA-256.

## Os 5 fluxos integrados

1. **`tabular`** — Tabular, calibração, predição conforme e quantização `int8`:
   usa `TriadSession.prepare_tabular`, `FTTransformer`, `TemperatureScaler`,
   `SplitConformalClassifier`, `quantization_report_to_dataframe`,
   `conformal_audit_to_dataframe`, `evaluate_dataframe_drift`,
   `session.analyze_predictions` e auditoria opcional de paridade em PyTorch.
2. **`timeseries`** — Previsão em painel multi-entidade:
   gera painel com 3 sensores, constrói janelas com `timeseries_from_dataframe`, treina
   `RevIN` + `DLinear`, exporta previsões via `forecast_to_dataframe`, calcula `smape` e
   `mase` e audita paridade opcional do `DLinear` no PyTorch.
3. **`graph_egnn`** — Grafos e geometria 3D equivariante:
   converte `nodes_df` e `edges_df` (com coordenadas 3D) por `graph_from_dataframes`,
   executa `GCNConv` + `EGNNLayer`, verifica equivariância exata `E(3)` sob rotação
   ortogonal e translação e exporta o dicionário via `graph_to_torch_dict` (opcional).
4. **`pinn_bayesopt`** — PINNs, otimização bayesiana e fita de autograd:
   ajusta a taxa de aprendizado com `BayesianOptimizer` (`bayes_opt_to_dataframe`), resolve
   Poisson 1D com `PINNNet` + `PINNSolver`, exporta campo e derivadas com
   `pinn_solution_to_dataframe`, inspeciona o grafo com `autograd_tape_to_dataframe` e
   valida `forward_jet` via `verify_pinn_jet_vs_torch_autograd` (opcional).
5. **`alignment_rl`** — Alinhamento por preferências (DPO) e controle (PPO):
   tokeniza pares com `preference_dataframe_to_batches`, otimiza `dpo_loss`, gera relatório
   via `alignment_audit_to_dataframe`, treina `PPO` em `CartPole`, registra transições com
   `rl_rollout_to_dataframe` e exporta a política via `export_rl_policy_to_torch` (opcional).

## Execução offline e extras opcionais

A bancada funciona sem dependências externas além do NumPy e ativa automaticamente os
adaptadores reais quando os extras opcionais estão instalados:

- **Núcleo 100% NumPy (offline):** usa um `DataFrame` duck-typed leve integrado para executar
  todos os adaptadores de `interop_pandas`, `interop_domains` e `interop_hub`, registrando
  `pandas_used: false` e `torch_used: false`.
- **Extra `[pandas]`:** substitui automaticamente o dublê por `pandas.DataFrame` real em
  todos os 5 fluxos (`pandas_used: true`).
- **Extra `[torch]` + `--export-torch`:** ativa conversão estendida e auditoria de paridade
  (`TriadSession.audit_parity`), exportação de grafo (`graph_to_torch_dict`), validação de
  segunda ordem da PINN (`verify_pinn_jet_vs_torch_autograd`) e exportação da política PPO
  (`export_rl_policy_to_torch`), registrando `torch_used: true`. Se `torch` não estiver
  instalado, a etapa é ignorada de forma segura (`torch_used: false`).

Instalação opcional dos extras na raiz do repositório:

```bash
python -m pip install -e ".[pandas]"
python -m pip install -e ".[torch]"
python -m pip install -e ".[interop]"
```

## Exemplos de uso via CLI

Execução completa nos 5 domínios:

```bash
python projects/triad_multidomain_workbench/train.py --epochs 8 --seed 42 --output runs
```

Execução de um subconjunto específico de domínios:

```bash
python projects/triad_multidomain_workbench/train.py \
  --epochs 5 \
  --seed 7 \
  --tasks tabular graph_egnn pinn_bayesopt \
  --output runs
```

Execução com exportação e verificação no PyTorch (quando instalado):

```bash
python projects/triad_multidomain_workbench/train.py \
  --epochs 8 \
  --seed 42 \
  --export-torch \
  --output runs
```

Ajuda completa dos argumentos:

```bash
python projects/triad_multidomain_workbench/train.py --help
```

## Artefatos registrados com SHA-256

Cada execução cria um diretório isolado gerenciado por `ExperimentRun` contendo:

- `config.json`: hiperparâmetros, lista de tarefas executadas e sinalizadores da tríade.
- `environment.json`: retrato do ambiente Python/NumPy/SO.
- `manifest.json`: manifesto final com `status: "completed"`, tamanho e SHA-256 de cada
  arquivo registrado.
- `capabilities.json`: saída de `ecosystem_capabilities()` enriquecida com `pandas_used` e
  `torch_used`.
- `metrics.json`: métricas detalhadas de cada um dos domínios executados.
- `summary.json`: resumo consolidado dos eventos de `TriadSession` e indicadores-chave.

## Limites e escopo

Os dados sintéticos permitem validar todos os 5 domínios offline em CPU sem downloads externos
ou credenciais. A bancada serve como referência de engenharia e prototipagem reprodutível,
não substituindo validação específica de domínio em produção. Veja também
[projects/README.md](../README.md).
