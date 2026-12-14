# Pipeline tabular com FT-Transformer, calibração, conformal e interop opcional

Projeto de referência ponta a ponta que combina features tabulares mistas (4 numéricas e 2
categóricas) com deriva sutil de covariáveis em teste, treino de `FTTransformer` com `AdamW`,
calibração pós-hoc por `TemperatureScaler`, conjuntos de predição com garantia marginal via
`SplitConformalClassifier`, diagnóstico de fluxo de gradientes (`gradient_flow_report`) e
auditoria de deriva (`psi_score` e `wasserstein_1d`).

## Execução com e sem extras `[pandas]` e `[torch]`

O pipeline funciona nos dois ambientes sem exigir dependências externas no núcleo:

- **Núcleo 100% NumPy (sem extras):** executa o fluxo completo usando padronização sem
  vazamento em NumPy, `TensorDataset`, `FTTransformer`, `TemperatureScaler`,
  `SplitConformalClassifier`, `diagnostics.gradient_flow_report`, `evaluation.psi_score` e
  `ExperimentRun`, registrando `pandas_used: false` e `torch_used: false`.
- **Com `minitorch[pandas]` instalado:** constrói `pandas.DataFrame` reais (ou lê `--csv`
  via `pandas.read_csv`), ativa `DataFramePreprocessor` / `DataFrameDataset` e
  `evaluate_dataframe_drift` (quando disponíveis) e converte o histórico com
  `history_to_dataframe`, registrando `pandas_used: true`.
- **Com `minitorch[torch]` instalado e `--export-torch`:** salva `model.pt` compatível com
  `torch.load(..., weights_only=True)`, converte a cabeça de classificação com
  `convert_module_to_torch` (ou `export_state_dict_to_torch`), verifica paridade numérica
  forward/backward e mede latência relativa contra o PyTorch (`torch_used: true`).

Instalação opcional dos extras na raiz do repositório:

```bash
python -m pip install -e ".[pandas]"
python -m pip install -e ".[torch]"
python -m pip install -e ".[interop]"
```

## Comandos CLI

Execução padrão (dados sintéticos reprodutíveis com deriva em teste):

```bash
python projects/pandas_torch_tabular_pipeline/train.py --epochs 20 --seed 42 --output runs
```

Com exportação e validação no PyTorch (quando instalado) e nível conforme customizado:

```bash
python projects/pandas_torch_tabular_pipeline/train.py \
  --epochs 20 \
  --seed 42 \
  --learning-rate 0.01 \
  --alpha 0.15 \
  --export-torch \
  --output runs
```

Com CSV próprio (colunas numéricas e categóricas, alvo em `target` ou na última coluna):

```bash
python projects/pandas_torch_tabular_pipeline/train.py --csv dados.csv --epochs 20 --output runs
```

Para comparar latência e paridade numérica entre MiniTorch e PyTorch em múltiplas arquiteturas,
consulte também [`benchmarks/compare_pytorch.py`](../../benchmarks/compare_pytorch.py).

## Artefatos SHA-256 gerados

Cada execução cria uma pasta isolada via `ExperimentRun` contendo:

- `config.json`: hiperparâmetros, colunas, cardinalidades e sinalizadores de interop.
- `environment.json`: snapshot do ambiente Python/NumPy/SO.
- `manifest.json`: manifesto final com `status: "completed"`, tamanho em bytes e hash SHA-256.
- `model.npz`: pesos do `FTTransformer` sem pickle.
- `metrics.json`: acurácia, F1 macro, temperatura calibrada, Brier/ECE, cobertura conforme,
  resumo de fluxo de gradientes, resumo de deriva e bloco `torch_export`.
- `drift_report.json`: PSI e distância de Wasserstein-1 por coluna numérica entre treino e teste.
- `model.pt` *(opcional)*: checkpoint PyTorch gravado quando `--export-torch` e `torch` estão
  ativos.

## Limites

Os dados sintéticos validam o pipeline offline em CPU sem downloads externos e demonstram
calibração, predição conforme e monitoramento de deriva sob condições controladas. Este
exemplo tem finalidade educacional e de prototipagem e não constitui certificação para
uso clínico, financeiro ou de produção crítica. Veja [projects/README.md](../README.md).
