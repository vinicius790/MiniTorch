# Projetos de referência do MiniTorch

Esta pasta contém projetos completos e executáveis, não apenas fragmentos de API. Cada projeto:

1. pode ser executado isoladamente com Python;
2. usa apenas NumPy e o MiniTorch no caminho principal (dependências opcionais são declaradas no próprio projeto);
3. oferece uma função `run(...)` para experimentação programática e uma CLI para uso direto;
4. registra configuração, ambiente e resultados em uma pasta de execução;
5. grava artefatos sem pickle e registra tamanho/SHA-256 no manifesto do experimento;
6. fixa sementes e expõe os hiperparâmetros importantes.

## Matriz dos projetos

| Projeto | Problema | Componentes MiniTorch | Comando rápido |
|---|---|---|---|
| `tabular_classification` | Classificação não linear | MLP, DataLoader, Trainer, EarlyStopping, checkpoint | `python projects/tabular_classification/train.py` |
| `image_classification` | Classificação de imagens pequenas | CNN, Conv2d, pooling, Trainer | `python projects/image_classification/train.py` |
| `time_series_forecasting` | Previsão de próximo valor | LSTM, BPTT, Trainer, baseline ingênuo | `python projects/time_series_forecasting/train.py` |
| `char_language_model` | Modelo autoregressivo pequeno | tokenizer de caracteres, dataset LM, GPT, geração | `python projects/char_language_model/train.py` |
| `reinforcement_learning_gridworld` | Controle sequencial discreto | ambiente GridWorld, Q-learning, avaliação | `python projects/reinforcement_learning_gridworld/train.py` |
| `graph_node_classification` | Classificação semi-supervisionada de nós | grafo sintético, GCNConv, baseline MLP | `python projects/graph_node_classification/train.py` |
| `anomaly_autoencoder` | Detecção não supervisionada de anomalias | Autoencoder, limiar por quantil, ROC-AUC | `python projects/anomaly_autoencoder/train.py` |
| `pandas_torch_tabular_pipeline` | Pipeline tabular calibrado + ponte Pandas/PyTorch | FTTransformer, TemperatureScaler, Conformal, Drift, ponte PyTorch | `python projects/pandas_torch_tabular_pipeline/train.py` |
| `triad_multidomain_workbench` | Bancada unificada nos domínios da tríade | TriadSession, FTTransformer, DLinear/RevIN, GCN/EGNN, PINN+BayesOpt, DPO+PPO | `python projects/triad_multidomain_workbench/train.py` |

## Instalação e execução

Na raiz do repositório:

```bash
python -m pip install -e .
python projects/tabular_classification/train.py --help
python projects/tabular_classification/train.py --epochs 40 --seed 42 --output runs
```

Sem instalação editável, os scripts acrescentam `src/` ao caminho de importação quando executados a partir do checkout.

## Estrutura de uma execução

Cada execução cria uma pasta com `config.json`, `environment.json`, `manifest.json` e os artefatos próprios do experimento. O `manifest.json` lista os arquivos explicitamente registrados e seus hashes SHA-256. Pastas de execução são saídas do usuário e não são incluídas no pacote-fonte.

## Limites de interpretação

Os datasets sintéticos são usados para validar o pipeline sem downloads, credenciais ou dependências de terceiros. Eles demonstram o fluxo de trabalho e não substituem avaliação em datasets representativos do problema de pesquisa. Os projetos são referências educacionais/de prototipagem CPU; não constituem certificação de uso clínico, financeiro, industrial ou de produção crítica.
