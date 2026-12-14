# Projeto de referência: classificação de nós em grafo (GCN)

Pipeline offline de classificação semi-supervisionada de comunidades sobre um grafo de blocos estocásticos sintético, comparando uma `GCNConv` de duas camadas contra um baseline MLP sem estrutura de arestas.

## Como executar

```bash
python projects/graph_node_classification/train.py --epochs 60 --seed 42 --output runs
```

## Artefatos gerados

- `config.json`, `environment.json`, `manifest.json` (com SHA-256)
- `model.npz` (pesos da GCN)
- `metrics.json` (acurácia de teste/validação e comparação contra o baseline MLP)

## Limites

Os dados são gerados sinteticamente para validação determinística do fluxo GNN e não representam benchmarks de grafos reais. Veja [projects/README.md](../README.md).
