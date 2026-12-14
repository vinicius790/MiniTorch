# Projeto de referência: detecção de anomalias com Autoencoder

Pipeline offline não supervisionado que treina um `Autoencoder` apenas sobre uma variedade normal de baixa dimensão, calibra o limiar por quantil na validação e avalia a detecção de anomalias fora do subespaço com `roc_auc_score`.

## Como executar

```bash
python projects/anomaly_autoencoder/train.py --epochs 30 --seed 42 --output runs
```

## Artefatos gerados

- `config.json`, `environment.json`, `manifest.json` (com SHA-256)
- `model.npz` (pesos do Autoencoder)
- `metrics.json` (ROC-AUC, limiar, F1 e comparação com baseline de distância ao centróide)

## Limites

Os dados são sintéticos e servem para demonstrar o fluxo completo de detecção não supervisionada. Veja [projects/README.md](../README.md).
