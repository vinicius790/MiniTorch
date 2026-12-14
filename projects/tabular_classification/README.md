# Classificação tabular com MLP

Exemplo de ponta a ponta usando `make_moons` (dados sintéticos reprodutíveis), divisão treino/validação/teste, `DataLoader`, `Trainer`, `EarlyStopping`, checkpoint e diretório de experimento auditável.

```bash
python projects/tabular_classification/train.py --epochs 40 --seed 42 --output runs
```

O relatório `metrics.json` inclui acurácia de teste, F1 macro, matriz de confusão e melhor época de validação. O checkpoint é salvo em NPZ sem pickle. Para dados próprios, adapte `load_numeric_csv`: as features devem ser numéricas, sem valores ausentes, e o alvo deve conter inteiros consecutivos iniciados em zero.
