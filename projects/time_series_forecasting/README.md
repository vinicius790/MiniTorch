# Previsão de séries temporais com LSTM

Um LSTM aprende a prever o próximo valor a partir de uma janela de observações. O projeto compara o resultado com um baseline ingênuo que simplesmente repete o último valor observado.

```bash
python projects/time_series_forecasting/train.py --epochs 25 --seed 11 --output runs
```

A geração de dados é determinística e offline. Para dados temporais reais, não embaralhe observações entre treino e teste; use cortes cronológicos e considere `TimeSeriesSplit` com gap para impedir vazamento temporal.
