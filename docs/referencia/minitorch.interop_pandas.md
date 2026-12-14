# `minitorch.interop_pandas` — Interoperabilidade opcional com Pandas

Interoperabilidade opcional com Pandas (DataFrames tabulares, séries e relatórios).

| Nome | Tipo | Descrição |
|---|---|---|
| [`DataFrameDataset`](#dataframedataset) | classe | Dataset vetorizado a partir de um ``pandas.DataFrame`` para ``DataLoader``. |
| [`timeseries_from_dataframe`](#timeseries_from_dataframe) | função | Constrói janelas deslizantes ``(X, Y)`` de séries temporais a partir de um DataFrame. |
| [`history_to_dataframe`](#history_to_dataframe) | função | Converte o histórico de treino do ``Trainer`` em um ``pandas.DataFrame`` com ``epoch``. |
| [`report_to_dataframe`](#report_to_dataframe) | função | Converte relatórios do MiniTorch (diagnóstico, fairness, BayesOpt) em ``DataFrame``. |

## Detalhes

### DataFrameDataset

```python
DataFrameDataset(df: Any, feature_cols: Optional[Sequence[str]] = None, target_col: Optional[str] = None, cat_cols: Sequence[str] = (), category_maps: Optional[Mapping[str, ...)
```

Dataset vetorizado a partir de um ``pandas.DataFrame`` para ``DataLoader``.

### timeseries_from_dataframe

```python
timeseries_from_dataframe(df: Any, value_cols: Sequence[str], seq_len: int, pred_len: int, stride: int = 1, time_col: Optional[str] = None, dtype: Optional[Any] = None) -> TensorDataset
```

Constrói janelas deslizantes ``(X, Y)`` de séries temporais a partir de um DataFrame.

### history_to_dataframe

```python
history_to_dataframe(history: Mapping[str, Sequence[float]], *, pandas_module: Any = None) -> Any
```

Converte o histórico de treino do ``Trainer`` em um ``pandas.DataFrame`` com ``epoch``.

### report_to_dataframe

```python
report_to_dataframe(records: Union[Sequence[Mapping[str, Any]], Mapping[str, Any]], *, pandas_module: Any = None) -> Any
```

Converte relatórios do MiniTorch (diagnóstico, fairness, BayesOpt) em ``DataFrame``.
