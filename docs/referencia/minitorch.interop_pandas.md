# `minitorch.interop_pandas` — Interoperabilidade opcional com Pandas

Interoperabilidade opcional com Pandas para dados tabulares, séries e auditoria.

| Nome | Tipo | Descrição |
|---|---|---|
| [`DataFramePreprocessor`](#dataframepreprocessor) | classe | Pré-processador tabular com estado e zero vazamento entre treino e inferência. |
| [`DataFrameDataset`](#dataframedataset) | classe | Dataset vetorizado a partir de um ``pandas.DataFrame`` para ``DataLoader``. |
| [`split_dataframe`](#split_dataframe) | função | Divide um DataFrame em ``(train_df, val_df, test_df)`` sem vazamento via ``.iloc``. |
| [`add_lag_rolling_features`](#add_lag_rolling_features) | função | Cria atributos estritamente causais de defasagem e janelas móveis sem vazamento futuro. |
| [`timeseries_from_dataframe`](#timeseries_from_dataframe) | função | Constrói janelas deslizantes ``(X, Y)`` de séries temporais a partir de um DataFrame. |
| [`evaluate_dataframe_drift`](#evaluate_dataframe_drift) | função | Produz um painel de deriva de dados por coluna entre referência e produção. |
| [`fairness_dataframe_report`](#fairness_dataframe_report) | função | Gera relatório tabular de auditoria de justiça algorítmica por grupo sensível. |
| [`experiment_runs_to_dataframe`](#experiment_runs_to_dataframe) | função | Compila subdiretórios do :class:`minitorch.experiment.ExperimentRun` em um leaderboard. |
| [`history_to_dataframe`](#history_to_dataframe) | função | Converte o histórico de treino do ``Trainer`` em um ``DataFrame`` com ``epoch``. |
| [`report_to_dataframe`](#report_to_dataframe) | função | Converte relatórios do MiniTorch (diagnóstico, fairness, BayesOpt) em ``DataFrame``. |

## Detalhes

### DataFramePreprocessor

```python
DataFramePreprocessor(num_cols: Sequence[str] = (), cat_cols: Sequence[str] = (), datetime_cols: Sequence[str] = (), target_col: Optional[str] = None, impute: str = 'median', sca...)
```

Pré-processador tabular com estado e zero vazamento entre treino e inferência.

### DataFrameDataset

```python
DataFrameDataset(df: Any, feature_cols: Optional[Sequence[str]] = None, target_col: Optional[str] = None, cat_cols: Sequence[str] = (), category_maps: Optional[Mapping[str, ...)
```

Dataset vetorizado a partir de um ``pandas.DataFrame`` para ``DataLoader``.

### split_dataframe

```python
split_dataframe(df: Any, *, target_col: Optional[str] = None, group_col: Optional[str] = None, time_col: Optional[str] = None, val_size: float = 0.15, test_size: float = 0....)
```

Divide um DataFrame em ``(train_df, val_df, test_df)`` sem vazamento via ``.iloc``.

### add_lag_rolling_features

```python
add_lag_rolling_features(df: Any, target_col: str, *, lags: Sequence[int] = (1, 2, 3), windows: Sequence[int] = (3, 7), entity_col: Optional[str] = None, time_col: Optional[str] = N...)
```

Cria atributos estritamente causais de defasagem e janelas móveis sem vazamento futuro.

### timeseries_from_dataframe

```python
timeseries_from_dataframe(df: Any, value_cols: Sequence[str], seq_len: int, pred_len: int, stride: int = 1, time_col: Optional[str] = None, entity_col: Optional[str] = None, exog_col...)
```

Constrói janelas deslizantes ``(X, Y)`` de séries temporais a partir de um DataFrame.

### evaluate_dataframe_drift

```python
evaluate_dataframe_drift(ref_df: Any, cur_df: Any, *, num_cols: Optional[Sequence[str]] = None, cat_cols: Optional[Sequence[str]] = None, bins: int = 10, warn_psi: float = 0.1, drif...)
```

Produz um painel de deriva de dados por coluna entre referência e produção.

### fairness_dataframe_report

```python
fairness_dataframe_report(df: Any, y_true_col: str, y_pred_col: str, sensitive_col: str, *, pandas_module: Any = None) -> Any
```

Gera relatório tabular de auditoria de justiça algorítmica por grupo sensível.

### experiment_runs_to_dataframe

```python
experiment_runs_to_dataframe(runs_root: Union[str, os.PathLike], *, pandas_module: Any = None) -> Any
```

Compila subdiretórios do :class:`minitorch.experiment.ExperimentRun` em um leaderboard.

### history_to_dataframe

```python
history_to_dataframe(history: Mapping[str, Sequence[float]], *, smooth_alpha: Optional[float] = None, pandas_module: Any = None) -> Any
```

Converte o histórico de treino do ``Trainer`` em um ``DataFrame`` com ``epoch``.

### report_to_dataframe

```python
report_to_dataframe(records: Union[Sequence[Mapping[str, Any]], Mapping[str, Any]], *, pandas_module: Any = None) -> Any
```

Converte relatórios do MiniTorch (diagnóstico, fairness, BayesOpt) em ``DataFrame``.
