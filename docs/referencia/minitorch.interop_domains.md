# `minitorch.interop_domains` — Pontes da tríade NumPy-Pandas-PyTorch nos 15 domínios de DL

Interoperabilidade unificada NumPy + Pandas + PyTorch nos 15 domínios do MiniTorch.

| Nome | Tipo | Descrição |
|---|---|---|
| [`autograd_tape_to_dataframe`](#autograd_tape_to_dataframe) | função | Exporta a fita de autograd de ``output`` em ordem topológica para um DataFrame. |
| [`parity_suite_to_dataframe`](#parity_suite_to_dataframe) | função | Executa uma suíte de paridade forward/backward contra PyTorch e gera placar em DataFrame. |
| [`preference_dataframe_to_batches`](#preference_dataframe_to_batches) | função | Converte pares de preferências em DataFrame para lotes prontos de DPO/IPO/SimPO/ORPO. |
| [`alignment_audit_to_dataframe`](#alignment_audit_to_dataframe) | função | Constrói tabela de auditoria de alinhamento com margem, acerto e probabilidade de vitória. |
| [`image_manifest_to_dataset`](#image_manifest_to_dataset) | função | Converte um catálogo Pandas de imagens em ``TensorDataset`` no formato ``(N, C, H, W)``. |
| [`graph_from_dataframes`](#graph_from_dataframes) | função | Monta dicionário de grafo compatível com GNN/EGNN a partir de tabelas de nós e arestas. |
| [`graph_to_torch_dict`](#graph_to_torch_dict) | função | Converte um dicionário de grafo NumPy/MiniTorch em dicionário de tensores PyTorch/PyG. |
| [`pointcloud_dataframe_to_tensor`](#pointcloud_dataframe_to_tensor) | função | Agrupa pontos 3D de um DataFrame por ``cloud_id_col`` em tensor ``(B, N, D)``. |
| [`ode_trajectory_to_dataframe`](#ode_trajectory_to_dataframe) | função | Converte uma trajetória de ODE ``(T, D)`` ou ``(T, B, D)`` em DataFrame tabular. |
| [`pinn_solution_to_dataframe`](#pinn_solution_to_dataframe) | função | Avalia ``model.forward_jet`` sob ``no_grad()`` e exporta campo e derivadas para DataFrame. |
| [`verify_pinn_jet_vs_torch_autograd`](#verify_pinn_jet_vs_torch_autograd) | função | Compara o jato analítico ``forward_jet`` de ``SIREN``/``PINNNet`` com ``torch.autograd``. |
| [`forecast_to_dataframe`](#forecast_to_dataframe) | função | Exporta previsões de séries temporais ``(L, C)`` ou ``(B, L, C)`` para DataFrame longo. |
| [`compare_optimizers_to_dataframe`](#compare_optimizers_to_dataframe) | função | Compara múltiplos otimizadores a partir dos mesmos pesos iniciais em um DataFrame. |
| [`quantization_report_to_dataframe`](#quantization_report_to_dataframe) | função | Compara tamanho e fidelidade numérica entre modelo float e quantizado ``int8``. |
| [`rl_rollout_to_dataframe`](#rl_rollout_to_dataframe) | função | Exporta transições de rollout de RL com fronteiras de episódio e retorno acumulado. |
| [`conformal_audit_to_dataframe`](#conformal_audit_to_dataframe) | função | Exporta auditoria por amostra de predição conforme e calibração de confiança. |
| [`bayes_opt_to_dataframe`](#bayes_opt_to_dataframe) | função | Converte um ``BayesianOptimizer`` ou dicionário de ``optimize()`` em DataFrame. |

## Detalhes

### autograd_tape_to_dataframe

```python
autograd_tape_to_dataframe(output: Tensor, *, pandas_module: Any = None) -> Any
```

Exporta a fita de autograd de ``output`` em ordem topológica para um DataFrame.

### parity_suite_to_dataframe

```python
parity_suite_to_dataframe(specs: Sequence[Mapping[str, Any]], *, atol: float = 1e-05, rtol: float = 0.0001, torch_module: Any = None, pandas_module: Any = None) -> Any
```

Executa uma suíte de paridade forward/backward contra PyTorch e gera placar em DataFrame.

### preference_dataframe_to_batches

```python
preference_dataframe_to_batches(df: Any, *, chosen_col: str = 'chosen', rejected_col: str = 'rejected', tokenizer: Any, max_len: int = 64, prompt_col: Optional[str] = None, pad_id: int = 0...)
```

Converte pares de preferências em DataFrame para lotes prontos de DPO/IPO/SimPO/ORPO.

### alignment_audit_to_dataframe

```python
alignment_audit_to_dataframe(chosen_rewards: Any, rejected_rewards: Any, *, prompts: Optional[Sequence[str]] = None, pandas_module: Any = None) -> Any
```

Constrói tabela de auditoria de alinhamento com margem, acerto e probabilidade de vitória.

### image_manifest_to_dataset

```python
image_manifest_to_dataset(df: Any, *, array_col: str = 'image', label_col: Optional[str] = 'label', image_shape: Optional[Tuple[int, ...]] = None, normalize_255: bool = False, dtype:...)
```

Converte um catálogo Pandas de imagens em ``TensorDataset`` no formato ``(N, C, H, W)``.

### graph_from_dataframes

```python
graph_from_dataframes(nodes_df: Any, edges_df: Any, *, src_col: str = 'src', dst_col: str = 'dst', feature_cols: Optional[Sequence[str]] = None, coord_cols: Optional[Sequence[str...)
```

Monta dicionário de grafo compatível com GNN/EGNN a partir de tabelas de nós e arestas.

### graph_to_torch_dict

```python
graph_to_torch_dict(graph_dict: Mapping[str, Any], *, device: Optional[str] = None, torch_module: Any = None) -> Dict[str, Any]
```

Converte um dicionário de grafo NumPy/MiniTorch em dicionário de tensores PyTorch/PyG.

### pointcloud_dataframe_to_tensor

```python
pointcloud_dataframe_to_tensor(df: Any, *, cloud_id_col: str = 'cloud_id', coord_cols: Sequence[str] = ('x', 'y', 'z'), label_col: Optional[str] = None, dtype: Optional[Any] = None) -> Di...)
```

Agrupa pontos 3D de um DataFrame por ``cloud_id_col`` em tensor ``(B, N, D)``.

### ode_trajectory_to_dataframe

```python
ode_trajectory_to_dataframe(t_grid: Sequence[float], trajectory: Any, *, state_names: Optional[Sequence[str]] = None, sample_idx: int = 0, pandas_module: Any = None) -> Any
```

Converte uma trajetória de ODE ``(T, D)`` ou ``(T, B, D)`` em DataFrame tabular.

### pinn_solution_to_dataframe

```python
pinn_solution_to_dataframe(model: Any, x_points: Any, *, exact_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None, coord_names: Optional[Sequence[str]] = None, pandas_module: Any...)
```

Avalia ``model.forward_jet`` sob ``no_grad()`` e exporta campo e derivadas para DataFrame.

### verify_pinn_jet_vs_torch_autograd

```python
verify_pinn_jet_vs_torch_autograd(pinn_model: Any, x_points: Any, *, atol: float = 1e-05, rtol: float = 0.0001, torch_module: Any = None) -> Dict[str, Any]
```

Compara o jato analítico ``forward_jet`` de ``SIREN``/``PINNNet`` com ``torch.autograd``.

### forecast_to_dataframe

```python
forecast_to_dataframe(actual: Any, pred: Any, *, lower: Optional[Any] = None, upper: Optional[Any] = None, timestamps: Optional[Sequence[Any]] = None, channel_names: Optional[Seq...)
```

Exporta previsões de séries temporais ``(L, C)`` ou ``(B, L, C)`` para DataFrame longo.

### compare_optimizers_to_dataframe

```python
compare_optimizers_to_dataframe(loss_fn_factory: Callable[[List[Tensor]], Tensor], param_shapes: Sequence[Tuple[int, ...]], optimizer_factories: Mapping[str, Callable[[List[Tensor]], Any]]...)
```

Compara múltiplos otimizadores a partir dos mesmos pesos iniciais em um DataFrame.

### quantization_report_to_dataframe

```python
quantization_report_to_dataframe(float_model: Any, quant_model: Any, sample_x: Any, *, pandas_module: Any = None) -> Any
```

Compara tamanho e fidelidade numérica entre modelo float e quantizado ``int8``.

### rl_rollout_to_dataframe

```python
rl_rollout_to_dataframe(obs: Any, actions: Any, rewards: Any, dones: Any, *, values: Optional[Any] = None, log_probs: Optional[Any] = None, advantages: Optional[Any] = None, return...)
```

Exporta transições de rollout de RL com fronteiras de episódio e retorno acumulado.

### conformal_audit_to_dataframe

```python
conformal_audit_to_dataframe(probs: Any, y_true: Any, conformal: Any, *, calibrated_probs: Optional[Any] = None, pandas_module: Any = None) -> Any
```

Exporta auditoria por amostra de predição conforme e calibração de confiança.

### bayes_opt_to_dataframe

```python
bayes_opt_to_dataframe(optimizer_or_result: Any, *, mode: str = 'min', pandas_module: Any = None) -> Any
```

Converte um ``BayesianOptimizer`` ou dicionário de ``optimize()`` em DataFrame.
