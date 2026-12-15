# ADR 0030 — Tríade unificada NumPy + Pandas + PyTorch em todos os domínios

- **Status:** Aprovado
- **Data:** 2026-12-15

## Contexto

A [ADR 0001](0001-numpy-runtime.md) estabeleceu NumPy como única dependência obrigatória de
runtime, e a [ADR 0029](0029-interoperabilidade-opcional-pandas-pytorch.md) introduziu os
adaptadores opcionais `minitorch.interop_pandas` e `minitorch.interop_torch` para fluxos tabulares,
séries em painel, módulos básicos de `nn` e paridade de tensores/otimizadores. Após a expansão
modular da v11 ([ADR 0028](0028-expansao-v11.md)), o MiniTorch passou a cobrir 15 domínios de
pesquisa e engenharia (Autograd, CNN/ConvNeXt, RNN, Transformer/LLM, GNN/EGNN 3D, Flow
Matching/Neural ODE, PINNs, Séries Temporais, Otimizadores Modernos, Quantização `int8`, RL,
Alinhamento DPO/SimPO/ORPO, Predição Conforme, Otimização Bayesiana e Tabular), exigindo uma
arquitetura coesa onde cada biblioteca cumpre o papel em que é mais forte:

1. **NumPy**: motor matemático determinístico, tensor e fita de autograd transparente.
2. **Pandas**: ingestão estruturada (tabelas, manifestos de imagens, grafos, nuvens de pontos 3D,
   pares de preferências) e auditoria analítica em `DataFrame` (fita de autograd, placares de
   paridade, margens de alinhamento, trajetórias ODE, campos/derivadas PINN, previsões com
   intervalos, comparativos de otimizadores, quantização, rollouts de RL, cobertura conforme,
   trials bayesianos e eventos de sessão).
3. **PyTorch**: tradutor arquitetural estendido (recorrentes, atenção, visão 2D, séries temporais,
   geometria 3D, LLMs, PEFT e políticas de RL), oráculo de segunda ordem para PINNs e alvo de
   exportação para GPU, TorchScript e ONNX.

## Decisão

Expandir a camada opcional de interoperabilidade com dois módulos de carregamento tardio
(*lazy import*), mantendo `import minitorch` estritamente livre de `pandas` e `torch`:

1. `minitorch.interop_domains`: 17 adaptadores especializados cobrindo todos os 15 domínios:
   - Autograd e paridade: `autograd_tape_to_dataframe`, `parity_suite_to_dataframe`;
   - LLM e alinhamento: `preference_dataframe_to_batches`, `alignment_audit_to_dataframe`;
   - Visão e geometria/grafos: `image_manifest_to_dataset`, `graph_from_dataframes`,
     `graph_to_torch_dict`, `pointcloud_dataframe_to_tensor`;
   - Dinâmica contínua e física: `ode_trajectory_to_dataframe`, `pinn_solution_to_dataframe`,
     `verify_pinn_jet_vs_torch_autograd`;
   - Séries, otimizadores, compressão, RL, incerteza e busca: `forecast_to_dataframe`,
     `compare_optimizers_to_dataframe`, `quantization_report_to_dataframe`,
     `rl_rollout_to_dataframe`, `conformal_audit_to_dataframe`, `bayes_opt_to_dataframe`.
2. `minitorch.interop_hub`: fachada unificada da tríade expondo:
   - `ecosystem_capabilities()`: sondagem sem imports pesados dos extras e aceleradores CUDA/MPS;
   - `predictions_to_dataframe()`: consolidação tabular de logits/probabilidades, calibração
     (`TemperatureScaler`) e conjuntos conformes (`SplitConformalClassifier`);
   - `convert_extended_module_to_torch()`: tradutor ampliado para `RNN`/`LSTM`/`GRU`,
     `MultiheadAttention`, `RMSNorm`, `SwiGLU`, `LayerScale`, blocos de visão (`ConvNeXtTiny`,
     `CBAM2d`, `SqueezeExcitation2d`, `FeaturePyramidNeck`), séries (`RevIN`, `NLinear`, `DLinear`),
     geometria 3D (`DeepSets`, `PointNetClassifier`) e LLMs (`TransformerLM`, `GPT`, `MLP`), além
     de delegar camadas padrão e fusão PEFT ao `interop_torch`;
   - `export_rl_policy_to_torch()`: extração e conversão de políticas de `PPO`, `A2C`, `REINFORCE`
     e `DQN` para `torch.nn.Module` em modo `eval()`;
   - `TriadSession`: orquestrador de ciclo completo (`capabilities`, `prepare_tabular`, `to_torch`,
     `audit_parity`, `benchmark`, `analyze_predictions`, `summary_dataframe`).

## Consequências

- O núcleo do MiniTorch permanece 100% NumPy (ADR-0001); `pandas` e `torch` continuam extras
  opcionais (`minitorch[pandas]`, `minitorch[torch]`, `minitorch[interop]`) carregados sob demanda.
- Todos os 15 domínios compartilham contratos uniformes de entrada/auditoria em Pandas e
  ponte/validação em PyTorch, documentados no
  [Guia 24](../guias/24-triade-numpy-pandas-pytorch-todos-dominios.md) e demonstrados em
  [`examples/triad_numpy_pandas_pytorch_demo.py`](../../examples/triad_numpy_pandas_pytorch_demo.py).
- Todos os adaptadores aceitam injeção duck-typed (`pandas_module=` / `torch_module=`), permitindo
  validação determinística offline na suíte de testes e na execução automática dos blocos da
  documentação (`tests/test_docs.py`), mesmo sem os extras instalados.
- `verify_pinn_jet_vs_torch_autograd` acrescenta validação de derivadas de segunda ordem para
  `SIREN`/`PINNNet` contra `torch.autograd.grad(..., create_graph=True)`.
