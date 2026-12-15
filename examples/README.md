# Exemplos MiniTorch

Todos rodam em segundos, sem rede, e verificam o próprio resultado com `assert`
(a suíte `tests/test_examples.py` executa cada um — inclusive com o console em
cp1252, para garantir que funcionam no terminal do Windows).

| Script | O que mostra | Resultado típico |
|---|---|---|
| `autograd_demo.py` | Grafo da fita (`grad_fn`), gradientes e `gradcheck` | gradcheck `True` |
| `custom_function.py` | Criar uma operação nova (`Function`) com parâmetro treinável | β aprendido ≈ 3 |
| `xor_mlp.py` | MLP mínima resolvendo XOR | 100% |
| `linear_regression.py` | `nn.Linear` + SGD com momentum recuperando w e b | R² ≈ 0.999 |
| `moons_classifier.py` | DataLoader, `random_split`, Adam + cosine, métricas | ~98% de teste |
| `spirals_batchnorm.py` | BatchNorm1d, Dropout, AdamW, ReduceLROnPlateau, early stopping | ~100% de validação |
| `trainer_callbacks.py` | `Trainer`, OneCycleLR por lote, acumulação, checkpoint, CSV | 100% de validação |
| `resnet_shapes.py` | ResNet compacta + data augmentation vs MLP, `summary` | ResNet 100% × MLP ~82% |
| `pruning_demo.py` | Poda global de 80% dos pesos + ajuste fino | acurácia mantida |
| `rnn_sine.py` | LSTM prevendo séries temporais (BPTT), clipping de gradiente | MSE ≪ baseline |
| `transformer_max_token.py` | Embedding + PositionalEncoding + TransformerEncoderLayer | 100% de teste |
| `char_gpt.py` | Mini-GPT de caracteres treinado no README, geração com top-k | perda média 3,6 (passo 40) → 2,7 (passo 120) |
| `vae_shapes.py` | VAE: reconstrução e geração de formas, desenhadas em ASCII | -ELBO por imagem 61,8 (época 5) → 52,8 (época 20) |
| `gan_1d.py` | GAN aprendendo N(3, 0,5²), com histograma das amostras | média ≈ 3 |
| `save_load_checkpoint.py` | Checkpoint de modelo + otimizador em `.npz` e retomada exata | idêntico |
| `checkpoint_profiler.py` | Profiler por operação, `checkpoint_sequential` com Dropout, `detect_anomaly` | gradientes idênticos |
| `variational_inference.py` | Inferência variacional com `rsample` e KL analítica | posterior exata ± 0,03 |
| `flow_moons.py` | RealNVP com log-verossimilhança exata e amostragem | NLL 2,84 → 1,92 nats |
| `diffusion_2d.py` | Difusão DDPM (50 passos) e DDIM (20 passos) em 2-D | 2× mais perto dos dados que o ruído |
| `tiny_llm_lora.py` | `TransformerLM` (RMSNorm, RoPE, SwiGLU, GQA), KV-cache e LoRA | cache = sem cache; LoRA com 8% dos parâmetros |
| `optimizers_advanced.py` | LBFGS vs Adam, SAM, Lookahead, SWA | LBFGS em 18 avaliações |
| `quantization_demo.py` | Quantização dinâmica e QAT com aritmética inteira | 6,7× menor, mesma acurácia |
| `gnn_communities.py` | GCN e GAT vs MLP num grafo de comunidades | GCN ~98% × MLP ~49% |
| `gin_graph_classification.py` | GIN + pooling global classificando ciclos/estrelas/caminhos | 100% em grafos maiores |
| `rl_gridworld.py` | Q-learning e DQN no GridWorld (política em setas) | caminho ótimo |
| `rl_cartpole.py` | REINFORCE e A2C equilibrando o CartPole | ~20 → ~180 passos |
| `bandits.py` | ε-guloso, UCB1 e Thompson | arrependimento ≪ aleatório |
| `explain_and_attack.py` | Grad-CAM, Integrated Gradients, FGSM/PGD e treino adversarial | PGD 30% → 73% com treino adversarial |
| `calibration_metrics.py` | ROC/AUC, AP, MCC, ECE e escalonamento de temperatura | log-loss 1,49 → 0,39; ECE 0,12 → 0,07 |
| `hyperparameter_search.py` | Busca aleatória e successive halving | ~99% de validação |
| `export_and_report.py` | `Trainer` + `SVGReport`, mapa de calor, export para NumPy puro | saídas idênticas |
| `vision_architectures.py` | PatchEmbedding, Vision Transformer, U-Net, StochasticDepth e backward | shapes validados; gradientes presentes |
| `cross_validation.py` | KFold, estratificação, GroupKFold e TimeSeriesSplit com gap | grupos isolados; ordem temporal preservada |
| `mixup_cutmix.py` | MixUp/CutMix, lambda efetivo e perda combinada diferenciável | gradientes finitos |
| `resumable_training.py` | checkpoint completo do Trainer, DataLoader, RNG e log JSONL | retomada após época |
| `adafactor_regression.py` | Adafactor fatorado em regressão matricial | estado menor que segundo momento denso |

```bash
python examples/autograd_demo.py
python examples/resnet_shapes.py
python examples/char_gpt.py
python tools/dev.py examples      # todos
```

Para o MNIST/Fashion-MNIST (download de ~10–30 MB):

```bash
python -m minitorch train-mnist --model cnn --hidden 64 --epochs 3 --dtype float32
```

## Integrações opcionais

- `huggingface_tokenizer.py` — leitura e round-trip de tokenizer JSON local.
- `gymnasium_adapter.py` — execução do CartPole com a API moderna de cinco retornos.
- `pandas_tabular_timeseries_demo.py` — `DataFramePreprocessor`, `split_dataframe`, `FTTransformer`, painéis temporais multi-entidade, drift e fairness.
- `pytorch_bridge_parity_demo.py` — tradução bidirecional MiniTorch↔PyTorch com fusão LoRA, oráculos de paridade e benchmark comparativo.
- `triad_numpy_pandas_pytorch_demo.py` — demonstração integrada da tríade NumPy↔Pandas↔PyTorch cobrindo os 15 domínios (`TriadSession`, `interop_domains` e `interop_hub`).
