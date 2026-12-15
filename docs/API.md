# Visão geral da API (v10.0.1)

Tudo abaixo é importável a partir de `minitorch` (alias usual: `import minitorch as mt`).
Esta página resume opções e convenções; a lista completa de cada nome público,
com assinatura, está na [referência gerada](referencia/README.md).
As assinaturas seguem o PyTorch sempre que possível; a principal diferença é o
nome dos eixos: o MiniTorch usa `axis` (convenção NumPy) em vez de `dim`.

- [Nível superior](#nível-superior) · [Tensor](#tensor) · [autograd](#autograd) · [viz](#viz)
- [functional (`F`)](#functional-f) · [nn](#nn) · [nn.init, nn.utils, nn.prune](#nninit-nnutils-e-nnprune)
- [optim e lr_scheduler](#optim-e-lr_scheduler) · [data e transforms](#data-e-transforms)
- [training](#training) · [models](#models) · [text](#text)
- [datasets, metrics e serialização](#datasets-metrics-e-serialização) · [MNIST, treino e CLI](#mnist-treino-e-cli)
- Novidades da 0.4: [autograd avançado](#autograd-avançado-04) · [distributions, flows e diffusion](#distributions-flows-e-diffusion) ·
  [blocos de LLM e LoRA](#blocos-de-llm-e-lora) · [otimização avançada](#otimização-avançada) · [quantization](#quantization) ·
  [grafos](#grafos) · [rl](#rl) · [explain e adversarial](#explain-e-adversarial) · [plot, tune e export](#plot-tune-e-export)

---

## Nível superior

| Função | Descrição |
|---|---|
| `tensor(data, requires_grad=False, dtype=None)` | Cria um tensor **copiando** os dados |
| `zeros(*shape)`, `ones(*shape)`, `full(shape, valor)` | Constantes (`zeros(2, 3)` ou `zeros((2, 3))`) |
| `zeros_like(t)`, `ones_like(t)` | Mesmo shape e dtype de `t` |
| `arange`, `linspace`, `eye` | Sequências e identidade |
| `randn`, `rand`, `randint` | Aleatórios (gerador global se `rng=None`) |
| `cat(ts, axis=0)` / `concatenate`, `stack(ts, axis=0)` | Junção (diferenciáveis) |
| `where(cond, a, b)`, `maximum(a, b)`, `minimum(a, b)` | Seleção e extremos elemento a elemento |
| `einsum(spec, *ops)`, `outer(a, b)` | Soma de Einstein diferenciável (reticências `...`, traço `ii->` e diagonal `ii->i`); produto externo |
| `no_grad()`, `enable_grad()`, `set_grad_enabled(modo)`, `is_grad_enabled()` | Modos de gradiente (context manager ou decorator) |
| `manual_seed(seed)`, `get_rng()` | Gerador global (inicializações, `randn`, Dropout) |
| `set_default_dtype(dt)`, `get_default_dtype()` | dtype float padrão (`float64` ou `float32`) |
| `save(state, caminho)`, `load(caminho)` | Serialização `.npz` sem pickle |

Submódulos: `autograd`, `functional` (`F`), `nn`, `optim`, `data`, `transforms`,
`training`, `models`, `text`, `datasets`, `metrics`, `viz`.

---

## Tensor

`Tensor(data, requires_grad=False, name="", dtype=None)` — envolve um `np.ndarray`.
Sem `dtype`, dados que não são Tensor viram o dtype padrão (float64).

**Atributos**: `data`, `grad`, `requires_grad`, `shape`, `ndim`, `dtype`, `T`,
`is_leaf`, `grad_fn`.

**Autograd**: `backward(grad=None)` (gradientes **acumulam**), `zero_grad()`,
`detach()`, `clone()` (na fita), `requires_grad_(flag)`, `retain_grad()`,
`register_hook(fn)` → handle com `.remove()`.

**Aritmética** (diferenciável, com broadcasting): `+ - * / ** @`, `-x`, `abs(x)`,
versões reversas (`2 * x`, `1 / x`, `2 ** x`, `ndarray * x`).

**Comparações** (tensor `bool`, sem gradiente): `<`, `<=`, `>`, `>=`, `eq`, `ne`.
`==` mantém a identidade (tensores continuam hasháveis).

**Reduções** (`axis` int/tupla/negativo e `keepdims`): `sum`, `mean`, `max`, `min`,
`prod` (gradiente exato com zeros), `var(ddof)`, `std(ddof)`, `logsumexp`,
`norm(ord)`, `cumsum`; `argmax`/`argmin` (int64).

**Elemento a elemento**: `relu`, `exp`, `log`, `log1p`, `expm1`, `sin`, `cos`,
`tan`, `tanh`, `sigmoid`, `sqrt`, `square`, `abs`, `clamp`/`clip`,
`softmax`, `log_softmax`, `maximum`, `minimum`, `pow`, `matmul`; sem gradiente:
`sign`, `floor`, `ceil`, `round`.

**Forma e indexação**: `reshape`/`view`, `flatten`, `squeeze`, `unsqueeze`,
`transpose` (semântica NumPy), `permute`, `swapaxes`, `expand`, `repeat`,
`flip`, `roll`, `split`, `chunk`, `gather`, `index_select`, `topk`, `sort`,
`diagonal`, `trace`, `tril`, `triu`, `masked_fill`, `x[...]` (slices, inteiros,
listas, máscaras e Tensors; índices repetidos acumulam gradiente).

**Conversões**: `item`, `tolist`, `numpy`, `astype`, `float`, `double`, `size`,
`numel`, `len`, `float()`, `np.asarray(t)`, `format(t, ".3f")`.

---

## autograd

| Nome | Descrição |
|---|---|
| `Function` | Base para operações novas (`apply` + `backward`, `ctx.needs_input_grad`) |
| `grad(outputs, inputs, grad_outputs=None, allow_unused=False)` | Gradientes como arrays, **sem** acumular |
| `vjp(fn, x, v)` | `(fn(x), vᵀJ)` com um backward |
| `jacobian(fn, x)` | Jacobiano exato (um backward por saída) |
| `hessian(fn, x, eps=1e-5)` | Hessiana híbrida (diferenças do gradiente analítico) |
| `numerical_grad(f, x, eps)` | Diferenças centrais |
| `gradcheck(fn, inputs, eps, atol, rtol, seed, raise_exception)` | Analítico × numérico |

## viz

`to_dot(t, show_shapes=True)` → texto Graphviz do grafo; `save_dot(t, caminho)`;
`graph_stats(t)` → `{"nodes", "edges", "leaves", "constants", "ops"}`.

---

## functional (`F`)

**Ativações**: `relu`, `relu6`, `leaky_relu`, `prelu(x, w)`, `elu`, `selu`,
`gelu(approximate="none"|"tanh")`, `silu`, `mish`, `sigmoid`, `hardsigmoid`,
`hardswish`, `hardtanh`, `tanh`, `softsign`, `softplus(beta)`, `logsigmoid`,
`glu`, `softmax`, `log_softmax`.

**Básicas**: `matmul`, `linear`, `bilinear`, `cosine_similarity`,
`pairwise_distance`, `normalize`, `one_hot`, `dropout`, `pad`, `embedding`.

**Perdas** (todas com `reduction="mean"|"sum"|"none"`):

| Classificação | Regressão / probabilísticas | Ranking / métricas |
|---|---|---|
| `cross_entropy(label_smoothing)` | `mse_loss`, `l1_loss` | `margin_ranking_loss` |
| `nll_loss` | `smooth_l1_loss(beta)`, `huber_loss(delta)` | `hinge_embedding_loss` |
| `binary_cross_entropy` | `gaussian_nll_loss(var, full)` | `cosine_embedding_loss` |
| `binary_cross_entropy_with_logits(pos_weight)` | `poisson_nll_loss(log_input)` | `triplet_margin_loss(margin, p)` |
| `sigmoid_focal_loss(alpha, gamma)` | `kl_div(reduction="batchmean")` | `multi_margin_loss(p, margin)` |

**Convolução e pooling**: `conv1d`, `conv2d(stride, padding (int/par/"same"/"valid"),
dilation, groups)`, `conv_transpose2d(stride, padding, output_padding)`,
`max_pool1d/2d`, `avg_pool1d/2d` (kernel/stride/padding retangulares),
`adaptive_avg_pool2d`, `adaptive_max_pool2d`, `interpolate(size|scale_factor,
mode="nearest"|"bilinear", align_corners)`, `pixel_shuffle`, `pixel_unshuffle`.

**Normalização**: `batch_norm`, `layer_norm`, `group_norm`, `instance_norm`.

**Atenção**: `scaled_dot_product_attention(q, k, v, attn_mask, dropout_p, is_causal)`
(máscara bool **True = participa**; float somada aos scores).

---

## nn

### `Module`

`forward`, `parameters`/`named_parameters`, `buffers`/`named_buffers`,
`register_buffer`, `register_parameter`, `add_module`, `children`/`modules`/
`named_modules`, `train`/`eval`, `zero_grad`, `state_dict`/`load_state_dict(strict)`,
`to(dtype)`/`float`/`double`, `requires_grad_`, `apply(fn)`,
`register_forward_hook`/`register_forward_pre_hook`, `num_parameters`, `extra_repr`.

### Camadas

| Categoria | Camadas |
|---|---|
| Lineares/forma | `Identity`, `Linear`, `Bilinear`, `Flatten`, `Unflatten` |
| Convolução | `Conv1d`, `Conv2d` (dilation, groups, `"same"`), `ConvTranspose2d` |
| Pooling/redimensionamento | `MaxPool1d/2d`, `AvgPool1d/2d`, `AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`, `Upsample`, `PixelShuffle`, `PixelUnshuffle` |
| Normalização/regularização | `BatchNorm1d/2d`, `LayerNorm`, `GroupNorm`, `InstanceNorm2d`, `Dropout` |
| Esparsas | `Embedding(padding_idx)` |
| Recorrentes | `RNNCell`, `LSTMCell`, `GRUCell`, `RNN`, `LSTM`, `GRU` (`num_layers`, `bidirectional`, `dropout`, `batch_first`) |
| Atenção | `MultiheadAttention` (máscara bool **True = bloqueado**), `TransformerEncoderLayer`, `TransformerEncoder`, `TransformerDecoderLayer`, `TransformerDecoder`, `Transformer`, `PositionalEncoding` |
| Contêineres | `Sequential`, `ModuleList`, `ModuleDict` |

**Ativações**: `ReLU`, `ReLU6`, `LeakyReLU`, `PReLU`, `ELU`, `SELU`, `GELU`,
`SiLU`, `Mish`, `Sigmoid`, `Hardsigmoid`, `Hardswish`, `Hardtanh`, `Tanh`,
`Softsign`, `Softplus`, `LogSigmoid`, `GLU`, `Softmax`, `LogSoftmax`.

**Perdas**: `MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `GaussianNLLLoss`,
`PoissonNLLLoss`, `CrossEntropyLoss`, `NLLLoss`, `BCELoss`, `BCEWithLogitsLoss`,
`FocalLoss`, `KLDivLoss`, `MarginRankingLoss`, `HingeEmbeddingLoss`,
`CosineEmbeddingLoss`, `TripletMarginLoss`, `MultiMarginLoss`.

## nn.init, nn.utils e nn.prune

`nn.init`: `uniform_`, `normal_`, `constant_`, `zeros_`, `ones_`, `eye_`,
`xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`,
`orthogonal_`, `calculate_gain` (in-place, aceitam `rng`).

`nn.utils`: `clip_grad_norm_`, `clip_grad_value_`, `parameters_to_vector`,
`vector_to_parameters`, `summary(model, *inputs, max_depth)`.

`nn.prune`: `l1_unstructured`, `random_unstructured`, `global_unstructured`,
`remove`, `is_pruned`, `sparsity`.

---

## optim e lr_scheduler

Todos aceitam tensores ou **grupos** (`[{"params": ..., "lr": ...}, ...]`), têm
`zero_grad`, `step`, `add_param_group`, `state_dict`/`load_state_dict` e `lr`
(lê o 1º grupo; atribuir muda todos).

| Otimizador | Padrões |
|---|---|
| `SGD` | `lr=0.01, momentum=0, dampening=0, weight_decay=0, nesterov=False` |
| `Adam` / `AdamW` | `lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0 / 1e-2, amsgrad=False` |
| `Adamax` | `lr=2e-3, betas, eps, weight_decay` |
| `NAdam` | `lr=2e-3, betas, eps, weight_decay, momentum_decay=4e-3` |
| `RAdam` | `lr=1e-3, betas, eps, weight_decay` |
| `RMSprop` | `lr=1e-2, alpha=0.99, eps=1e-8, weight_decay, momentum, centered` |
| `Adadelta` | `lr=1.0, rho=0.9, eps=1e-6, weight_decay` |
| `Adagrad` | `lr=1e-2, lr_decay, weight_decay, initial_accumulator_value, eps=1e-10` |
| `Lion` | `lr=1e-4, betas=(0.9, 0.99), weight_decay` |

`lr_scheduler` (todos com `step()`, `get_last_lr()` → lista por grupo,
`state_dict`): `StepLR`, `MultiStepLR`, `ExponentialLR`, `ConstantLR`,
`LinearLR`, `PolynomialLR`, `CosineAnnealingLR`, `CosineAnnealingWarmRestarts`,
`CyclicLR` (por lote), `OneCycleLR` (por lote), `LambdaLR`, `SequentialLR` e
`ReduceLROnPlateau` (`step(métrica)`).

---

## data e transforms

`data`: `Dataset`, `TensorDataset` (`get_batch` vetorizado), `TransformDataset`,
`Subset`, `ConcatDataset`, `random_split`, `SequentialSampler`, `RandomSampler`,
`SubsetRandomSampler`, `WeightedRandomSampler`, `BatchSampler`,
`default_collate`, `DataLoader(batch_size, shuffle, drop_last, seed, collate_fn,
sampler, batch_sampler, prefetch)`; `prefetch=k` constrói até k lotes numa thread de fundo,
com a mesma ordem e os mesmos resultados do modo sem prefetch.

`transforms` (por amostra, arrays `(C, H, W)` ou `(H, W)`): `Compose`, `Lambda`,
`Normalize`, `Reshape`, `RandomHorizontalFlip`, `RandomVerticalFlip`,
`RandomRotation90`, `RandomCrop(size, padding)`, `GaussianNoise`, `RandomErasing`.

## training

`Trainer(model, optimizer, loss_fn, metrics={nome: fn}, callbacks, grad_clip_norm,
accumulation_steps, loss_reduction="mean"|"sum")` (`loss_reduction` diz como a `loss_fn`
reduz o lote, para o passo ser escalado corretamente) com `fit(train_loader, epochs, val_loader, verbose, start_epoch) → History` (`start_epoch` retoma a numeração de épocas ao continuar um treino),
`evaluate(loader)`, `predict(dados, batch_size)`.

Callbacks: `Callback` (base), `History`, `EarlyStopping(monitor, mode, patience,
min_delta, restore_best_weights)`, `ModelCheckpoint(filepath, monitor, mode,
save_best_only, include_optimizer)`, `LRSchedulerCallback(scheduler, interval,
monitor)`, `CSVLogger(filename)`, `ProgressPrinter(every)`, `LambdaCallback`.

## models

`MLP(in, hidden_sizes, out, activation, dropout, batch_norm)`, `LeNet5`,
`BasicBlock`, `ResNet(blocks, channels, num_classes, in_channels)`,
`Autoencoder(in, hidden, latent)`, `VAE(in, hidden, latent)` (`loss`, `sample`,
`encode`, `decode`, `reparameterize`), `GPT(vocab_size, block_size, d_model,
n_heads, n_layers)` (`loss`, `generate(idx, n, temperature, top_k, top_p)`).

## text

`CharTokenizer.fit(texto, unk)`, `BPETokenizer.train(texto, vocab_size)` (ambos com
`encode`, `decode`, `vocab_size`, `to_dict`/`from_dict`), `make_lm_dataset(ids,
block_size, stride)`, `sample_next(logits, temperature, top_k, top_p, rng)`.

---

## datasets, metrics e serialização

`datasets`: `make_moons`, `make_circles`, `make_spirals`, `make_blobs`,
`make_regression`, `make_sine_sequences`, `make_shapes` (imagens), `load_mnist`,
`load_fashion_mnist`.

`metrics`: `accuracy`, `top_k_accuracy`, `confusion_matrix`,
`precision_recall_f1(average)`, `mean_squared_error`, `mean_absolute_error`, `r2_score`.

`save(state, caminho)` / `load(caminho)`: `nome → array/Tensor/número` em `.npz`
(ZIP de `.npy`, escrita atômica, nunca pickle).

---

## MNIST, treino e CLI

`mnist_data.load_mnist` / `load_fashion_mnist(cache_dir, max_train, max_test,
verify=True)` — downloads atômicos conferidos por SHA-256.

`python -m minitorch` (ou `minitorch` após a instalação):

| Comando | O que faz |
|---|---|
| `info` | Versão, ambiente e inventário |
| `train-mnist [opções]` | MLP/CNN no MNIST/Fashion-MNIST (`--model`, `--dataset`, `--optimizer`, `--scheduler`, `--dtype`, `--save`, ...) |
| `train-lm --text arquivo` | Mini-GPT (`--tokenizer char|bpe`, `--steps`, `--block`, `--d-model`, `--layers`, `--prompt`, `--temperature`, `--top-k`, `--save`) |
| `bench [--models mlp cnn gpt lm]` | ms por passo em float64/float32 |
| `profile [--model lm] [--trace arq.json]` | tempo e memória por operação de um passo de treino |

O script `train_mnist.py` sai com código 1 se, no MNIST completo, a acurácia
final ficar abaixo de 95%.

---

## Autograd avançado (0.4)

| Nome | Uso |
|---|---|
| `utils.checkpoint.checkpoint(fn, *args, params=None, preserve_rng_state=True)` | roda `fn` sem guardar ativações; recalcula no backward. Para funções (não `Module`) que usam pesos, passe-os em `params` |
| `utils.checkpoint.checkpoint_sequential(mods, segments, x)` | divide uma sequência em segmentos com checkpoint (o último roda normalmente) |
| `autograd.detect_anomaly(check_forward=False)` | contexto: aponta a operação que gerou NaN/Inf e onde foi criada |
| `autograd.hvp(f, x, v, eps=1e-5)` | produto Hessiana-vetor com dois backward |
| `profiler.profile(record_shapes=False)` | `.table(sort_by, row_limit)`, `.key_averages()`, `.export_chrome_trace(path)`, `.user_ranges()`; `profiler.record_function(nome)` marca trechos |

## distributions, flows e diffusion

- Distribuições aceitam parâmetros como números, arrays ou `Tensor` com gradiente.
  `sample(shape, rng)` (sem gradiente), `rsample` (reparametrizada, onde
  `has_rsample`), `log_prob`, `prob`, `entropy`, `cdf`, `mean`, `variance`,
  `stddev`, `batch_shape`/`event_shape`. Discretas aceitam `probs` **ou** `logits`.
- `kl_divergence(p, q)` procura o par mais específico pela MRO; `@register_kl(P, Q)`
  adiciona pares.
- `F.gumbel_softmax(logits, tau=1, hard=False, axis=-1, rng=None)`.
- `flows.RealNVP(dim, n_layers=6, hidden=64)`: `forward(x) -> (z, log_det)`,
  `inverse(z)`, `log_prob(x)`, `sample(n, rng)`.
- `diffusion.GaussianDiffusion(model, timesteps=100, schedule="cosine")`:
  `loss(x0)`, `q_sample(x0, t)`, `sample(n, shape=None)` (DDPM),
  `ddim_sample(n, steps=20, eta=0, clip_denoised=None)`. O modelo recebe
  `(x_t, t)` com `t` inteiros; `TimeMLP(dim)` é uma rede pronta.

## Blocos de LLM e LoRA

- `nn.RMSNorm(shape, eps=1e-6)`, `nn.RotaryEmbedding(dim, base=1e4)` (`forward(x, offset)`),
  `nn.SwiGLU(d_model, hidden=None)`.
- `nn.GroupedQueryAttention(d_model, n_heads, n_kv_heads=None, rope=True)`:
  `forward(x, cache=None, is_causal=True, key_padding_mask=None)`; `nn.KVCache()`
  guarda K/V de uma camada (`length`, `reset()`).
- `models.TransformerLM(vocab_size, d_model, n_heads, n_layers, n_kv_heads, max_seq_len, tie_weights=True)`:
  `forward(idx, caches=None)`, `new_caches()`, `loss(idx, targets)`,
  `generate(idx, max_new_tokens, temperature, top_k, top_p, rng, use_cache=True)`.
- `nn.lora.apply_lora(model, target_modules=("q_proj", "v_proj"), r=8, alpha=16)`
  devolve os nomes trocados e congela o resto; `merge_lora`/`unmerge_lora`,
  `lora_state_dict`, `mark_only_lora_as_trainable(model, bias="none"|"all")`.

## Otimização avançada

- `optim.LBFGS(params, lr=1, max_iter=20, history_size=10, line_search_fn=None|"armijo")`
  — `step(closure)`; um único grupo de parâmetros.
- `optim.Rprop(params, lr=0.01, etas=(0.5, 1.2), step_sizes=(1e-6, 50))`.
- `optim.SAM(params, base_optimizer, rho=0.05, adaptive=False, **kw)` (ex.: `base_optimizer=optim.SGD`) —
  `step(closure)` ou `first_step()`/`second_step()`.
- `optim.Lookahead(otimizador, k=5, alpha=0.5)`.
- `optim.swa_utils`: `AveragedModel(model, avg_fn=None, decay=None, use_buffers=False)`
  com `update_parameters(model)`; `SWALR(opt, swa_lr, anneal_epochs=10, anneal_strategy="cos")`;
  `update_bn(loader, model)`.

## quantization

`quantize_tensor(x, dtype="int8"|"uint8", symmetric=False, axis=None)`,
`quantize`/`dequantize`, `calculate_qparams`; observers `MinMaxObserver`,
`MovingAverageMinMaxObserver`, `PerChannelMinMaxObserver`; `fake_quantize` e
`FakeQuantize`; `quantize_dynamic(model)` (troca `Linear` por
`DynamicQuantizedLinear`), `prepare_qat(model)` → treino → `convert(model)`
(gera `QuantizedLinear`); `model_size_bytes(model)`. As trocas são **no lugar**.

## Grafos

`edge_index` tem shape (2, E): linha 0 = origem, linha 1 = destino.
`F.scatter_add/scatter_mean/scatter_max(src, index, dim_size)`,
`F.segment_softmax(scores, index)`; `functional.graph`: `degree`,
`add_self_loops`, `remove_self_loops`, `gcn_norm`, `to_dense_adj`. Camadas:
`nn.GCNConv`, `nn.SAGEConv(aggr="mean"|"sum"|"max")`, `nn.GATConv(heads, concat)`,
`nn.GINConv(mlp, eps, train_eps)`; `nn.graph.global_add/mean/max_pool(x, batch)`
e `batch_graphs([(x, edge_index), ...])`.

## rl

Ambientes: `CartPole(max_steps=500)`, `GridWorld(size, start, goal, pits, slip, obs_type="index"|"onehot")`,
`MultiArmedBandit(k)`, `VectorEnv([fábricas])`. Peças: `ReplayBuffer`,
`discounted_returns`, `compute_gae`. Agentes: `q_learning(env, episodes)`,
`REINFORCE(policy, baseline="mean"|"none"|Module)`, `DQN(q_net, n_actions, obs_shape, double=True)`,
`A2C(actor, critic, n_steps)`; `evaluate(env, policy)`; `run_bandit(bandit, steps, strategy)`.

## explain e adversarial

`explain.saliency`, `input_x_gradient`, `integrated_gradients(..., baseline, steps, return_delta)`,
`smoothgrad`, `grad_cam(model, camada, x)`, `occlusion(model, x, window, stride)` —
todos com `target=None` (classe prevista). `adversarial.fgsm(model, x, y, epsilon)`,
`pgd(model, x, y, epsilon, alpha, steps, norm="linf"|"l2", random_start, targeted, clip)`,
`adversarial_accuracy(model, x, y, "fgsm"|"pgd", **kw)`.

## plot, tune e export

- `plot.line_chart(series, x, title, xlabel, ylabel, log_y)`, `scatter_chart`,
  `bar_chart`, `histogram`, `heatmap`, `html_report(título, [(seção, svg_ou_texto)])`,
  `save_svg`, `save_html`; callback `training.SVGReport(path, every=0)`.
- `tune.grid_search(obj, espaço)`, `random_search(obj, espaço, n_trials, seed)`,
  `successive_halving(obj(cfg, budget), espaço, n_configs, min_budget, max_budget, eta)`;
  distribuições `Choice`, `Uniform`, `LogUniform`, `IntUniform`; o resultado tem
  `best_config`, `best_score`, `table(top)`, `to_csv(path)`.
- `export.export_numpy(model, path) -> (py, npz)` e `load_exported(path)`.

  **Segurança:** `load_exported` importa e executa o arquivo `.py` no processo atual.
  Carregue somente arquivos gerados por você ou cuja origem e conteúdo tenham sido
  revisados; um módulo Python de terceiros pode executar código arbitrário.

---

## Extensões modulares avançadas (v11)

- **Álgebra linear (`linalg`):** `trace`, `solve`, `inv`, `logdet`, `matrix_power`.
- **Otimizadores modernos (`optim.modern`):** `newton_schulz_orthogonalize`, `Muon`, `SophiaG`, `SignSGD`.
- **PEFT (`nn.peft`):** `IA3Linear` (`merge`/`unmerge`), `BottleneckAdapter`, `trainable_parameter_summary`.
- **SSM e MoE (`nn.ssm_moe`, `nn.ssm`):** `LayerScale`, `ALiBiPositionalBias`, `TopKRouter`, `SelectiveSSM` (`step`), `SparseMoE`.
- **Visão moderna (`nn.attention_vision`):** `SqueezeExcitation2d`, `ChannelAttention2d`, `SpatialAttention2d`, `CBAM2d`, `ConvNeXtBlock`, `ConvNeXtTiny`, `FeaturePyramidNeck`.
- **Deep Learning Tabular (`nn.tabular`):** `NumericalFeatureTokenizer`, `CategoricalFeatureTokenizer`, `TabResNetBlock`, `FTTransformer`.
- **Geometria 3D (`nn.geometric`):** `DeepSets`, `TNet`, `orthogonality_loss`, `PointNetClassifier`, `EGNNLayer`, `chamfer_distance`.
- **Flow Matching e Neural ODEs (`flow_matching`):** `odeint`, `odeint_trajectory`, `NeuralODEBlock`, `VelocityMLP`, `ConditionalFlowMatching`.
- **Física / PINNs (`pinn`):** `Sine`, `FourierFeatures`, `SIREN`, `PINNNet` (`forward_jet`, `laplacian`), `collocation_1d`, `collocation_2d`, `PINNSolver`.
- **Séries temporais (`timeseries`):** `RevIN`, `MovingAvgDecomposition`, `NLinear`, `DLinear`, `PatchTST`, `pinball_loss`, `smape`, `mase`.
- **PPO e Alinhamento (`rl.PPO`, `alignment`):** `PPO`, `sequence_log_probs`, `dpo_loss`, `ipo_loss`, `simpo_loss`, `orpo_loss`.
- **Destilação e Contrastivo (`distillation`):** `info_nce_loss`, `distillation_loss`.
- **Incerteza e Calibração (`uncertainty`):** `TemperatureScaler`, `SplitConformalClassifier`.
- **Avaliação, Drift e Equidade (`evaluation`):** `ndcg_score`, `mean_reciprocal_rank`, `brier_score`, `psi_score`, `wasserstein_1d`, `demographic_parity_difference`, `equalized_odds_difference`.
- **Otimização Bayesiana (`bayes_opt`):** `SearchDimension`, `latin_hypercube_sample`, `GaussianProcessSurrogate`, `expected_improvement`, `upper_confidence_bound`, `probability_of_improvement`, `BayesianOptimizer`.
- **Diagnóstico (`diagnostics`):** `gradient_flow_report`, `activation_stats`.
- **Interoperabilidade opcional (`interop_pandas`, `interop_torch`):** `DataFramePreprocessor` (imputação, escalonamento, `<UNK>`, datetime cíclico, `state_dict`), `DataFrameDataset`, `split_dataframe`, `add_lag_rolling_features`, `timeseries_from_dataframe` (multi-entidade e exógenas), `evaluate_dataframe_drift`, `fairness_dataframe_report`, `experiment_runs_to_dataframe`, `history_to_dataframe`, `report_to_dataframe`; `to_torch_tensor`, `from_torch_tensor`, `export_state_dict_to_torch`, `load_torch_state_dict`, `convert_module_to_torch` (com fusão automática de `LoRALinear`/`IA3Linear`), `convert_module_from_torch`, `verify_forward_backward_parity`, `verify_module_parity`, `verify_optimizer_step_parity`, `save_torch_checkpoint`, `load_torch_checkpoint`, `export_torchscript`, `export_onnx_via_torch`, `benchmark_vs_pytorch`.
- **Tríade multi-domínio (`interop_domains`, `interop_hub`):** `autograd_tape_to_dataframe`, `parity_suite_to_dataframe`, `preference_dataframe_to_batches`, `alignment_audit_to_dataframe`, `image_manifest_to_dataset`, `graph_from_dataframes`, `graph_to_torch_dict`, `pointcloud_dataframe_to_tensor`, `ode_trajectory_to_dataframe`, `pinn_solution_to_dataframe`, `verify_pinn_jet_vs_torch_autograd`, `forecast_to_dataframe`, `compare_optimizers_to_dataframe`, `quantization_report_to_dataframe`, `rl_rollout_to_dataframe`, `conformal_audit_to_dataframe`, `bayes_opt_to_dataframe`; `ecosystem_capabilities`, `predictions_to_dataframe`, `convert_extended_module_to_torch` (RNN/LSTM/GRU, MultiheadAttention, ConvNeXt/CBAM/FPN, RMSNorm/SwiGLU/TransformerLM, RevIN/NLinear/DLinear, DeepSets/PointNet), `export_rl_policy_to_torch` e `TriadSession`.
