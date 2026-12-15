# MiniTorch — Framework de Deep Learning do Zero

> **MiniTorch 10.0.1** · Um framework de deep learning completo escrito sobre NumPy:
> autograd *define-by-run* (com checkpoint, profiler e detecção de anomalias),
> 90 módulos/camadas nn (CNN, RNN, Transformer, blocos de LLM com RoPE/SwiGLU/GQA/KV-cache,
> LoRA, redes de grafos), 15 otimizadores (inclui Adafactor fatorado), distribuições, fluxos normalizadores,
> difusão, quantização int8, aprendizado por reforço, explicabilidade, ataques
> adversariais, gráficos SVG, busca de hiperparâmetros e export para NumPy puro
> — **sem PyTorch**. MLP no MNIST: **98,20%** · CNN: **98,04%** · novos modelos ViT/U-Net/MobileNetV2, validação cruzada, MixUp/CutMix, adapters Gymnasium/Tokenizers e retomada completa de treinos.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/backend-NumPy-013243.svg)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-yellow.svg)](tests/)
[![Lint: ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](pyproject.toml)

---

## O que é

**Versão atual: 10.0.1 (Beta).** O [Plano Mestre de desenvolvimento e evolução](docs/historico/planos/PLANO_MESTRE_DESENVOLVIMENTO_EVOLUCAO.md), a [matriz de rastreabilidade](docs/RASTREABILIDADE_PLANO_5_1_0.md) e as [decisões arquiteturais](docs/adr/README.md) explicam o roadmap aplicado e o que continua condicionado a validação externa. Consulte [a migração 5.2](docs/MIGRACAO_5_2.md), [o histórico 5.1](docs/MIGRACAO_5_1.md) e [o guia de migração 5.0](docs/MIGRACAO_5.md), a [política de estabilidade](docs/ESTABILIDADE.md) e o [changelog](CHANGELOG.md).

**MiniTorch** reimplementa, em Python puro + NumPy, as peças centrais de um
framework de deep learning moderno — do tensor que lembra de onde veio até um
LLM com KV-cache ajustado por LoRA. As operações centrais e muitas extensões possuem gradchecks por diferenças
finitas, testes determinísticos e regressões; a matriz também executa os exemplos
e trechos de documentação incluídos no escopo automatizado.

| Área | Conteúdo |
|---|---|
| **Autograd** | Fita define-by-run, backward iterativo (sem limite de recursão), hooks, `retain_grad`, `no_grad`/`enable_grad`, `autograd.grad`, `jacobian`, `hessian`, `hvp`, `vjp`, `gradcheck`, **checkpoint de gradiente**, **`detect_anomaly`**, **profiler** (tempo/memória por operação, trace do Chrome), grafo em Graphviz (`viz`) |
| **Tensor** | ~70 operações: aritmética com broadcasting, `matmul`/`einsum`, reduções (`sum`, `prod`, `var`, `norm`, `logsumexp`, `cumsum`...), trigonometria, `gather`, `topk`, `sort`, `split`, `repeat`, `flip`, `roll`, `where`, máscaras, `float32` opcional |
| **nn** | `Linear`, `Bilinear`, `Conv1d/2d` (stride, padding `"same"`, dilation, groups), `ConvTranspose2d`, pooling (máx./médio/adaptativo), `Upsample`, `PixelShuffle`, `BatchNorm`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `InstanceNorm`, `Dropout`, `Embedding`, `RNN`/`LSTM`/`GRU` (multicamada, bidirecionais), `MultiheadAttention`, `Transformer` (encoder/decoder), 20 ativações, 17 perdas, `state_dict`, buffers, hooks, `init`, `summary`, **poda** |
| **LLMs modernos** | `RotaryEmbedding` (RoPE), `SwiGLU`, `GroupedQueryAttention` (GQA/MQA) com **KV-cache**, `TransformerLM` (geração com cache idêntica à sem cache), **LoRA** (`apply_lora`, merge/unmerge, `lora_state_dict`) |
| **Grafos** | `scatter_add/mean/max`, `segment_softmax`, `GCNConv`, `SAGEConv`, `GATConv`, `GINConv`, pooling global, lotes de grafos, dataset de blocos estocásticos |
| **optim** | `SGD`, `Adam`, `AdamW`, `Adamax`, `NAdam`, `RAdam`, `RMSprop`, `Adadelta`, `Adagrad`, `Lion`, `Rprop`, **`LBFGS`**, **`SAM`**, **`Lookahead`**, **`Adafactor`** com **grupos de parâmetros**; 13 schedulers (`OneCycleLR`, `CosineAnnealingWarmRestarts`, `CyclicLR`, `SequentialLR`, `ReduceLROnPlateau`...); SWA/EMA (`AveragedModel`, `SWALR`, `update_bn`) |
| **Probabilidade e generativos** | 10 distribuições com `rsample`, `log_prob`, `entropy` e KL analítica registrável; `gumbel_softmax`; **RealNVP** (densidade exata); **difusão** DDPM/DDIM; VAE e GAN |
| **Quantização** | int8 afim/simétrica por tensor e por canal, observers, `FakeQuantize` (STE), `quantize_dynamic`, QAT + `convert` com **aritmética inteira** |
| **Reforço** | CartPole, GridWorld, bandits, `VectorEnv`, adaptador opcional Gymnasium (`Discrete`/`Box`, flags separados), replay, GAE; Q-learning, REINFORCE, **DQN** (Double), **A2C**; ε-guloso, UCB1 e Thompson |
| **Explicabilidade e robustez** | Saliência, Integrated Gradients (com teste de completude), SmoothGrad, Grad-CAM, oclusão; FGSM e PGD (L∞/L2, direcionado) |
| **Dados e avaliação** | `KFold`, `StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit`, validação temporal com gap, MixUp, CutMix e `mixed_loss`, sem importar scikit-learn |
| **Treino e dados** | `Trainer` com métricas, clipping, acumulação de gradiente, checkpoint completo de retomada e callbacks (`EarlyStopping`, `ModelCheckpoint`, `CSVLogger`, `SVGReport`...); `DataLoader` vetorizado, samplers, `transforms` de *augmentation*; datasets sintéticos (moons, spirals, formas, grafos); MNIST e Fashion-MNIST com SHA-256 |
| **Modelos e texto** | `MLP`, `LeNet5`, `ResNet`, `UNet`, `VisionTransformer`, `MobileNetV2`, `Autoencoder`, `VAE`, `GPT`, `TransformerLM`, `RealNVP`, `TimeMLP`; tokenizadores de caracteres/BPE e adaptador opcional Hugging Face; amostragem com temperatura, top-k e top-p |
| **Ferramentas** | 22 métricas (ROC/AUC, PR/AP, MCC, kappa, ECE, BLEU, perplexidade...), **gráficos SVG** e relatório HTML sem dependências, `tune` (grade, aleatória, successive halving), **export para NumPy puro**, `save`/`load` em `.npz` sem pickle, CLI `python -m minitorch` (treino, benchmark, profiler) |

**Não** usa PyTorch para treinar: NumPy é a única dependência. Não treina LLMs
de verdade: os modelos existem para mostrar, em escala de brinquedo, como eles
funcionam.

---

## Corpus de benchmark opcional

O ZIP completo inclui um corpus sintético separado do pacote Python: regressão
multivariada, previsão de séries temporais e imagens geométricas sintéticas. Os
arrays `.npy` são memory-mappable, têm divisões train/validation/test e são
verificados por SHA-256. Eles servem para testar carregamento, memória e pipelines;
não são datasets reais nem sustentam métricas de acurácia.

```bash
python tools/benchmark_corpus.py verify
python tools/benchmark_corpus.py info
python benchmarks/profile_corpus.py --dataset tabular_regression --prefetch 2
python benchmarks/train_corpus.py --dataset tabular_regression --epochs 2 --samples 2048
```

O corpus grande não entra no histórico Git, wheel ou sdist. Veja
[`benchmark_data/README.md`](benchmark_data/README.md) e
[`docs/benchmarks/README.md`](docs/benchmarks/README.md).

## Instalação

```bash
git clone <seu-fork>/04-01-minitorch && cd 04-01-minitorch
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

---

## Uso em 30 segundos

```python
import numpy as np
import minitorch as mt
from minitorch import nn, optim
from minitorch import functional as F

mt.manual_seed(0)
X, y = mt.datasets.make_spirals(n_samples=300, n_classes=3, seed=0)
x = mt.Tensor(X)

model = nn.Sequential(
    nn.Linear(2, 64),
    nn.ReLU(),
    nn.Linear(64, 3),
)
opt = optim.Adam(model.parameters(), lr=1e-2)

for step in range(300):
    opt.zero_grad()  # zera gradientes do passo anterior
    logits = model(x)  # forward (constrói a fita)
    loss = F.cross_entropy(logits, y)  # loss
    loss.backward()  # autograd
    opt.step()  # update

print(f"loss={loss.item():.3f}  acurácia={mt.metrics.accuracy(logits, y):.2%}")
```

O autograd por dentro, em três linhas:

```python
x = mt.Tensor([2.0, 3.0], requires_grad=True)
(x * x + 3 * x).sum().backward()
print(x.grad)  # 2x + 3 → [7. 9.]
```

E o mesmo treino com o `Trainer`, validação e parada antecipada:

```python
from minitorch import data, metrics
from minitorch.training import EarlyStopping, Trainer

treino, val = data.random_split(data.TensorDataset(X, y), [0.8, 0.2], seed=0)
trainer = Trainer(
    model,
    optim.Adam(model.parameters(), lr=1e-2),
    nn.CrossEntropyLoss(),
    metrics={"acc": metrics.accuracy},
    callbacks=[EarlyStopping("val_acc", mode="max", patience=5)],
)
hist = trainer.fit(
    data.DataLoader(treino, 32, shuffle=True, seed=0),
    epochs=20,
    val_loader=data.DataLoader(val, 64),
)
print("melhor val_acc:", max(hist["val_acc"]))
```

Um LLM moderno em miniatura, com KV-cache e LoRA:

```python
from minitorch import models
from minitorch.nn.lora import apply_lora

lm = models.TransformerLM(vocab_size=8, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2)
apply_lora(lm, target_modules=("q_proj", "v_proj"), r=4)  # congela o resto
print(lm.num_parameters(trainable_only=True), "de", lm.num_parameters(), "treináveis")
print(lm.generate([1, 2, 3], max_new_tokens=5, top_k=1, use_cache=True))
```

---

## Linha de comando

```bash
python -m minitorch info                                        # versão e inventário
python -m minitorch train-mnist                                 # MLP, 5 épocas, Adam
python -m minitorch train-mnist --model cnn --hidden 64 --epochs 3 --dtype float32
python -m minitorch train-mnist --dataset fashion --scheduler cosine --save mlp.npz
python -m minitorch train-lm --text meu_texto.txt --steps 2000 --prompt "Era uma vez"
python -m minitorch bench --models mlp cnn gpt lm              # ms por passo
python -m minitorch profile --model lm --trace passo.json       # tempo/memória por operação
```

Após `pip install -e .`, o comando `minitorch` (e `minitorch-train-mnist`) fica
disponível; `python train_mnist.py` na raiz também funciona.

**Resultados medidos** (CPU, NumPy 2.5, seed 42, acurácia de teste da última época):

| Modelo | Dataset | Configuração | Acurácia | Tempo |
|---|---|---|---|---|
| MLP 784-256-256-10 | MNIST (10k) | Adam 1e-3, 5 épocas, float64 | **98,20%** | 46–87 s |
| CNN 2×(conv3+pool) + MLP (52k parâmetros) | MNIST (10k) | Adam 1e-3, 3 épocas, float32, `--hidden 64` | **98,04%** | ~3 min |
| MLP 784-256-256-10 | Fashion-MNIST (10k) | Adam 1e-3, 5 épocas, float64 | **86,90%** (melhor época 88,03%) | ~1 min |
| ResNet compacta (5k parâmetros) | formas sintéticas | Adam 3e-3, 8 épocas, augmentation | **100%** (MLP: 81,7%) | ~4 s |
| MLP 2-16-2 | XOR | Adam 0.05, 400 passos | **100%** | < 1 s |

> Números de corridas reais (2026-11-06), reproduzíveis com os comandos acima.
> O resultado do MLP no MNIST é idêntico ao medido em 2026-09-25 na versão 0.1.
> Podem variar levemente com a biblioteca BLAS.

Resultados dos exemplos da 0.4 (dados sintéticos, segundos de CPU): GCN acerta
**97,8%** das comunidades com 10% dos rótulos (MLP: 48,9%); A2C leva o CartPole
de ~20 para **~180** passos; MLP quantizada em int8 fica **6,7× menor** com a
mesma acurácia; LBFGS chega ao ótimo da regressão logística em **18** avaliações
(Adam: 300 passos).

---

## Projetos completos de referência

Além dos exemplos curtos, `projects/` contém cinco aplicações executáveis com CLI, sementes, diretórios de experimento, métricas e artefatos auditáveis:

| Projeto | O que demonstra |
|---|---|
| [`tabular_classification`](projects/tabular_classification/) | MLP, split estratificado, normalização sem vazamento, Trainer, early stopping e checkpoint |
| [`image_classification`](projects/image_classification/) | CNN com convolução e pooling global em imagens offline |
| [`time_series_forecasting`](projects/time_series_forecasting/) | LSTM/BPTT e comparação com baseline temporal |
| [`char_language_model`](projects/char_language_model/) | tokenização, dataset causal, GPT pequeno e geração |
| [`reinforcement_learning_gridworld`](projects/reinforcement_learning_gridworld/) | Q-learning, política gulosa e avaliação independente |
| [`graph_node_classification`](projects/graph_node_classification/) | GCN semi-supervisionada em comunidades sintéticas vs baseline MLP |
| [`anomaly_autoencoder`](projects/anomaly_autoencoder/) | Detecção não supervisionada de anomalias com Autoencoder e ROC-AUC |
| [`pandas_torch_tabular_pipeline`](projects/pandas_torch_tabular_pipeline/) | Pipeline tabular FT-Transformer + predição conforme + drift + ponte opcional Pandas/PyTorch |
| [`triad_multidomain_workbench`](projects/triad_multidomain_workbench/) | Bancada multi-domínio unificando NumPy, Pandas e PyTorch (tabular, séries, grafos/EGNN, PINN+BayesOpt, alinhamento/RL) |

Exemplo: `python projects/tabular_classification/train.py --epochs 40 --seed 42 --output runs`. Veja [`projects/README.md`](projects/README.md) para instalação, comandos e limites dos datasets sintéticos.

## Novidades da versão 5.2.0

- **Reprodutibilidade unificada:** `seed_everything`, `capture_rng_state`, `restore_rng_state` e `reproducibility_context` abrangem Python, NumPy legado, MiniTorch e geradores dos módulos.
- **Gestão local de experimentos:** `ExperimentRun` registra configuração, ambiente, status e hashes dos artefatos, sem tracking remoto obrigatório.
- **Checkpoint mais completo:** retoma também Python `random` e `np.random` legado, preservando a leitura de checkpoints 5.1.x.
- **Validação mais forte:** estados de otimizadores validados antes da restauração; hiperparâmetros e configuração do Trainer rejeitam valores inválidos.
- **CLI de diagnóstico:** `python -m minitorch doctor --json` lista compatibilidade do runtime e extras instalados.
- **Status Beta explícito:** a biblioteca continua NumPy-first e educacional/experimental; não se anuncia como substituta de frameworks de produção.

Detalhes: [migração 5.2](docs/MIGRACAO_5_2.md), [release 5.2](docs/RELEASE_5_2_0.md), [guia 20](docs/guias/20-reprodutibilidade-e-gestao-de-experimentos.md) e [guia 21](docs/guias/21-projetos-de-referencia-e-fluxos-completos.md).

## Exemplos

41 scripts executáveis, todos sem rede e em segundos (`python tools/dev.py examples`).
A lista completa, com resultados típicos, está em [`examples/README.md`](examples/README.md).

| Tema | Scripts |
|---|---|
| Fundamentos | [`autograd_demo`](examples/autograd_demo.py) · [`custom_function`](examples/custom_function.py) · [`xor_mlp`](examples/xor_mlp.py) · [`linear_regression`](examples/linear_regression.py) · [`checkpoint_profiler`](examples/checkpoint_profiler.py) |
| Treino | [`moons_classifier`](examples/moons_classifier.py) · [`spirals_batchnorm`](examples/spirals_batchnorm.py) · [`trainer_callbacks`](examples/trainer_callbacks.py) · [`optimizers_advanced`](examples/optimizers_advanced.py) · [`hyperparameter_search`](examples/hyperparameter_search.py) · [`save_load_checkpoint`](examples/save_load_checkpoint.py) |
| Visão | [`resnet_shapes`](examples/resnet_shapes.py) · [`pruning_demo`](examples/pruning_demo.py) · [`explain_and_attack`](examples/explain_and_attack.py) · [`quantization_demo`](examples/quantization_demo.py) |
| Sequências e LLMs | [`rnn_sine`](examples/rnn_sine.py) · [`transformer_max_token`](examples/transformer_max_token.py) · [`char_gpt`](examples/char_gpt.py) · [`tiny_llm_lora`](examples/tiny_llm_lora.py) |
| Generativos | [`vae_shapes`](examples/vae_shapes.py) · [`gan_1d`](examples/gan_1d.py) · [`flow_moons`](examples/flow_moons.py) · [`diffusion_2d`](examples/diffusion_2d.py) · [`variational_inference`](examples/variational_inference.py) |
| Grafos | [`gnn_communities`](examples/gnn_communities.py) · [`gin_graph_classification`](examples/gin_graph_classification.py) |
| Reforço | [`rl_gridworld`](examples/rl_gridworld.py) · [`rl_cartpole`](examples/rl_cartpole.py) · [`bandits`](examples/bandits.py) |
| Avaliação e implantação | [`calibration_metrics`](examples/calibration_metrics.py) · [`export_and_report`](examples/export_and_report.py) · [`pandas_tabular_timeseries_demo`](examples/pandas_tabular_timeseries_demo.py) · [`pytorch_bridge_parity_demo`](examples/pytorch_bridge_parity_demo.py) · [`triad_numpy_pandas_pytorch_demo`](examples/triad_numpy_pandas_pytorch_demo.py) |

---

## Testes e qualidade

```bash
python tools/test_matrix.py --no-coverage # matriz completa em shards, incluindo exemplos
python tools/dev.py cov         # cobertura
python tools/dev.py lint        # ruff check + ruff format --check
python tools/dev.py apiref      # regenera docs/referencia a partir das docstrings
python -m minitorch doctor --json # diagnóstico do runtime e extras
```

- **Gradchecks nas operações centrais e extensões críticas**: convoluções,
  operações de ativação/perda, LSTM/GRU, Transformer, RoPE, GQA, scatter e
  camadas de grafos têm testes numéricos dedicados; os gradchecks complementam
  regressões determinísticas e testes de propriedades opcionais.
- **Testes que provam a matemática**: KV-cache idêntico à geração sem cache, LoRA
  mesclada igual à não mesclada, log-det do RealNVP igual ao do Jacobiano numérico,
  amostrador de difusão recuperando a distribuição com um denoiser ótimo analítico,
  KL analítica contra Monte Carlo, completude do Integrated Gradients,
  equivariância das GNNs a permutações, QAT igual à inferência inteira, física do
  CartPole contra as equações, GAE contra a definição.
- **Identidades clássicas**: a convolução transposta é testada como adjunta da
  convolução; `interpolate` reproduz valores do PyTorch; otimizadores e schedulers
  são comparados com fórmulas escritas à mão.
- **Regressões** para cada bug corrigido; **MNIST sintético offline** para o
  pipeline de treino; todos os exemplos rodam com console **cp1252** estrito.
- Os blocos Python selecionados no README, tutorial e guias são validados por testes de documentação; exemplos de execução são executados em processos isolados.
- A [referência da API](docs/referencia/README.md) é gerada das docstrings e conferida por teste.
- `RuntimeWarning` do NumPy é tratado como erro; a cobertura local 5.2.0 é descrita em `docs/COVERAGE_BRANCH_5_2_0_2026-11-26.md`. As matrizes remotas de Python/NumPy e plataformas precisam ser verificadas no CI.

---

## Novas capacidades da versão 5.1.0

- **Visão:** `PatchEmbedding`, `VisionTransformer`, `UNet`, `MobileNetV2`, depthwise-separable convolution e `StochasticDepth`.
- **Avaliação:** `KFold`, `StratifiedKFold`, `GroupKFold` e `TimeSeriesSplit`, com
  controle de grupos e lacunas temporais para reduzir vazamento de dados.
- **Augmentation:** `BatchMixup`, `BatchCutMix` e `mixed_loss`, com RNG serializável.
- **Otimização:** `Adafactor`, com segundo momento fatorado para matrizes.
- **Interoperabilidade:** adaptadores opcionais `HuggingFaceTokenizer` e `GymnasiumAdapter`, sem dependências extras no runtime básico.
- **Experimentos:** `TrainingCheckpoint`, `save_training_checkpoint`,
  `load_training_checkpoint` e `JSONLLogger`.

Consulte os [guias 12–16 sobre a expansão 5.1.0](docs/README.md#guias), os [guias 17–19 de validação e operação](docs/README.md#guias) e `docs/REFERENCIAS_E_ECOSSISTEMA.md`.

## Retomada de experimentos

O `DataLoader` oferece `state_dict()`/`load_state_dict()` e `save_state()`/`load_state()` para salvar o estado **entre épocas**. O arquivo usa NPZ com JSON, sem pickle; datasets integrados recebem fingerprint de conteúdo, e os geradores aleatórios expostos por transforms são restaurados. Veja [o guia de dados e treino](docs/guias/02-redes-e-treino.md).

## Convenções de subgradiente

As convenções em pontos não diferenciáveis (ReLU, `abs`, `clamp`, `max`, `min`, `maximum` e `minimum`) são explícitas e testadas em [Subgradientes](docs/SUBGRADIENTS.md).

## Estrutura

A raiz mantém apenas arquivos de projeto, governança, configuração e atalhos
de compatibilidade. A visão detalhada e as regras para acrescentar arquivos
estão em [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md).

```text
MiniTorch/
├── .github/workflows/       # CI, segurança, release e benchmarks
├── src/minitorch/           # pacote instalável e API pública
│   ├── functional/          # operações diferenciáveis
│   ├── nn/                  # módulos, camadas, arquiteturas e utilitários
│   ├── optim/               # otimizadores e schedulers
│   ├── rl/                  # ambientes, agentes e adaptadores
│   └── utils/               # checkpoints e utilitários internos
├── tests/                   # módulos de teste usados pela matriz determinística
│   ├── fixtures/            # dados binários de teste versionáveis
│   └── support/             # helpers exclusivos dos testes
├── docs/                    # guias, API, arquitetura e histórico organizado
│   ├── adr/                 # decisões arquiteturais
│   ├── guias/               # guias didáticos numerados
│   ├── referencia/          # referência gerada da API
│   ├── planos/              # planos técnicos
│   └── historico/           # planos, relatórios e manifestos de versões antigas
├── examples/                # exemplos pequenos e executáveis
├── projects/                # projetos de referência ponta a ponta
├── tools/                   # automação de desenvolvimento, testes e release
├── benchmarks/              # protocolos e ferramentas de medição
├── benchmark_data/          # manifesto e corpus sintético opcional
├── dist/                    # wheel, sdist e hashes da entrega local
├── train_mnist.py           # atalho de compatibilidade para o treino MNIST
├── pyproject.toml           # metadados, dependências e configuração de ferramentas
└── MANIFEST.in              # conteúdo do source distribution
```

`docs/SPEC.md` lista 200 hashes FNV-1a 64 do catálogo cuja derivação não está
documentada; os testes conferem apenas o formato da tabela e da fixture.

---

## Documentação

- [Índice da documentação](docs/README.md) — mapa de tudo em `docs/`
- [Validação 5.1.0](docs/VALIDACAO_5_1_0.md) — comandos, matriz executada e limites comprovados
- [Cobertura branch-aware 5.1.0](docs/COVERAGE_BRANCH_5_1_0_2026-11-26.md) — relatório por arquivo
- [Baseline smoke 5.1.0](docs/benchmarks/baseline-5.1.0-smoke-2026-11-26.json) — medições exploratórias, não comparativas
- [Tutorial](docs/TUTORIAL.md) — do tensor com memória ao loop de treino
- [Release 5.2.0](docs/RELEASE_5_2_0.md), [migração 5.2](docs/MIGRACAO_5_2.md), [rastreabilidade M6](docs/RASTREABILIDADE_5_2_0.md), [cobertura 5.2](docs/COVERAGE_BRANCH_5_2_0_2026-11-26.md) e adendo do Plano Mestre 5.2 *(documento não incluído nesta versão do repositório)* — mudanças, compatibilidade e estado de validação
- [Cinco projetos completos](projects/README.md) — pipelines executáveis de tabular, visão, séries temporais, linguagem e Q-learning, com artefatos auditáveis
- Guias: [1. Autograd por dentro](docs/guias/01-autograd.md) ·
  [2. Redes, otimização e treino](docs/guias/02-redes-e-treino.md) ·
  [3. Visão computacional](docs/guias/03-visao.md) ·
  [4. Sequências, atenção e texto](docs/guias/04-sequencias-e-texto.md) ·
  [5. Modelos generativos](docs/guias/05-modelos-generativos.md) ·
  [6. Autograd avançado](docs/guias/06-autograd-avancado.md) ·
  [7. Probabilidade, fluxos e difusão](docs/guias/07-probabilidade-fluxos-difusao.md) ·
  [8. LLMs modernos](docs/guias/08-llms-modernos.md) ·
  [9. Otimização e quantização](docs/guias/09-otimizacao-e-quantizacao.md) ·
  [10. Grafos e reforço](docs/guias/10-grafos-e-reforco.md) ·
  [11. Explicabilidade e ferramentas](docs/guias/11-explicabilidade-e-ferramentas.md) ·
  [12. Visão moderna: ViT e U-Net](docs/guias/12-visao-transformers-e-segmentacao.md) ·
  [13. Validação cruzada e augmentation](docs/guias/13-validacao-cruzada-e-augmentacao.md) ·
  [14. Retomada determinística e tracking](docs/guias/14-retomada-e-rastreabilidade.md) ·
  [15. Adafactor e eficiência de memória](docs/guias/15-adafactor-e-memoria.md) ·
  [16. Integrações opcionais](docs/guias/16-integracoes-opcionais.md) ·
  [17. Testes de propriedades e gradcheck](docs/guias/17-testes-de-propriedades-e-gradcheck.md) ·
  [18. Benchmarking e profiling](docs/guias/18-benchmarking-e-profiling.md) ·
  [19. Checkpoints e reprodutibilidade](docs/guias/19-checkpoints-completos-e-reprodutibilidade.md)
  [20. Reprodutibilidade e gestão de experimentos](docs/guias/20-reprodutibilidade-e-gestao-de-experimentos.md) ·
  [21. Projetos de referência e fluxos completos](docs/guias/21-projetos-de-referencia-e-fluxos-completos.md) ·
  [22. Expansões avançadas (v11)](docs/guias/22-novos-modulos-v11.md) ·
  [23. Interoperabilidade com Pandas e PyTorch](docs/guias/23-interoperabilidade-pandas-e-pytorch.md) ·
  [24. Tríade NumPy, Pandas e PyTorch em todos os domínios](docs/guias/24-triade-numpy-pandas-pytorch-todos-dominios.md)
- [Referência da API gerada](docs/referencia/README.md) — cada nome público, com assinatura
- [Visão geral da API](docs/API.md) — opções e convenções por módulo
- [Política de estabilidade](docs/ESTABILIDADE.md) — o que é API pública, SemVer e obsolescência
- [Model card](MODEL_CARD.md) — finalidade, não-finalidades, riscos e limites de uso
- [Arquitetura](docs/ARQUITETURA.md) — fita, motor do backward, Module, otimizadores
- [Tecnologias e decisões](docs/TECNOLOGIAS.md) — stack, escolhas e limites
- Plano Mestre expandido 5.1.0 *(documento não incluído nesta versão do repositório)* — especificações, runbooks M0–M5, aceitação e checklist de release
- [Rastreabilidade do plano](docs/RASTREABILIDADE_PLANO_5_1_0.md) e [ADRs](docs/adr/README.md) — requisito, evidência e decisões arquiteturais
- [Operação de release](docs/RELEASE_E_PROVENIENCIA.md) — build, instalação, manifestos, hashes e rollback
- [Plano inicial histórico](docs/historico/planos/PLANO_MESTRE_DESENVOLVIMENTO_EVOLUCAO.md) — diagnóstico e roadmap da revisão de origem
- [Estado da implementação](docs/historico/relatorios/RELATORIO_IMPLEMENTACAO_ROADMAP.md) — tarefas aplicadas, testes e pendências comprovadas
- [Relatório de baseline](docs/historico/relatorios/RELATORIO_BASELINE_MINITORCH.md) — inventário, integridade e resultados de validação
- [Plano histórico da 0.4](docs/planos/PLANO_0.4.md) — frentes, critérios de aceitação e resultados
- [Changelog](CHANGELOG.md) · [Como contribuir](CONTRIBUTING.md) · [Segurança](SECURITY.md) · [Conduta](CODE_OF_CONDUCT.md)

---

## Licença

MIT. Feito para o catálogo de portfólio — estude, faça fork, quebre e reconstrua.
