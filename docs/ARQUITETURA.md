# Arquitetura do MiniTorch

## Visão geral

MiniTorch segue o modelo **define-by-run** (*dynamic tape* / *eager autograd*),
o mesmo do PyTorch moderno:

1. Cada operação sobre um `Tensor` com `requires_grad=True` cria um nó
   `Function` na fita, que guarda as entradas (`parents`) e o necessário para
   derivar (`saved`).
2. O tensor resultante aponta para esse nó (`grad_fn`).
3. `backward()` ordena o grafo, percorre-o de trás para frente aplicando a regra
   da cadeia local de cada nó e acumula `.grad` nas folhas.

```
        x ────┐
              ├─► MatMul ─► ReLU ─► Sum ─► loss
        W ────┘                         │
                                        ▼
                                   backward()
                                        │
                              ∂L/∂W , ∂L/∂x
```

## Camadas do sistema

```
┌──────────────────────────────────────────────────────────────────┐
│ CLI (python -m minitorch) · train_mnist · examples · usuário      │
├──────────────────┬──────────────────┬────────────────────────────┤
│ training         │ models           │ text                       │
│ (Trainer,        │ (MLP, LeNet,     │ (tokenizadores char/BPE,   │
│  callbacks)      │  ResNet, VAE,    │  janelas, amostragem)      │
│                  │  GPT)            │                            │
├──────────────────┼──────────────────┼──────────────┬─────────────┤
│ nn (Module,      │ optim (15 otim. (inclui Adafactor), │ data,        │ metrics,    │
│ 90 camadas,     │ param_groups,    │ transforms   │ datasets,   │
│ Transformer,     │ 13 schedulers)   │ (samplers,   │ viz, save/  │
│ init, prune)     │                  │  augment.)   │ load        │
├──────────────────┴──────────────────┴──────────────┴─────────────┤
│ functional (activation, loss, basic, conv, normalization,         │
│             attention)                                            │
├──────────────────────────────────────────────────────────────────┤
│ autograd (grad, jacobian, hessian, gradcheck) · Tensor + Function │
│ (fita e motor do backward)                                        │
├──────────────────────────────────────────────────────────────────┤
│ NumPy (float64 por padrão; float32 opcional)                      │
└──────────────────────────────────────────────────────────────────┘
```

| Módulo | Responsabilidade |
|---|---|
| `tensor.py` | `Tensor`, 42 `Function`s primitivas (inclusive `Einsum`, `Gather`, `Prod`...), motor do backward, modos de gradiente, dtype e RNG globais, funções de criação |
| `autograd.py` | `grad()` funcional, `jacobian`, `hessian`, `vjp`, `numerical_grad`, `gradcheck` |
| `functional/` | `activation`, `loss` (perdas fundidas e compostas), `basic`, `conv` (im2col, transposta, pooling, interpolação), `normalization`, `attention` |
| `nn/` | `Module` (registro, `state_dict`, hooks), contêineres, camadas, RNNs, Transformer, perdas, `init`, `utils` (`summary`), `prune` |
| `optim/` | `Optimizer` base (grupos de parâmetros, estado por parâmetro, `state_dict`), 15 otimizadores (inclui Adafactor), `lr_scheduler` |
| `data.py`, `transforms.py` | Datasets, samplers, `DataLoader`; augmentation por amostra |
| `training.py` | `Trainer` e callbacks |
| `models.py`, `text.py` | Zoo de modelos; tokenizadores e amostragem |
| `datasets.py`, `metrics.py`, `serialization.py`, `viz.py`, `bench.py` | Dados sintéticos, métricas, `.npz` seguro, grafo em DOT, benchmarks |
| `mnist_data.py`, `train_mnist.py`, `__main__.py` | MNIST/Fashion-MNIST (download verificado), treino MLP/CNN e CLI |

## Tensor

- `data: np.ndarray` — valores; `grad: np.ndarray | None` — gradiente acumulado.
- `requires_grad` — participa da fita?; `_ctx` / `grad_fn` — `Function` que o criou.
- Folhas (`is_leaf`) têm `_ctx = None`: parâmetros e entradas do usuário.
- `__array_ufunc__ = None`: `ndarray (op) Tensor` delega ao Tensor
  (`np.ones(3) * t` devolve Tensor, não um array de objetos).
- `==` mantém identidade (tensores são hasháveis); comparações elemento a
  elemento: `<`, `>`, `eq`, `ne` (tensores `bool`, sem gradiente).

## Function

Cada operação implementa:

- `apply(*args) -> Tensor` (classmethod): forward em NumPy, `ctx = cls(*entradas)`,
  `ctx.save_for_backward(...)`, `return _wrap(saída, ctx, entradas)`.
- `backward(grad) -> tupla`: um gradiente (ou `None`) **por entrada**; o motor
  valida a aridade e acusa erro se não bater.
- `ctx.needs_input_grad` permite pular contas: em `x @ W.T` com `x` sem
  gradiente, o `MatMul` não calcula dL/dx (economiza um matmul por camada).

`_wrap` só liga o resultado à fita se a fita estiver ativa **e** alguma entrada
exigir gradiente; caso contrário o contexto é descartado e vira lixo coletável.

## O motor do backward (`_run_backward`)

1. **Ordenação topológica por DFS pós-ordem iterativa** (`_topo_order`): uma
   pilha explícita de `(nó, iterador de pais)` produz exatamente a mesma ordem
   da versão recursiva, mas sem `RecursionError` — um grafo com 5 000 nós
   encadeados (teste `test_deep_graph_has_no_recursion_limit`) funciona.
2. **Propagação reversa**: para cada nó, o gradiente acumulado é retirado do
   dicionário (`grads.pop`, liberando memória cedo), passa pelos *hooks*,
   é gravado em `.grad` se o nó for folha (ou tiver `retain_grad()`), e é
   enviado ao `backward` do nó.
3. **Broadcasting**: cada gradiente de entrada passa por `_unbroadcast`, que soma
   os eixos que o broadcasting expandiu, e é convertido ao dtype da entrada.
4. **Acúmulo**: contribuições para o mesmo tensor (grafo em diamante) somam.

Como no PyTorch, **só folhas guardam `.grad`** — intermediários não copiam
arrays à toa. `autograd.grad()` usa o mesmo motor com `accumulate=False` e
captura os gradientes das entradas pedidas sem tocar em `.grad`.

## Modos de gradiente, dtype e aleatoriedade

- `no_grad()` / `enable_grad()` / `set_grad_enabled()` alteram uma flag global
  consultada por `_wrap`; são aninháveis, reentrantes e servem como decorator.
- `set_default_dtype(np.float32)` muda o dtype de novos tensores; escalares
  Python herdam o dtype do outro operando (`t * 2.0` não promove para float64).
- `manual_seed(seed)` reinicia o gerador global usado por `randn`, pelas
  inicializações de camadas e pelo Dropout quando nenhum `rng` é passado.

## nn.Module

Registro automático via `__setattr__`:

- `Parameter` → `_parameters`; `Module` → `_modules`; nomes registrados com
  `register_buffer` → `_buffers` (arrays não treináveis, ex.: médias do BatchNorm).
- Reatribuir um nome a outro tipo (ex.: `self.bias = None`) remove o registro.
- Atribuir `Parameter`/`Module` antes de `super().__init__()` gera erro claro.

`parameters()` percorre a árvore sem repetir parâmetros compartilhados.
`state_dict()` devolve **cópias** de parâmetros e buffers com nomes
hierárquicos (`net.0.weight`); `load_state_dict()` confere chaves e shapes.
`__call__` executa *forward pre-hooks*, `forward` e *forward hooks*.

## Otimizadores e schedulers

- Estado por parâmetro criado **sob demanda** no primeiro `step()` (respeita o
  dtype atual do parâmetro). Atualizam `Parameter.data` substituindo o array;
  **não** fazem parte da fita.
- **SGD**: `g ← ∇ + λθ`; `b ← g` (1º passo) ou `μb + (1−dampening)g`;
  `d ← g + μb` (Nesterov) ou `b`; `θ ← θ − lr·d`.
- **Adam/AMSGrad**: momentos `m`, `v` com correção de viés; **AdamW** aplica o
  weight decay de forma desacoplada (`θ ← θ(1 − lr·λ)`).
- **RMSprop**, **Adadelta**, **Adagrad**, **Adamax**, **NAdam** (momento de
  Nesterov com *momentum decay*), **RAdam** (retificação da variância) e **Lion**
  (atualização pelo sinal) seguem as fórmulas do PyTorch/artigos originais.
- **Grupos de parâmetros**: cada grupo tem seus hiperparâmetros (`lr`,
  `weight_decay`...); `opt.lr` lê o 1º grupo e, atribuído, altera todos. O passo
  é `Optimizer.step()` (base) chamando `_update(p, grad, estado, grupo)` de cada
  subclasse.
- `state_dict()` é plano (`group.<g>.*`, `state.<i>.<nome>`) e cabe direto em
  `minitorch.save`; recarregar permite retomar o treino bit a bit.
- Schedulers alteram o `lr` de **cada grupo** com fórmulas fechadas a partir do
  `initial_lr` do grupo (gravado pelo primeiro scheduler), o que permite
  encadeá-los num `SequentialLR`; `ReduceLROnPlateau` reage a uma métrica.

## Dados e treino

`DataLoader` gera os índices de uma época por `batch_sampler`, `sampler`,
`shuffle` (permutação com `seed`, reprodutível e diferente a cada época) ou ordem
natural, e fatia em mini-batches. Datasets com `get_batch` (`TensorDataset`,
`Subset` deles) são indexados de uma vez com NumPy; os demais (inclusive
`TransformDataset`, que aplica *augmentation* por amostra) passam por
`collate_fn`. Com `prefetch=k`, uma única thread de fundo prepara até k lotes à frente, na
mesma ordem: a sequência de sorteios dos transforms é idêntica, então o resultado não muda.
Não há vários workers de propósito: transforms aleatórios compartilham geradores com estado,
e paralelizá-los tornaria a saída dependente do escalonamento. `pin_memory` não se aplica
(não há GPU no MiniTorch).

O `Trainer` (`training.py`) encapsula o laço: `train()` → para cada lote,
forward, perda média ponderada pelo número de amostras, backward, normalização do
gradiente acumulado pelo total de amostras da janela, clipping e passo do otimizador → métricas ponderadas pelo tamanho do lote → validação em `eval()`
sob `no_grad` → callbacks na ordem (`History` primeiro). Callbacks podem pedir
parada (`trainer.stop_training = True`) e restaurar pesos (`EarlyStopping`).

## Convolução e pooling (im2col)

1. Janelas da imagem (com stride e **dilation** por eixo) → matriz
   `(N·H'·W', C·kH·kW)` (`_im2col`).
2. Filtros → `(C·kH·kW, C_out)`; produto + bias → reshape NCHW.
3. Backward: `dW = gᵀ·cols`, `dX = col2im(g·W)` (o adjunto do im2col).

A convolução **agrupada** divide canais e pesos com `split`, aplica uma
convolução por grupo e concatena (o autograd cuida do resto); `conv1d` é a
`conv2d` com altura 1. A **convolução transposta** é o adjunto exato:
forward = `col2im(x·W)` e backward = `im2col` do gradiente — os testes conferem
`⟨conv(x), y⟩ = ⟨x, convᵀ(y)⟩`.

Max/avg pooling reutilizam o im2col por canal (`argmax` das janelas para o
max). O padding do max-pool usa `-inf`; o do avg-pool conta como zero. O pooling
adaptativo usa blocos exatos quando as dimensões são divisíveis e, senão, as
janelas da regra do PyTorch. A interpolação bilinear é um `einsum` com matrizes
de interpolação (constantes), logo diferenciável em relação à entrada.

## Poda

`nn.prune` troca `weight` por `weight_orig` (o **mesmo** objeto `Parameter`, então
otimizadores já criados continuam válidos) + buffer `weight_mask`, e um *forward
pre-hook* recalcula `weight = weight_orig · mask` antes de cada forward. O
gradiente das posições podadas é zero; `remove()` grava os zeros e devolve o
parâmetro ao nome original.

## Redes recorrentes

`RNNCell`, `LSTMCell` e `GRUCell` são composições de primitivas (matmul,
sigmoid, tanh, slices). `RNN`/`LSTM`/`GRU` fazem o laço no tempo em Python,
camada por camada; com `bidirectional=True` uma segunda célula percorre a
sequência ao contrário e as saídas das duas direções são concatenadas
(`cat`) antes da camada seguinte; `dropout` atua entre camadas só em treino. Os
estados seguem o formato do PyTorch, `(num_layers·dirs, N, H)`. A
retropropagação no tempo (BPTT) não precisa de código especial: é o mesmo
backward percorrendo um grafo mais longo — e, com a ordenação topológica
iterativa, sem limite de comprimento.

## Atenção e Transformer

`scaled_dot_product_attention` calcula `softmax(QKᵀ/√d + máscara)·V` só com
operações do Tensor: as máscaras (causal, padding, booleana ou aditiva) viram
`masked_fill(-inf)` antes do softmax, então as posições bloqueadas recebem peso
zero e gradiente zero. `MultiheadAttention` projeta Q, K e V, separa as cabeças
com `reshape` + `permute` para `(N, H, L, d)`, aplica a atenção em lote (o
`matmul` faz broadcasting dos eixos de lote) e junta as cabeças de volta.
`TransformerEncoderLayer` combina self-attention, feed-forward, conexões
residuais e LayerNorm (pós-norm ou pré-norm); `TransformerEncoder` empilha
cópias independentes (`copy.deepcopy`); `PositionalEncoding` soma a codificação
senoidal fixa (buffer).

## Estabilidade numérica

- `softmax`, `log_softmax`, `logsumexp` e `cross_entropy` subtraem o máximo.
- `cross_entropy` funde log-softmax + NLL: backward = `softmax − alvo`.
- `sigmoid` só exponencia valores ≤ 0; `binary_cross_entropy_with_logits` e
  `softplus` usam `logaddexp`; `ELU` usa `expm1` no ramo negativo.
- `binary_cross_entropy` limita o log a −100 e o denominador do gradiente a 1e-12.

## Estratégia de testes

- `gradcheck` (diferenças centrais com projeção aleatória da saída) em **todas**
  as operações, perdas e camadas, inclusive células LSTM/GRU no tempo.
- Fórmulas de referência escritas à mão para cada otimizador e scheduler.
- Regressões para cada bug corrigido; MNIST sintético offline para o pipeline
  de treino; todos os exemplos executados como testes.
- `RuntimeWarning` do NumPy é tratado como erro na suíte (`pyproject.toml`).

## Fluxo de um passo de treino

1. `opt.zero_grad()` — zera `.grad` dos parâmetros
2. `logits = model(xb)` — forward; fita construída on-the-fly
3. `loss = F.cross_entropy(logits, yb)` — escalar
4. `loss.backward()` — ordenação topológica + regras locais
5. `opt.step()` — atualiza `Parameter.data` (fora da fita)

A fita é descartada após o passo (cada forward cria nós novos): a memória é
proporcional ao grafo de uma iteração.

## Ganchos do motor: anomalias e profiler (0.4)

O motor ganhou dois ganchos **desligados por padrão**, que custam um `if` quando
inativos:

- **Anomalias**: com `autograd.detect_anomaly()` ligado, `_wrap` guarda em cada
  nó a pilha de chamadas do forward, e `_run_backward` confere se os gradientes
  que cada `Function.backward` devolveu são finitos. Ao achar NaN/Inf, levanta
  `RuntimeError` com o nome da operação e a pilha do forward.
- **Profiler**: não mexe no motor. Durante o `with profile()`, troca os métodos
  `apply` e `backward` de **todas** as subclasses de `Function` (inclusive as do
  usuário) por versões cronometradas e restaura os originais na saída. Uma pilha
  de "tempo dos filhos" separa tempo próprio de tempo total quando uma operação
  chama outra.

## Checkpoint de gradiente

`checkpoint(fn, *args)` é uma `Function` cujo forward roda `fn` sob `no_grad`
(a fita interna não existe) e cujos pais são os tensores de entrada **mais os
parâmetros** de `fn`. No backward ela recria folhas frescas, restaura o estado
do gerador global (e dos `rng` dos módulos), recalcula `fn` com gradiente e
chama `_run_backward(..., accumulate=False, capture=...)` para obter os
gradientes das entradas e dos parâmetros, que devolve ao motor externo. Os hooks
dos parâmetros são desativados na passada interna para rodarem uma vez só.

## Blocos de LLM e KV-cache

`GroupedQueryAttention` projeta Q em `n_heads` cabeças e K/V em `n_kv_heads`,
aplica RoPE com `offset = cache.length` e repete K/V por grupo (`expand` +
`reshape`, cujo backward soma os gradientes do grupo). Com `KVCache`, as chaves
e os valores novos são concatenados aos antigos e a máscara causal compara
posições absolutas (`chave ≤ offset + consulta`). O teste central confere que
processar token a token com cache produz exatamente os mesmos logits que o
forward completo.

## Grafos por scatter

Toda camada de grafo é: mensagens por aresta (`x[origem]`, uma indexação com
backward por `np.add.at`) → agregação por destino (`scatter_add`/`mean`/`max`,
`Function`s dedicadas) → transformação densa. A atenção do GAT usa
`segment_softmax` (softmax dentro de cada grupo de arestas que chegam ao mesmo
nó), composto de `exp`, `scatter_add` e indexação — o gradiente sai sozinho.

## Quantização

Fake-quant é uma `Function` com o estimador *straight-through*: o forward
arredonda e recorta; o backward deixa passar o gradiente só onde o valor estava
dentro da faixa representável. `convert` troca cada `QATLinear` por
`QuantizedLinear`, que quantiza a entrada com os parâmetros calibrados, acumula
`(q_x − z_x)·q_wᵀ` em inteiros e reescala uma vez por `s_x·s_w` — o mesmo grid
do QAT, por isso as saídas coincidem.

## Aprendizado por reforço

Os ambientes são classes NumPy com a API do Gymnasium. Os agentes usam
`Categorical` (de `distributions`) para amostrar ações e calcular `log π`, e o
autograd para os gradientes de política e de valor; o DQN usa `gather` para
selecionar `Q(s, a)` e uma cópia profunda da rede como rede-alvo.


## Extensões da versão 5.1.0

A camada de avaliação permanece fora do core matemático: `model_selection` devolve
índices NumPy e não conhece modelos/otimizadores. `batch_augment` transforma arrays
antes da entrada no `Tensor`. As novas arquiteturas de visão compõem blocos `nn`
existentes. Adafactor segue o contrato de `Optimizer` e serializa somente estatísticas
necessárias. O checkpoint de treino é uma camada de orquestração: coordena estados
sem alterar o mecanismo de autograd.

A 5.1.0 também adiciona blocos depthwise-separable e inverted-residual para
MobileNetV2. Eles reutilizam convolução agrupada, normalização e ativações do core;
não introduzem um runtime acelerado nem pesos pré-treinados.


## Extensões 5.1.0 sem alterar o núcleo NumPy

A expansão 5.1.0 adiciona quatro áreas com contratos independentes: (1) validação de
modelos em `model_selection.py`; (2) augmentation em lote em `batch_augment.py`;
(3) blocos e modelos visuais em `nn/vision.py` e `models.py`; e (4) adaptadores
opcionais para formatos/ambientes externos em `tokenizers.py` e
`rl/gymnasium_adapter.py`. Esses módulos não criam uma segunda implementação de
Tensor nem introduzem imports externos na inicialização do pacote.

Adafactor fica isolado em `optim/adafactor.py`, respeitando o protocolo do
`Optimizer` e o hook de validação do estado. A retomada de treino preserva modelo,
otimizador, scheduler, época, DataLoader e geradores aleatórios em um checkpoint
NPZ/JSON sem pickle. Os adaptadores opcionais são carregados sob demanda; os
contratos não suportados (espaços Gymnasium compostos) falham explicitamente em
vez de achatarem dados e perderem semântica.


## Expansões de visão da versão 5.1.0

A API de visão moderna acrescenta `PatchEmbedding`, `StochasticDepth`,
`DepthwiseSeparableConv2d` e `InvertedResidual` em `minitorch.nn.vision`, além
de `VisionTransformer`, `UNet` e `MobileNetV2` em `minitorch.models`. Os modelos
são inicializados do zero: a distribuição não inclui pesos pré-treinados. ViT
exige dimensões de imagem compatíveis com os patches; U-Net valida a
divisibilidade espacial necessária à profundidade configurada. Consulte o
[guia 12](guias/12-visao-transformers-e-segmentacao.md) e a
[migração 5.1](MIGRACAO_5_1.md).

## Reprodutibilidade e gestão de experimentos — 5.2.0

O módulo `minitorch.reproducibility` é uma camada adjacente ao Tensor/autograd:
`seed_everything` sincroniza `random`, `numpy.random` legado, o gerador global
MiniTorch e os `Generator` encontrados como atributos diretos dos módulos. O
módulo também captura/restaura o estado desses geradores em um objeto JSON-safe.
A restauração valida o estado antes do commit e desfaz alterações se uma fonte
aleatória for incompatível. `reproducibility_context` implementa um escopo
local que restaura o estado anterior ao sair.

A semeadura não promete determinismo universal: bibliotecas externas, processos,
threads BLAS, arquitetura de CPU e versões distintas de Python/NumPy podem
alterar resultados. Os RNGs globais de Python/NumPy também não devem ser usados
como estado compartilhado de execuções paralelas. Prefira geradores locais e
processos isolados quando houver concorrência.

`minitorch.experiment.ExperimentRun` fornece proveniência offline para uma
execução. O diretório contém `config.json`, `environment.json` e
`manifest.json`; artefatos entram no manifesto apenas depois de
`record_artifact`, com tamanho e SHA-256. A escrita dos metadados é atômica e
`path_for` recusa caminhos absolutos, `..` e escapes por symlink. O objeto não
substitui logger, checkpoint, rastreamento de métricas nem backup externo.

O checkpoint de treinamento incorpora o snapshot RNG no schema existente,
mantendo compatibilidade de leitura com checkpoints 5.1.x que não o contêm.
A captura torna possível reproduzir o próximo uso dos geradores cobertos, mas
não transforma o MiniTorch em um sistema de treinamento distribuído ou
bit-a-bit entre plataformas.

## Estudos de caso e fronteira com aplicações

A pasta `projects/` reúne sete programas de ponta a ponta que conectam dados,
modelo, treino, avaliação e artefatos: tabular, imagens sintéticas, séries
temporais, linguagem em caracteres, Q-learning, classificação de nós em grafos
(GCN) e detecção não supervisionada de anomalias (Autoencoder). Eles são aplicações
de referência e smoke tests de integração, não modelos pré-treinados ou provas de
validade científica em datasets de domínio real. O projeto tabular aceita CSV
local, permitindo substituir o dataset sintético por dados cujo uso e licença
o pesquisador verificou.

## Extensões modulares avançadas (v11)

Os 18 submódulos adicionais estendem o framework sobre o mesmo núcleo NumPy sem
novas dependências obrigatórias, priorizando vetorização BLAS e menor número de nós
na fita:

- **Álgebra linear e otimização (`linalg`, `optim.modern`, `bayes_opt`):**
  primitivas diferenciáveis (`solve`, `inv`, `logdet`, `trace`, `matrix_power`);
  otimizadores `Muon` (ortogonalização Newton-Schulz), `SophiaG` e `SignSGD`;
  GP exato via Cholesky com matriz de Gram BLAS e reutilização de distâncias na
  busca de hiperparâmetros (`GaussianProcessSurrogate`, `BayesianOptimizer`).
- **Blocos modernos (`nn.ssm_moe`, `nn.ssm`, `nn.peft`, `nn.attention_vision`,
  `nn.tabular`, `nn.geometric`):** `SelectiveSSM` causal com inferência passo a
  passo equivalente ao forward; `SparseMoE` com despacho esparso por especialista
  via `scatter_add` (evitando computar especialistas inativos); `IA3Linear` e
  `BottleneckAdapter`; `CBAM2d`, `ConvNeXtTiny` e `FeaturePyramidNeck`;
  `FTTransformer` e `TabResNetBlock`; `DeepSets`, `PointNetClassifier`,
  `EGNNLayer` (invariância/equivariância E(n) exata) e `chamfer_distance` por
  expansão de Gram BLAS sem tensor 4D.
- **Dinâmica contínua, física e séries (`flow_matching`, `pinn`, `timeseries`):**
  `odeint` diferenciável (Euler/Midpoint/RK4) e `ConditionalFlowMatching`;
  `SIREN`/`PINNNet` com propagação analítica diferenciável de jatos `(u, du/dx, d²u/dx²)`
  dispensando dupla diferenciação reversa; `RevIN`, `MovingAvgDecomposition` fundido
  em `avg_pool1d`, `NLinear`, `DLinear` e `PatchTST` com extração vetorizada de patches.
- **Alinhamento, confiabilidade e diagnóstico (`rl.PPO`, `alignment`, `distillation`,
  `uncertainty`, `evaluation`, `diagnostics`):** `PPO` recortado com GAE; perdas
  `dpo_loss`, `ipo_loss`, `simpo_loss`, `orpo_loss`, `info_nce_loss` e
  `distillation_loss`; `TemperatureScaler` e `SplitConformalClassifier`; métricas de
  ranking, drift e equidade; inspeção não invasiva de gradientes e ativações.
- **Interoperabilidade opcional (`interop_pandas`, `interop_torch`):** carregamento
  tardio sob demanda sem poluir o núcleo NumPy. Em Pandas: pré-processamento tabular
  stateful sem vazamento (`DataFramePreprocessor`), janelas causais multi-entidade,
  painéis de drift/equidade e leaderboard de `ExperimentRun`. Em PyTorch: tradução
  recursiva bidirecional de árvores `nn.Module` com fusão automática de `LoRALinear`
  e `IA3Linear`, oráculos de paridade forward/backward/otimizador, exportação
  TorchScript/ONNX e benchmark comparativo (`benchmarks/compare_pytorch.py`).
- **Tríade unificada em todos os domínios (`interop_domains`, `interop_hub`):**
  conecta `NumPy`, `Pandas` e `PyTorch` nos 15 domínios de DL do projeto — fita
  autograd em DataFrame, grafos/nuvens 3D (`graph_from_dataframes`,
  `pointcloud_dataframe_to_tensor`), preferências DPO/SimPO/ORPO, trajetórias
  ODE/Flow Matching, solução e validação de jatos PINN contra dupla diferenciação
  do PyTorch (`verify_pinn_jet_vs_torch_autograd`), previsão temporal, auditoria
  de quantização `int8`, rollouts RL, auditoria conforme, `BayesianOptimizer`,
  orquestrador `TriadSession` e tradutor estendido (`convert_extended_module_to_torch`,
  `export_rl_policy_to_torch`).

## Comportamentos conhecidos (decididos e mantidos)

- **Inteiros:** operações entre inteiros produzem `float64` (padrão do pacote). Não é um erro; é a convenção didática escolhida.
- **Empates no `max`/`min`:** o gradiente é dividido igualmente entre os elementos empatados (ver `SUBGRADIENTS.md`).
- **`DataLoader`:** uma amostra precisa ser tupla ou lista de arrays. Outros formatos de amostra não são suportados pelo coletor padrão.
