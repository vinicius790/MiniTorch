# `minitorch.nn` — Camadas e módulos

Camadas, contêineres, perdas e utilitários de rede neural (estilo ``torch.nn``).

| Nome | Tipo | Descrição |
|---|---|---|
| [`Module`](#module) | classe | Base para camadas e modelos (estilo ``torch.nn.Module``). |
| [`Parameter`](#parameter) | classe | Tensor treinável: sempre folha e, por padrão, ``requires_grad=True``. |
| [`RemovableHandle`](#removablehandle) | classe | Devolvido ao registrar um hook; ``handle.remove()`` desfaz o registro. |
| [`IncompatibleKeys`](#incompatiblekeys) | classe | Resultado de ``load_state_dict(strict=False)``. |
| [`Sequential`](#sequential) | classe | Encadeia módulos: a saída de cada um é a entrada do próximo. |
| [`ModuleList`](#modulelist) | classe | Lista de módulos registrados (o ``forward`` é escrito pelo usuário). |
| [`ModuleDict`](#moduledict) | classe | Dicionário de módulos registrados. |
| [`Identity`](#identity) | classe | Devolve a entrada sem alterações (útil como placeholder). |
| [`Linear`](#linear) | classe | Camada linear: ``y = x @ Wᵀ + b`` com W de shape (out_features, in_features). |
| [`Bilinear`](#bilinear) | classe | y_k = x1ᵀ · W_k · x2 + b_k — interação multiplicativa entre duas entradas. |
| [`Flatten`](#flatten) | classe | Achata as dimensões ``start_dim..end_dim`` (padrão: tudo menos o lote). |
| [`Unflatten`](#unflatten) | classe | Expande a dimensão ``dim`` em ``unflattened_size`` (inverso de Flatten). |
| [`Conv1d`](#conv1d) | classe | Convolução 1D sobre (N, C, L) — séries temporais, áudio, texto. |
| [`Conv2d`](#conv2d) | classe | Convolução 2D NCHW via im2col + matmul (educacional). |
| [`ConvTranspose2d`](#convtranspose2d) | classe | Convolução transposta 2D: aumenta a resolução (decoders, autoencoders, GANs). |
| [`MaxPool1d`](#maxpool1d) | classe | Max pooling 1D sobre (N, C, L). |
| [`AvgPool1d`](#avgpool1d) | classe | Average pooling 1D sobre (N, C, L). |
| [`MaxPool2d`](#maxpool2d) | classe | Max pooling 2D sobre (N, C, H, W); ``stride`` padrão = ``kernel_size``. |
| [`AvgPool2d`](#avgpool2d) | classe | Average pooling 2D sobre (N, C, H, W); o padding conta como zero. |
| [`AdaptiveAvgPool2d`](#adaptiveavgpool2d) | classe | Average pooling com saída de tamanho fixo (``AdaptiveAvgPool2d(1)`` = global). |
| [`AdaptiveMaxPool2d`](#adaptivemaxpool2d) | classe | Max pooling com tamanho de saída fixo ``output_size``. |
| [`Upsample`](#upsample) | classe | Redimensiona (N, C, H, W) por ``size`` ou ``scale_factor`` ('nearest'/'bilinear'). |
| [`PixelShuffle`](#pixelshuffle) | classe | Rearranja (N, C·r², H, W) em (N, C, H·r, W·r) (super-resolução). |
| [`PixelUnshuffle`](#pixelunshuffle) | classe | Inverso do ``PixelShuffle``: (N, C, H·r, W·r) → (N, C·r², H, W). |
| [`PatchEmbedding`](#patchembedding) | classe | Converte uma imagem NCHW em uma sequência de tokens de patches. |
| [`StochasticDepth`](#stochasticdepth) | classe | DropPath por amostra para regularizar caminhos residuais. |
| [`DepthwiseSeparableConv2d`](#depthwiseseparableconv2d) | classe | Convolução depthwise 2D espacial seguida de projeção pointwise 1×1. |
| [`InvertedResidual`](#invertedresidual) | classe | Bloco MobileNetV2: expansão, depthwise e projeção linear com atalho opcional. |
| [`Dropout`](#dropout) | classe | Em treino zera cada elemento com probabilidade ``p`` e escala o resto por 1/(1-p); em ``eval()`` é a identidade. |
| [`BatchNorm1d`](#batchnorm1d) | classe | BatchNorm para (N, C) ou (N, C, L). |
| [`BatchNorm2d`](#batchnorm2d) | classe | BatchNorm para (N, C, H, W). |
| [`LayerNorm`](#layernorm) | classe | Normaliza as últimas dimensões (``normalized_shape``) de cada amostra. |
| [`RMSNorm`](#rmsnorm) | classe | RMSNorm sobre as últimas dimensões: escala aprendida, sem bias nem centralização. |
| [`GroupNorm`](#groupnorm) | classe | Normaliza grupos de canais por amostra (independe do tamanho do lote). |
| [`InstanceNorm2d`](#instancenorm2d) | classe | Normaliza cada canal de cada imagem (transferência de estilo, GANs). |
| [`Embedding`](#embedding) | classe | Tabela de vetores (num_embeddings, embedding_dim) indexada por inteiros. |
| [`RNNCell`](#rnncell) | classe | h' = tanh(x W_ihᵀ + b_ih + h W_hhᵀ + b_hh) (ou ReLU). |
| [`LSTMCell`](#lstmcell) | classe | Célula LSTM (portões i, f, g, o): c' = f⊙c + i⊙g, h' = o⊙tanh(c'). |
| [`GRUCell`](#grucell) | classe | Célula GRU: r, z portões; n = tanh(x_n + r⊙h_n); h' = (1-z)⊙n + z⊙h. |
| [`RNN`](#rnn) | classe | RNN de Elman. Devolve ``(saídas, h_n)``. |
| [`LSTM`](#lstm) | classe | LSTM. Devolve ``(saídas, (h_n, c_n))``. |
| [`GRU`](#gru) | classe | GRU. Devolve ``(saídas, h_n)``. |
| [`MultiheadAttention`](#multiheadattention) | classe | Atenção multi-cabeça com projeções Q, K, V e de saída. |
| [`TransformerEncoderLayer`](#transformerencoderlayer) | classe | Bloco do encoder: self-attention + feed-forward, cada um com residual e LayerNorm. |
| [`TransformerEncoder`](#transformerencoder) | classe | Pilha de ``num_layers`` cópias **independentes** de ``encoder_layer``. |
| [`TransformerDecoderLayer`](#transformerdecoderlayer) | classe | Bloco do decoder: self-attention (causal) + cross-attention sobre a memória do encoder + feed-forward, cada um com residual e LayerNorm (pós ou pré-norm). |
| [`TransformerDecoder`](#transformerdecoder) | classe | Pilha de ``num_layers`` cópias **independentes** de ``decoder_layer``. |
| [`Transformer`](#transformer) | classe | Transformer encoder-decoder completo (Vaswani et al., 2017), como ``nn.Transformer``. |
| [`PositionalEncoding`](#positionalencoding) | classe | Codificação posicional senoidal (fixa, buffer ``pe``) somada à entrada. |
| [`RotaryEmbedding`](#rotaryembedding) | classe | Embedding posicional rotativo para cabeças de dimensão ``dim`` (par). |
| [`SwiGLU`](#swiglu) | classe | FFN com porta SiLU: ``W₂(SiLU(W₁x) ⊙ W₃x)``. |
| [`GroupedQueryAttention`](#groupedqueryattention) | classe | Atenção causal com ``n_kv_heads`` grupos de K/V, RoPE opcional e KV-cache. |
| [`KVCache`](#kvcache) | classe | Chaves e valores já calculados de uma camada de atenção (geração incremental). |
| [`LoRALinear`](#loralinear) | classe | Envolve uma ``Linear`` congelada com um adaptador de posto ``r``. |
| [`GCNConv`](#gcnconv) | classe | Convolução de grafo com normalização simétrica e laços próprios. |
| [`SAGEConv`](#sageconv) | classe | GraphSAGE: ``W_self·xᵢ + W_vizinhos·agg_{j→i}(xⱼ)``, ``aggr`` em mean/sum/max. |
| [`GATConv`](#gatconv) | classe | Atenção em grafos com ``heads`` cabeças. |
| [`GINConv`](#ginconv) | classe | Graph Isomorphism Network: ``mlp((1 + ε)·xᵢ + Σ_{j→i} xⱼ)``. |
| [`ReLU`](#relu) | classe | ``max(x, 0)``. |
| [`ReLU6`](#relu6) | classe | ``min(max(x, 0), 6)``. |
| [`LeakyReLU`](#leakyrelu) | classe | ``x`` se positivo, senão ``negative_slope · x``. |
| [`PReLU`](#prelu) | classe | LeakyReLU com inclinação **aprendida**: uma para todos ou uma por canal. |
| [`ELU`](#elu) | classe | ``x`` se positivo, senão ``alpha · (exp(x) − 1)``. |
| [`SELU`](#selu) | classe | ELU escalada auto-normalizante (Klambauer et al., 2017). |
| [`GELU`](#gelu) | classe | Gaussian Error Linear Unit: ``x · Φ(x)`` (``approximate='tanh'`` usa a aproximação). |
| [`SiLU`](#silu) | classe | SiLU/Swish: ``x · sigmoid(x)``. |
| [`Mish`](#mish) | classe | Mish: ``x · tanh(softplus(x))``. |
| [`Sigmoid`](#sigmoid) | classe | Sigmoide logística. |
| [`Hardsigmoid`](#hardsigmoid) | classe | Aproximação linear por partes da sigmoide: ``clip(x/6 + 1/2, 0, 1)``. |
| [`Hardswish`](#hardswish) | classe | ``x · hardsigmoid(x)`` (MobileNetV3). |
| [`Hardtanh`](#hardtanh) | classe | ``clip(x, min_val, max_val)``. |
| [`Tanh`](#tanh) | classe | Tangente hiperbólica. |
| [`Softsign`](#softsign) | classe | ``x / (1 + \|x\|)``. |
| [`Softplus`](#softplus) | classe | ``log(1 + exp(βx)) / β``, versão suave da ReLU. |
| [`LogSigmoid`](#logsigmoid) | classe | ``log(sigmoid(x))`` estável. |
| [`GLU`](#glu) | classe | Gated Linear Unit: divide ``axis`` ao meio e devolve ``a · sigmoid(b)``. |
| [`Softmax`](#softmax) | classe | Softmax ao longo de ``axis``. |
| [`LogSoftmax`](#logsoftmax) | classe | Log-softmax ao longo de ``axis``. |
| [`MSELoss`](#mseloss) | classe | Erro quadrático médio. |
| [`L1Loss`](#l1loss) | classe | Erro absoluto médio. |
| [`SmoothL1Loss`](#smoothl1loss) | classe | L1 suavizada perto de zero (quadrática abaixo de ``beta``). |
| [`HuberLoss`](#huberloss) | classe | Perda de Huber: quadrática até ``delta``, linear depois. |
| [`GaussianNLLLoss`](#gaussiannllloss) | classe | NLL gaussiana com variância prevista pelo modelo. |
| [`PoissonNLLLoss`](#poissonnllloss) | classe | NLL de Poisson para contagens. |
| [`CrossEntropyLoss`](#crossentropyloss) | classe | Entropia cruzada sobre logits, com ``label_smoothing``, pesos por classe e ``ignore_index``. |
| [`NLLLoss`](#nllloss) | classe | Log-verossimilhança negativa sobre log-probabilidades. |
| [`BCELoss`](#bceloss) | classe | Entropia cruzada binária sobre probabilidades. |
| [`BCEWithLogitsLoss`](#bcewithlogitsloss) | classe | Entropia cruzada binária sobre logits (estável). |
| [`FocalLoss`](#focalloss) | classe | Focal loss binária sobre logits (``sigmoid_focal_loss``). |
| [`KLDivLoss`](#kldivloss) | classe | Divergência KL entre log-probabilidades previstas e o alvo. |
| [`MarginRankingLoss`](#marginrankingloss) | classe | Perda de ranking com margem entre dois escores. |
| [`HingeEmbeddingLoss`](#hingeembeddingloss) | classe | Perda hinge para pares semelhantes (+1) e diferentes (−1). |
| [`CosineEmbeddingLoss`](#cosineembeddingloss) | classe | Perda por similaridade de cosseno entre pares. |
| [`TripletMarginLoss`](#tripletmarginloss) | classe | Perda de tripleto: âncora mais perto do positivo que do negativo. |
| [`MultiMarginLoss`](#multimarginloss) | classe | Hinge multiclasse com margem. |
| `functional` | módulo | Alias de :mod:`minitorch.functional` (permite ``from minitorch.nn import functional as F``). |
| `graph` | módulo | Redes neurais de grafos por passagem de mensagens. |
| `init` | módulo | Inicializações de pesos (estilo ``torch.nn.init``). |
| `llm` | módulo | Blocos de LLMs modernos: RoPE, SwiGLU, atenção com grupos de K/V e KV-cache. |
| `lora` | módulo | LoRA — adaptação de baixo posto (Hu et al., 2021). |
| `peft` | módulo | PEFT extra: IA³ (Liu et al., 2022) e adaptador gargalo (Houlsby et al., 2019). |
| `ssm` | módulo | Modelos de espaço de estados seletivo (Mamba/SSM) e camadas Sparse Mixture-of-Experts. |
| `ssm_moe` | módulo | Blocos auxiliares para SSM/MoE: LayerScale, viés ALiBi e roteador top-k. |
| `attention_vision` | módulo | Blocos modernos de visão 2D: SE, CBAM, ConvNeXt e Feature Pyramid Neck (FPN). |
| `geometric` | módulo | Redes geométricas 3D e equivariantes: DeepSets, TNet, PointNet, EGNN e Chamfer. |
| `tabular` | módulo | Blocos de Deep Learning tabular: Tokenizers de features, TabResNet e FT-Transformer. |
| `prune` | módulo | Poda (pruning) de pesos no estilo ``torch.nn.utils.prune``. |
| `utils` | módulo | Utilitários: clipping de gradiente, parâmetros ↔ vetor, ``summary`` e poda (``prune``). |

## Detalhes

### Module

```python
Module() -> 'None'
```

Base para camadas e modelos (estilo ``torch.nn.Module``).

### Parameter

```python
Parameter(data: 'Any', name: 'str' = '', requires_grad: 'bool' = True) -> 'None'
```

Tensor treinável: sempre folha e, por padrão, ``requires_grad=True``.

### RemovableHandle

```python
RemovableHandle(hooks: 'Dict[int, Callable]') -> 'None'
```

Devolvido ao registrar um hook; ``handle.remove()`` desfaz o registro.

### IncompatibleKeys

```python
IncompatibleKeys(missing_keys: List[str], unexpected_keys: List[str])
```

Resultado de ``load_state_dict(strict=False)``.

### Sequential

```python
Sequential(*modules: 'Union[Module, Mapping[str, Module]]') -> 'None'
```

Encadeia módulos: a saída de cada um é a entrada do próximo.

### ModuleList

```python
ModuleList(modules: 'Optional[Iterable[Module]]' = None) -> 'None'
```

Lista de módulos registrados (o ``forward`` é escrito pelo usuário).

### ModuleDict

```python
ModuleDict(modules: 'Optional[Mapping[str, Module]]' = None) -> 'None'
```

Dicionário de módulos registrados.

### Identity

```python
Identity() -> 'None'
```

Devolve a entrada sem alterações (útil como placeholder).

### Linear

```python
Linear(in_features: 'int', out_features: 'int', bias: 'bool' = True, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Camada linear: ``y = x @ Wᵀ + b`` com W de shape (out_features, in_features).

### Bilinear

```python
Bilinear(in1_features: 'int', in2_features: 'int', out_features: 'int', bias: 'bool' = True, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

y_k = x1ᵀ · W_k · x2 + b_k — interação multiplicativa entre duas entradas.

### Flatten

```python
Flatten(start_dim: 'int' = 1, end_dim: 'int' = -1) -> 'None'
```

Achata as dimensões ``start_dim..end_dim`` (padrão: tudo menos o lote).

### Unflatten

```python
Unflatten(dim: 'int', unflattened_size: 'Sequence[int]') -> 'None'
```

Expande a dimensão ``dim`` em ``unflattened_size`` (inverso de Flatten).

### Conv1d

```python
Conv1d(in_channels: 'int', out_channels: 'int', kernel_size: 'int', stride: 'int' = 1, padding: 'Union[int, str]' = 0, dilation: 'int' = 1, groups: 'int' = 1, bias...)
```

Convolução 1D sobre (N, C, L) — séries temporais, áudio, texto.

### Conv2d

```python
Conv2d(in_channels: 'int', out_channels: 'int', kernel_size: 'IntPair', stride: 'IntPair' = 1, padding: 'Union[IntPair, str]' = 0, dilation: 'IntPair' = 1, groups:...)
```

Convolução 2D NCHW via im2col + matmul (educacional).

### ConvTranspose2d

```python
ConvTranspose2d(in_channels: 'int', out_channels: 'int', kernel_size: 'IntPair', stride: 'IntPair' = 1, padding: 'IntPair' = 0, output_padding: 'IntPair' = 0, bias: 'bool' ...)
```

Convolução transposta 2D: aumenta a resolução (decoders, autoencoders, GANs).

### MaxPool1d

```python
MaxPool1d(kernel_size: 'IntPair', stride: 'Optional[IntPair]' = None, padding: 'IntPair' = 0) -> 'None'
```

Max pooling 1D sobre (N, C, L).

### AvgPool1d

```python
AvgPool1d(kernel_size: 'IntPair', stride: 'Optional[IntPair]' = None, padding: 'IntPair' = 0) -> 'None'
```

Average pooling 1D sobre (N, C, L).

### MaxPool2d

```python
MaxPool2d(kernel_size: 'IntPair', stride: 'Optional[IntPair]' = None, padding: 'IntPair' = 0) -> 'None'
```

Max pooling 2D sobre (N, C, H, W); ``stride`` padrão = ``kernel_size``.

### AvgPool2d

```python
AvgPool2d(kernel_size: 'IntPair', stride: 'Optional[IntPair]' = None, padding: 'IntPair' = 0) -> 'None'
```

Average pooling 2D sobre (N, C, H, W); o padding conta como zero.

### AdaptiveAvgPool2d

```python
AdaptiveAvgPool2d(output_size: 'IntPair') -> 'None'
```

Average pooling com saída de tamanho fixo (``AdaptiveAvgPool2d(1)`` = global).

### AdaptiveMaxPool2d

```python
AdaptiveMaxPool2d(output_size: 'IntPair') -> 'None'
```

Max pooling com tamanho de saída fixo ``output_size``.

### Upsample

```python
Upsample(size: 'Optional[IntPair]' = None, scale_factor: 'Optional[Union[float, Sequence[float]]]' = None, mode: 'str' = 'nearest', align_corners: 'bool' = False) ->...)
```

Redimensiona (N, C, H, W) por ``size`` ou ``scale_factor`` ('nearest'/'bilinear').

### PixelShuffle

```python
PixelShuffle(upscale_factor: 'int') -> 'None'
```

Rearranja (N, C·r², H, W) em (N, C, H·r, W·r) (super-resolução).

### PixelUnshuffle

```python
PixelUnshuffle(downscale_factor: 'int') -> 'None'
```

Inverso do ``PixelShuffle``: (N, C, H·r, W·r) → (N, C·r², H, W).

### PatchEmbedding

```python
PatchEmbedding(in_channels: 'int', embed_dim: 'int', patch_size: 'Union[int, tuple[int, int]]' = 16, bias: 'bool' = True, rng: 'Optional[np.random.Generator]' = None) -> '...)
```

Converte uma imagem NCHW em uma sequência de tokens de patches.

### StochasticDepth

```python
StochasticDepth(p: 'float' = 0.0, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

DropPath por amostra para regularizar caminhos residuais.

### DepthwiseSeparableConv2d

```python
DepthwiseSeparableConv2d(in_channels: 'int', out_channels: 'int', kernel_size: 'int' = 3, stride: 'int' = 1, padding: 'int' = 1, bias: 'bool' = False, rng: 'Optional[np.random.Gener...)
```

Convolução depthwise 2D espacial seguida de projeção pointwise 1×1.

### InvertedResidual

```python
InvertedResidual(in_channels: 'int', out_channels: 'int', stride: 'int' = 1, expansion: 'int' = 6, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Bloco MobileNetV2: expansão, depthwise e projeção linear com atalho opcional.

### Dropout

```python
Dropout(p: 'float' = 0.5, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Em treino zera cada elemento com probabilidade ``p`` e escala o resto por 1/(1-p); em ``eval()`` é a identidade.

### BatchNorm1d

```python
BatchNorm1d(num_features: 'int', eps: 'float' = 1e-05, momentum: 'float' = 0.1, affine: 'bool' = True, track_running_stats: 'bool' = True) -> 'None'
```

BatchNorm para (N, C) ou (N, C, L).

### BatchNorm2d

```python
BatchNorm2d(num_features: 'int', eps: 'float' = 1e-05, momentum: 'float' = 0.1, affine: 'bool' = True, track_running_stats: 'bool' = True) -> 'None'
```

BatchNorm para (N, C, H, W).

### LayerNorm

```python
LayerNorm(normalized_shape: 'Union[int, Sequence[int]]', eps: 'float' = 1e-05, elementwise_affine: 'bool' = True) -> 'None'
```

Normaliza as últimas dimensões (``normalized_shape``) de cada amostra.

### RMSNorm

```python
RMSNorm(normalized_shape: 'Union[int, Sequence[int]]', eps: 'float' = 1e-06, elementwise_affine: 'bool' = True) -> 'None'
```

RMSNorm sobre as últimas dimensões: escala aprendida, sem bias nem centralização.

### GroupNorm

```python
GroupNorm(num_groups: 'int', num_channels: 'int', eps: 'float' = 1e-05, affine: 'bool' = True) -> 'None'
```

Normaliza grupos de canais por amostra (independe do tamanho do lote).

### InstanceNorm2d

```python
InstanceNorm2d(num_features: 'int', eps: 'float' = 1e-05, affine: 'bool' = False) -> 'None'
```

Normaliza cada canal de cada imagem (transferência de estilo, GANs).

### Embedding

```python
Embedding(num_embeddings: 'int', embedding_dim: 'int', padding_idx: 'Optional[int]' = None, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Tabela de vetores (num_embeddings, embedding_dim) indexada por inteiros.

### RNNCell

```python
RNNCell(input_size: 'int', hidden_size: 'int', bias: 'bool' = True, nonlinearity: 'str' = 'tanh', rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

h' = tanh(x W_ihᵀ + b_ih + h W_hhᵀ + b_hh) (ou ReLU).

### LSTMCell

```python
LSTMCell(input_size: 'int', hidden_size: 'int', bias: 'bool' = True, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Célula LSTM (portões i, f, g, o): c' = f⊙c + i⊙g, h' = o⊙tanh(c').

### GRUCell

```python
GRUCell(input_size: 'int', hidden_size: 'int', bias: 'bool' = True, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Célula GRU: r, z portões; n = tanh(x_n + r⊙h_n); h' = (1-z)⊙n + z⊙h.

### RNN

```python
RNN(input_size: 'int', hidden_size: 'int', num_layers: 'int' = 1, nonlinearity: 'str' = 'tanh', bias: 'bool' = True, batch_first: 'bool' = False, dropout: 'floa...)
```

RNN de Elman. Devolve ``(saídas, h_n)``.

### LSTM

```python
LSTM(input_size: 'int', hidden_size: 'int', num_layers: 'int' = 1, bias: 'bool' = True, batch_first: 'bool' = False, dropout: 'float' = 0.0, bidirectional: 'bool...)
```

LSTM. Devolve ``(saídas, (h_n, c_n))``.

### GRU

```python
GRU(input_size: 'int', hidden_size: 'int', num_layers: 'int' = 1, bias: 'bool' = True, batch_first: 'bool' = False, dropout: 'float' = 0.0, bidirectional: 'bool...)
```

GRU. Devolve ``(saídas, h_n)``.

### MultiheadAttention

```python
MultiheadAttention(embed_dim: 'int', num_heads: 'int', dropout: 'float' = 0.0, bias: 'bool' = True, batch_first: 'bool' = False, rng: 'Optional[np.random.Generator]' = None) -...)
```

Atenção multi-cabeça com projeções Q, K, V e de saída.

### TransformerEncoderLayer

```python
TransformerEncoderLayer(d_model: 'int', nhead: 'int', dim_feedforward: 'int' = 2048, dropout: 'float' = 0.1, activation: 'str' = 'relu', layer_norm_eps: 'float' = 1e-05, batch_firs...)
```

Bloco do encoder: self-attention + feed-forward, cada um com residual e LayerNorm.

### TransformerEncoder

```python
TransformerEncoder(encoder_layer: 'TransformerEncoderLayer', num_layers: 'int', norm: 'Optional[Module]' = None) -> 'None'
```

Pilha de ``num_layers`` cópias **independentes** de ``encoder_layer``.

### TransformerDecoderLayer

```python
TransformerDecoderLayer(d_model: 'int', nhead: 'int', dim_feedforward: 'int' = 2048, dropout: 'float' = 0.1, activation: 'str' = 'relu', layer_norm_eps: 'float' = 1e-05, batch_firs...)
```

Bloco do decoder: self-attention (causal) + cross-attention sobre a memória do encoder + feed-forward, cada um com residual e LayerNorm (pós ou pré-norm).

### TransformerDecoder

```python
TransformerDecoder(decoder_layer: 'TransformerDecoderLayer', num_layers: 'int', norm: 'Optional[Module]' = None) -> 'None'
```

Pilha de ``num_layers`` cópias **independentes** de ``decoder_layer``.

### Transformer

```python
Transformer(d_model: 'int' = 512, nhead: 'int' = 8, num_encoder_layers: 'int' = 6, num_decoder_layers: 'int' = 6, dim_feedforward: 'int' = 2048, dropout: 'float' = 0.1,...)
```

Transformer encoder-decoder completo (Vaswani et al., 2017), como ``nn.Transformer``.

### PositionalEncoding

```python
PositionalEncoding(d_model: 'int', max_len: 'int' = 5000, dropout: 'float' = 0.0, batch_first: 'bool' = False, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Codificação posicional senoidal (fixa, buffer ``pe``) somada à entrada.

### RotaryEmbedding

```python
RotaryEmbedding(dim: 'int', base: 'float' = 10000.0) -> 'None'
```

Embedding posicional rotativo para cabeças de dimensão ``dim`` (par).

### SwiGLU

```python
SwiGLU(d_model: 'int', hidden: 'Optional[int]' = None, bias: 'bool' = False, multiple_of: 'int' = 8, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

FFN com porta SiLU: ``W₂(SiLU(W₁x) ⊙ W₃x)``.

### GroupedQueryAttention

```python
GroupedQueryAttention(d_model: 'int', n_heads: 'int', n_kv_heads: 'Optional[int]' = None, rope: 'bool' = True, rope_base: 'float' = 10000.0, bias: 'bool' = False, dropout: 'float...)
```

Atenção causal com ``n_kv_heads`` grupos de K/V, RoPE opcional e KV-cache.

### KVCache

```python
KVCache() -> 'None'
```

Chaves e valores já calculados de uma camada de atenção (geração incremental).

### LoRALinear

```python
LoRALinear(base: 'Linear', r: 'int' = 8, alpha: 'float' = 16.0, dropout: 'float' = 0.0, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Envolve uma ``Linear`` congelada com um adaptador de posto ``r``.

### GCNConv

```python
GCNConv(in_features: 'int', out_features: 'int', bias: 'bool' = True, add_self_loops: 'bool' = True, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Convolução de grafo com normalização simétrica e laços próprios.

### SAGEConv

```python
SAGEConv(in_features: 'int', out_features: 'int', aggr: 'str' = 'mean', normalize: 'bool' = False, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

GraphSAGE: ``W_self·xᵢ + W_vizinhos·agg_{j→i}(xⱼ)``, ``aggr`` em mean/sum/max.

### GATConv

```python
GATConv(in_features: 'int', out_features: 'int', heads: 'int' = 1, concat: 'bool' = True, negative_slope: 'float' = 0.2, dropout: 'float' = 0.0, add_self_loops: 'bo...)
```

Atenção em grafos com ``heads`` cabeças.

### GINConv

```python
GINConv(mlp: 'Module', eps: 'float' = 0.0, train_eps: 'bool' = False) -> 'None'
```

Graph Isomorphism Network: ``mlp((1 + ε)·xᵢ + Σ_{j→i} xⱼ)``.

### ReLU

```python
ReLU() -> 'None'
```

``max(x, 0)``.

### ReLU6

```python
ReLU6() -> 'None'
```

``min(max(x, 0), 6)``.

### LeakyReLU

```python
LeakyReLU(negative_slope: 'float' = 0.01) -> 'None'
```

``x`` se positivo, senão ``negative_slope · x``.

### PReLU

```python
PReLU(num_parameters: 'int' = 1, init: 'float' = 0.25) -> 'None'
```

LeakyReLU com inclinação **aprendida**: uma para todos ou uma por canal.

### ELU

```python
ELU(alpha: 'float' = 1.0) -> 'None'
```

``x`` se positivo, senão ``alpha · (exp(x) − 1)``.

### SELU

```python
SELU() -> 'None'
```

ELU escalada auto-normalizante (Klambauer et al., 2017).

### GELU

```python
GELU(approximate: 'str' = 'none') -> 'None'
```

Gaussian Error Linear Unit: ``x · Φ(x)`` (``approximate='tanh'`` usa a aproximação).

### SiLU

```python
SiLU() -> 'None'
```

SiLU/Swish: ``x · sigmoid(x)``.

### Mish

```python
Mish() -> 'None'
```

Mish: ``x · tanh(softplus(x))``.

### Sigmoid

```python
Sigmoid() -> 'None'
```

Sigmoide logística.

### Hardsigmoid

```python
Hardsigmoid() -> 'None'
```

Aproximação linear por partes da sigmoide: ``clip(x/6 + 1/2, 0, 1)``.

### Hardswish

```python
Hardswish() -> 'None'
```

``x · hardsigmoid(x)`` (MobileNetV3).

### Hardtanh

```python
Hardtanh(min_val: 'float' = -1.0, max_val: 'float' = 1.0) -> 'None'
```

``clip(x, min_val, max_val)``.

### Tanh

```python
Tanh() -> 'None'
```

Tangente hiperbólica.

### Softsign

```python
Softsign() -> 'None'
```

``x / (1 + |x|)``.

### Softplus

```python
Softplus(beta: 'float' = 1.0) -> 'None'
```

``log(1 + exp(βx)) / β``, versão suave da ReLU.

### LogSigmoid

```python
LogSigmoid() -> 'None'
```

``log(sigmoid(x))`` estável.

### GLU

```python
GLU(axis: 'int' = -1) -> 'None'
```

Gated Linear Unit: divide ``axis`` ao meio e devolve ``a · sigmoid(b)``.

### Softmax

```python
Softmax(axis: 'int' = -1) -> 'None'
```

Softmax ao longo de ``axis``.

### LogSoftmax

```python
LogSoftmax(axis: 'int' = -1) -> 'None'
```

Log-softmax ao longo de ``axis``.

### MSELoss

```python
MSELoss(reduction: 'str' = 'mean') -> 'None'
```

Erro quadrático médio.

### L1Loss

```python
L1Loss(reduction: 'str' = 'mean') -> 'None'
```

Erro absoluto médio.

### SmoothL1Loss

```python
SmoothL1Loss(reduction: 'str' = 'mean', beta: 'float' = 1.0) -> 'None'
```

L1 suavizada perto de zero (quadrática abaixo de ``beta``).

### HuberLoss

```python
HuberLoss(reduction: 'str' = 'mean', delta: 'float' = 1.0) -> 'None'
```

Perda de Huber: quadrática até ``delta``, linear depois.

### GaussianNLLLoss

```python
GaussianNLLLoss(reduction: 'str' = 'mean', full: 'bool' = False, eps: 'float' = 1e-06) -> 'None'
```

NLL gaussiana com variância prevista pelo modelo.

### PoissonNLLLoss

```python
PoissonNLLLoss(reduction: 'str' = 'mean', log_input: 'bool' = True) -> 'None'
```

NLL de Poisson para contagens.

### CrossEntropyLoss

```python
CrossEntropyLoss(reduction: 'str' = 'mean', label_smoothing: 'float' = 0.0, weight: 'Optional[Any]' = None, ignore_index: 'int' = -100) -> 'None'
```

Entropia cruzada sobre logits, com ``label_smoothing``, pesos por classe e ``ignore_index``.

### NLLLoss

```python
NLLLoss(reduction: 'str' = 'mean') -> 'None'
```

Log-verossimilhança negativa sobre log-probabilidades.

### BCELoss

```python
BCELoss(reduction: 'str' = 'mean') -> 'None'
```

Entropia cruzada binária sobre probabilidades.

### BCEWithLogitsLoss

```python
BCEWithLogitsLoss(reduction: 'str' = 'mean', pos_weight: 'Optional[Any]' = None) -> 'None'
```

Entropia cruzada binária sobre logits (estável).

### FocalLoss

```python
FocalLoss(alpha: 'float' = 0.25, gamma: 'float' = 2.0, reduction: 'str' = 'mean') -> 'None'
```

Focal loss binária sobre logits (``sigmoid_focal_loss``).

### KLDivLoss

```python
KLDivLoss(reduction: 'str' = 'batchmean') -> 'None'
```

Divergência KL entre log-probabilidades previstas e o alvo.

### MarginRankingLoss

```python
MarginRankingLoss(margin: 'float' = 0.0, reduction: 'str' = 'mean') -> 'None'
```

Perda de ranking com margem entre dois escores.

### HingeEmbeddingLoss

```python
HingeEmbeddingLoss(margin: 'float' = 1.0, reduction: 'str' = 'mean') -> 'None'
```

Perda hinge para pares semelhantes (+1) e diferentes (−1).

### CosineEmbeddingLoss

```python
CosineEmbeddingLoss(margin: 'float' = 0.0, reduction: 'str' = 'mean') -> 'None'
```

Perda por similaridade de cosseno entre pares.

### TripletMarginLoss

```python
TripletMarginLoss(margin: 'float' = 1.0, p: 'float' = 2.0, eps: 'float' = 1e-06, reduction: 'str' = 'mean') -> 'None'
```

Perda de tripleto: âncora mais perto do positivo que do negativo.

### MultiMarginLoss

```python
MultiMarginLoss(p: 'int' = 1, margin: 'float' = 1.0, reduction: 'str' = 'mean') -> 'None'
```

Hinge multiclasse com margem.
