# `minitorch.functional` — Operações funcionais (F)

Operações funcionais de alto nível (estilo ``torch.nn.functional``).

| Nome | Tipo | Descrição |
|---|---|---|
| [`relu`](#relu) | função | ReLU: ``max(x, 0)``. |
| [`relu6`](#relu6) | função | min(max(x, 0), 6). |
| [`leaky_relu`](#leaky_relu) | função | Leaky ReLU: ``x`` se ``x > 0``, senão ``negative_slope · x``. |
| [`prelu`](#prelu) | função | LeakyReLU com inclinação **aprendível** ``weight`` (escalar ou um por canal, eixo 1). |
| [`elu`](#elu) | função | ELU: ``x`` se ``x > 0``, senão ``alpha · (exp(x) − 1)``. |
| [`selu`](#selu) | função | SELU (Klambauer et al., 2017): scale · ELU(x, α), autonormalizante. |
| [`gelu`](#gelu) | função | GELU exata (x·Φ(x), erf aproximada com erro < 1.5e-7) ou ``approximate='tanh'``. |
| [`silu`](#silu) | função | SiLU / Swish: x · sigmoid(x). |
| [`mish`](#mish) | função | x · tanh(softplus(x)) (Misra, 2019). |
| [`sigmoid`](#sigmoid) | função | Sigmoide logística ``1 / (1 + exp(−x))`` (estável numericamente). |
| [`hardsigmoid`](#hardsigmoid) | função | Aproximação linear por partes da sigmoide: relu6(x + 3) / 6. |
| [`hardswish`](#hardswish) | função | x · relu6(x + 3) / 6 (MobileNetV3). |
| [`hardtanh`](#hardtanh) | função | Satura em [min_val, max_val]. |
| [`tanh`](#tanh) | função | Tangente hiperbólica. |
| [`softsign`](#softsign) | função | x / (1 + \|x\|). |
| [`softplus`](#softplus) | função | log(1 + exp(βx)) / β, estável para \|x\| grande. |
| [`logsigmoid`](#logsigmoid) | função | log(sigmoid(x)) = -softplus(-x), estável. |
| [`glu`](#glu) | função | Gated Linear Unit: divide ``x`` ao meio em (a, b) e devolve a · sigmoid(b). |
| [`gumbel_softmax`](#gumbel_softmax) | função | Amostra relaxada de uma categórica (Jang et al., 2017; Maddison et al., 2017). |
| [`softmax`](#softmax) | função | Softmax ao longo de ``axis`` (com subtração do máximo, estável). |
| [`log_softmax`](#log_softmax) | função | Log-softmax ao longo de ``axis`` (mais estável que ``log(softmax)``). |
| [`matmul`](#matmul) | função | Produto matricial com broadcasting (``a @ b``). |
| [`linear`](#linear) | função | y = x @ Wᵀ + b, com W de shape (saída, entrada). |
| [`bilinear`](#bilinear) | função | y_k = x1ᵀ · W_k · x2 + b_k, com W de shape (saída, in1, in2). |
| [`cosine_similarity`](#cosine_similarity) | função | cos(a, b) = a·b / max(‖a‖·‖b‖, eps) ao longo de ``axis``. |
| [`pairwise_distance`](#pairwise_distance) | função | ‖a - b + eps‖_p ao longo do último eixo (como ``torch.pairwise_distance``). |
| [`normalize`](#normalize) | função | x / max(‖x‖_p, eps) ao longo de ``axis``. |
| [`one_hot`](#one_hot) | função | Codificação one-hot (tensor float, sem gradiente) com shape (..., C). |
| [`dropout`](#dropout) | função | Zera elementos com probabilidade ``p`` e escala o resto por 1/(1-p) (inverted dropout). |
| [`pad`](#pad) | função | Preenchimento constante no estilo ``np.pad`` (int, (antes, depois) ou um par por eixo). |
| [`embedding`](#embedding) | função | Busca linhas de ``weight`` (V, D) por índices inteiros de qualquer shape. |
| [`cross_entropy`](#cross_entropy) | função | Cross-entropy entre ``logits`` (N, C) e o alvo, que pode ser: |
| [`nll_loss`](#nll_loss) | função | Negative log-likelihood sobre log-probabilidades (N, C) (ex.: saída de log_softmax). |
| [`binary_cross_entropy`](#binary_cross_entropy) | função | BCE sobre probabilidades em [0, 1] (prefira ``binary_cross_entropy_with_logits``). |
| [`binary_cross_entropy_with_logits`](#binary_cross_entropy_with_logits) | função | BCE sobre logits (sigmoide embutida, estável). ``pos_weight`` pesa os positivos. |
| [`sigmoid_focal_loss`](#sigmoid_focal_loss) | função | Focal loss (Lin et al., 2017): BCE · (1 - p_t)^γ, com peso α para positivos (``alpha < 0`` desliga). Foca o treino nos exemplos difíceis. |
| [`mse_loss`](#mse_loss) | função | Erro quadrático médio: mean((pred - target)²). |
| [`l1_loss`](#l1_loss) | função | Erro absoluto médio: mean(\|pred - target\|). |
| [`smooth_l1_loss`](#smooth_l1_loss) | função | 0.5·d²/β se \|d\| < β, senão \|d\| - 0.5·β (β = 0 vira L1). |
| [`huber_loss`](#huber_loss) | função | 0.5·d² se \|d\| < δ, senão δ·(\|d\| - 0.5·δ). |
| [`kl_div`](#kl_div) | função | KL(target ‖ input) com ``log_input`` em log-probabilidades e ``target`` em probabilidades (como ``torch.nn.functional.kl_div``). ``batchmean`` divide por N. |
| [`gaussian_nll_loss`](#gaussian_nll_loss) | função | NLL gaussiana: 0.5·(log σ² + (pred - y)²/σ²) [+ 0.5·log 2π], com σ² >= eps. Útil para redes que preveem a própria incerteza (``var`` pode ter gradiente). |
| [`poisson_nll_loss`](#poisson_nll_loss) | função | NLL de Poisson: exp(pred) - y·pred (``log_input=True``) ou pred - y·log(pred + eps). |
| [`margin_ranking_loss`](#margin_ranking_loss) | função | max(0, -y·(x1 - x2) + margin), com y ∈ {1, -1} indicando quem deve ser maior. |
| [`hinge_embedding_loss`](#hinge_embedding_loss) | função | x se y = 1; max(0, margin - x) se y = -1 (x costuma ser uma distância). |
| [`cosine_embedding_loss`](#cosine_embedding_loss) | função | 1 - cos(x1, x2) se y = 1; max(0, cos(x1, x2) - margin) se y = -1. |
| [`triplet_margin_loss`](#triplet_margin_loss) | função | max(d(a, p) - d(a, n) + margin, 0): aproxima a âncora do positivo e afasta do negativo. |
| [`multi_margin_loss`](#multi_margin_loss) | função | Hinge multiclasse (SVM): Σ_{j≠y} max(0, margin - x_y + x_j)^p / C. |
| [`conv1d`](#conv1d) | função | Convolução 1D (N, C, L) com ``weight`` (C_out, C_in/groups, k): conv2d com altura 1. |
| [`conv2d`](#conv2d) | função | Convolução 2D NCHW. ``weight``: (C_out, C_in/groups, kH, kW). |
| [`conv_transpose2d`](#conv_transpose2d) | função | Convolução transposta 2D ("deconvolução"); ``weight``: (C_in, C_out, kH, kW). |
| [`max_pool1d`](#max_pool1d) | função | Max pooling 1D sobre (N, C, L). |
| [`avg_pool1d`](#avg_pool1d) | função | Average pooling 1D sobre (N, C, L). |
| [`max_pool2d`](#max_pool2d) | função | Max pooling 2D (NCHW). ``stride`` padrão = ``kernel_size``. |
| [`avg_pool2d`](#avg_pool2d) | função | Average pooling 2D (NCHW); o padding conta como zero na média. |
| [`adaptive_avg_pool2d`](#adaptive_avg_pool2d) | função | Average pooling com saída de tamanho fixo (``1`` = pooling global). |
| [`adaptive_max_pool2d`](#adaptive_max_pool2d) | função | Max pooling com saída de tamanho fixo. |
| [`interpolate`](#interpolate) | função | Redimensiona (N, C, H, W) por ``size`` ou ``scale_factor`` ('nearest' ou 'bilinear'). |
| [`pixel_shuffle`](#pixel_shuffle) | função | (N, C·r², H, W) → (N, C, H·r, W·r) (sub-pixel convolution, Shi et al., 2016). |
| [`pixel_unshuffle`](#pixel_unshuffle) | função | Inverso do ``pixel_shuffle``: (N, C, H·r, W·r) → (N, C·r², H, W). |
| [`batch_norm`](#batch_norm) | função | Batch normalization sobre o eixo de canais (eixo 1). |
| [`layer_norm`](#layer_norm) | função | Layer normalization sobre as últimas dimensões (``normalized_shape``). |
| [`rms_norm`](#rms_norm) | função | RMSNorm (Zhang & Sennrich, 2019): ``x / sqrt(mean(x²) + eps) · weight``. |
| [`group_norm`](#group_norm) | função | Group normalization (Wu & He, 2018): normaliza grupos de canais por amostra. |
| [`instance_norm`](#instance_norm) | função | Instance normalization (Ulyanov et al., 2016): cada canal de cada amostra. |
| [`scaled_dot_product_attention`](#scaled_dot_product_attention) | função | softmax(Q·Kᵀ/√d + máscara)·V, com shapes (..., L, d), (..., S, d), (..., S, dv). |
| [`scatter_add`](#scatter_add) | função | ``out[i] = Σ_{e: index[e] = i} src[e]`` ao longo do eixo 0. |
| [`scatter_mean`](#scatter_mean) | função | Média por grupo (grupos vazios dão 0). |
| [`scatter_max`](#scatter_max) | função | Máximo por grupo; o gradiente vai para o(s) elemento(s) máximo(s) (empates dividem). |
| [`segment_softmax`](#segment_softmax) | função | Softmax de ``scores`` (E, ...) **dentro de cada grupo** ``index`` (ex.: arestas que chegam ao mesmo nó, como na atenção do GAT). |

## Detalhes

### relu

```python
relu(x: 'Tensor') -> 'Tensor'
```

ReLU: ``max(x, 0)``.

### relu6

```python
relu6(x: 'Tensor') -> 'Tensor'
```

min(max(x, 0), 6).

### leaky_relu

```python
leaky_relu(x: 'Tensor', negative_slope: 'float' = 0.01) -> 'Tensor'
```

Leaky ReLU: ``x`` se ``x > 0``, senão ``negative_slope · x``.

### prelu

```python
prelu(x: 'Tensor', weight: 'Tensor') -> 'Tensor'
```

LeakyReLU com inclinação **aprendível** ``weight`` (escalar ou um por canal, eixo 1).

### elu

```python
elu(x: 'Tensor', alpha: 'float' = 1.0) -> 'Tensor'
```

ELU: ``x`` se ``x > 0``, senão ``alpha · (exp(x) − 1)``.

### selu

```python
selu(x: 'Tensor') -> 'Tensor'
```

SELU (Klambauer et al., 2017): scale · ELU(x, α), autonormalizante.

### gelu

```python
gelu(x: 'Tensor', approximate: 'str' = 'none') -> 'Tensor'
```

GELU exata (x·Φ(x), erf aproximada com erro < 1.5e-7) ou ``approximate='tanh'``.

### silu

```python
silu(x: 'Tensor') -> 'Tensor'
```

SiLU / Swish: x · sigmoid(x).

### mish

```python
mish(x: 'Tensor') -> 'Tensor'
```

x · tanh(softplus(x)) (Misra, 2019).

### sigmoid

```python
sigmoid(x: 'Tensor') -> 'Tensor'
```

Sigmoide logística ``1 / (1 + exp(−x))`` (estável numericamente).

### hardsigmoid

```python
hardsigmoid(x: 'Tensor') -> 'Tensor'
```

Aproximação linear por partes da sigmoide: relu6(x + 3) / 6.

### hardswish

```python
hardswish(x: 'Tensor') -> 'Tensor'
```

x · relu6(x + 3) / 6 (MobileNetV3).

### hardtanh

```python
hardtanh(x: 'Tensor', min_val: 'float' = -1.0, max_val: 'float' = 1.0) -> 'Tensor'
```

Satura em [min_val, max_val].

### tanh

```python
tanh(x: 'Tensor') -> 'Tensor'
```

Tangente hiperbólica.

### softsign

```python
softsign(x: 'Tensor') -> 'Tensor'
```

x / (1 + |x|).

### softplus

```python
softplus(x: 'Tensor', beta: 'float' = 1.0) -> 'Tensor'
```

log(1 + exp(βx)) / β, estável para |x| grande.

### logsigmoid

```python
logsigmoid(x: 'Tensor') -> 'Tensor'
```

log(sigmoid(x)) = -softplus(-x), estável.

### glu

```python
glu(x: 'Tensor', axis: 'int' = -1) -> 'Tensor'
```

Gated Linear Unit: divide ``x`` ao meio em (a, b) e devolve a · sigmoid(b).

### gumbel_softmax

```python
gumbel_softmax(logits: 'Tensor', tau: 'float' = 1.0, hard: 'bool' = False, axis: 'int' = -1, rng: 'Optional[np.random.Generator]' = None) -> 'Tensor'
```

Amostra relaxada de uma categórica (Jang et al., 2017; Maddison et al., 2017).

### softmax

```python
softmax(x: 'Tensor', axis: 'int' = -1) -> 'Tensor'
```

Softmax ao longo de ``axis`` (com subtração do máximo, estável).

### log_softmax

```python
log_softmax(x: 'Tensor', axis: 'int' = -1) -> 'Tensor'
```

Log-softmax ao longo de ``axis`` (mais estável que ``log(softmax)``).

### matmul

```python
matmul(a: 'Tensor', b: 'Tensor') -> 'Tensor'
```

Produto matricial com broadcasting (``a @ b``).

### linear

```python
linear(x: 'Tensor', weight: 'Tensor', bias: 'Optional[Tensor]' = None) -> 'Tensor'
```

y = x @ Wᵀ + b, com W de shape (saída, entrada).

### bilinear

```python
bilinear(x1: 'Tensor', x2: 'Tensor', weight: 'Tensor', bias: 'Optional[Tensor]' = None) -> 'Tensor'
```

y_k = x1ᵀ · W_k · x2 + b_k, com W de shape (saída, in1, in2).

### cosine_similarity

```python
cosine_similarity(a: 'Tensor', b: 'Tensor', axis: 'int' = 1, eps: 'float' = 1e-08) -> 'Tensor'
```

cos(a, b) = a·b / max(‖a‖·‖b‖, eps) ao longo de ``axis``.

### pairwise_distance

```python
pairwise_distance(a: 'Tensor', b: 'Tensor', p: 'float' = 2.0, eps: 'float' = 1e-06) -> 'Tensor'
```

‖a - b + eps‖_p ao longo do último eixo (como ``torch.pairwise_distance``).

### normalize

```python
normalize(x: 'Tensor', p: 'float' = 2.0, axis: 'int' = 1, eps: 'float' = 1e-12) -> 'Tensor'
```

x / max(‖x‖_p, eps) ao longo de ``axis``.

### one_hot

```python
one_hot(indices: 'Union[Tensor, np.ndarray, Sequence[int]]', num_classes: 'int' = -1) -> 'Tensor'
```

Codificação one-hot (tensor float, sem gradiente) com shape (..., C).

### dropout

```python
dropout(x: 'Tensor', p: 'float' = 0.5, training: 'bool' = True, rng: 'Optional[np.random.Generator]' = None) -> 'Tensor'
```

Zera elementos com probabilidade ``p`` e escala o resto por 1/(1-p) (inverted dropout).

### pad

```python
pad(x: 'Tensor', pad_width: 'Union[int, Sequence[int], Sequence[Sequence[int]]]', value: 'float' = 0.0) -> 'Tensor'
```

Preenchimento constante no estilo ``np.pad`` (int, (antes, depois) ou um par por eixo).

### embedding

```python
embedding(indices: 'Union[Tensor, np.ndarray, Sequence[int]]', weight: 'Tensor', padding_idx: 'Optional[int]' = None) -> 'Tensor'
```

Busca linhas de ``weight`` (V, D) por índices inteiros de qualquer shape.

### cross_entropy

```python
cross_entropy(logits: 'Tensor', targets: 'Union[Tensor, np.ndarray, Sequence[int]]', reduction: 'str' = 'mean', label_smoothing: 'float' = 0.0, weight: 'Optional[Union[Te...)
```

Cross-entropy entre ``logits`` (N, C) e o alvo, que pode ser:

### nll_loss

```python
nll_loss(log_probs: 'Tensor', targets: 'Union[Tensor, np.ndarray, Sequence[int]]', reduction: 'str' = 'mean') -> 'Tensor'
```

Negative log-likelihood sobre log-probabilidades (N, C) (ex.: saída de log_softmax).

### binary_cross_entropy

```python
binary_cross_entropy(probs: 'Tensor', targets: 'Target', reduction: 'str' = 'mean') -> 'Tensor'
```

BCE sobre probabilidades em [0, 1] (prefira ``binary_cross_entropy_with_logits``).

### binary_cross_entropy_with_logits

```python
binary_cross_entropy_with_logits(logits: 'Tensor', targets: 'Target', reduction: 'str' = 'mean', pos_weight: 'Optional[Union[float, np.ndarray, Tensor]]' = None) -> 'Tensor'
```

BCE sobre logits (sigmoide embutida, estável). ``pos_weight`` pesa os positivos.

### sigmoid_focal_loss

```python
sigmoid_focal_loss(logits: 'Tensor', targets: 'Target', alpha: 'float' = 0.25, gamma: 'float' = 2.0, reduction: 'str' = 'mean') -> 'Tensor'
```

Focal loss (Lin et al., 2017): BCE · (1 - p_t)^γ, com peso α para positivos (``alpha < 0`` desliga). Foca o treino nos exemplos difíceis.

### mse_loss

```python
mse_loss(pred: 'Tensor', target: 'Target', reduction: 'str' = 'mean') -> 'Tensor'
```

Erro quadrático médio: mean((pred - target)²).

### l1_loss

```python
l1_loss(pred: 'Tensor', target: 'Target', reduction: 'str' = 'mean') -> 'Tensor'
```

Erro absoluto médio: mean(|pred - target|).

### smooth_l1_loss

```python
smooth_l1_loss(pred: 'Tensor', target: 'Target', reduction: 'str' = 'mean', beta: 'float' = 1.0) -> 'Tensor'
```

0.5·d²/β se |d| < β, senão |d| - 0.5·β (β = 0 vira L1).

### huber_loss

```python
huber_loss(pred: 'Tensor', target: 'Target', reduction: 'str' = 'mean', delta: 'float' = 1.0) -> 'Tensor'
```

0.5·d² se |d| < δ, senão δ·(|d| - 0.5·δ).

### kl_div

```python
kl_div(log_input: 'Tensor', target: 'Target', reduction: 'str' = 'batchmean') -> 'Tensor'
```

KL(target ‖ input) com ``log_input`` em log-probabilidades e ``target`` em probabilidades (como ``torch.nn.functional.kl_div``). ``batchmean`` divide por N.

### gaussian_nll_loss

```python
gaussian_nll_loss(pred: 'Tensor', target: 'Target', var: 'Union[Tensor, float, np.ndarray]', full: 'bool' = False, eps: 'float' = 1e-06, reduction: 'str' = 'mean') -> 'Tensor'
```

NLL gaussiana: 0.5·(log σ² + (pred - y)²/σ²) [+ 0.5·log 2π], com σ² >= eps. Útil para redes que preveem a própria incerteza (``var`` pode ter gradiente).

### poisson_nll_loss

```python
poisson_nll_loss(pred: 'Tensor', target: 'Target', log_input: 'bool' = True, eps: 'float' = 1e-08, reduction: 'str' = 'mean') -> 'Tensor'
```

NLL de Poisson: exp(pred) - y·pred (``log_input=True``) ou pred - y·log(pred + eps).

### margin_ranking_loss

```python
margin_ranking_loss(x1: 'Tensor', x2: 'Tensor', target: 'Target', margin: 'float' = 0.0, reduction: 'str' = 'mean') -> 'Tensor'
```

max(0, -y·(x1 - x2) + margin), com y ∈ {1, -1} indicando quem deve ser maior.

### hinge_embedding_loss

```python
hinge_embedding_loss(x: 'Tensor', target: 'Target', margin: 'float' = 1.0, reduction: 'str' = 'mean') -> 'Tensor'
```

x se y = 1; max(0, margin - x) se y = -1 (x costuma ser uma distância).

### cosine_embedding_loss

```python
cosine_embedding_loss(x1: 'Tensor', x2: 'Tensor', target: 'Target', margin: 'float' = 0.0, reduction: 'str' = 'mean') -> 'Tensor'
```

1 - cos(x1, x2) se y = 1; max(0, cos(x1, x2) - margin) se y = -1.

### triplet_margin_loss

```python
triplet_margin_loss(anchor: 'Tensor', positive: 'Tensor', negative: 'Tensor', margin: 'float' = 1.0, p: 'float' = 2.0, eps: 'float' = 1e-06, reduction: 'str' = 'mean') -> 'Tensor'
```

max(d(a, p) - d(a, n) + margin, 0): aproxima a âncora do positivo e afasta do negativo.

### multi_margin_loss

```python
multi_margin_loss(logits: 'Tensor', targets: 'Union[Tensor, np.ndarray, Sequence[int]]', p: 'int' = 1, margin: 'float' = 1.0, reduction: 'str' = 'mean') -> 'Tensor'
```

Hinge multiclasse (SVM): Σ_{j≠y} max(0, margin - x_y + x_j)^p / C.

### conv1d

```python
conv1d(x: 'Tensor', weight: 'Tensor', bias: 'Optional[Tensor]' = None, stride: 'int' = 1, padding: 'Union[int, str]' = 0, dilation: 'int' = 1, groups: 'int' = 1) -...)
```

Convolução 1D (N, C, L) com ``weight`` (C_out, C_in/groups, k): conv2d com altura 1.

### conv2d

```python
conv2d(x: 'Tensor', weight: 'Tensor', bias: 'Optional[Tensor]' = None, stride: 'IntPair' = 1, padding: 'Padding' = 0, dilation: 'IntPair' = 1, groups: 'int' = 1) -...)
```

Convolução 2D NCHW. ``weight``: (C_out, C_in/groups, kH, kW).

### conv_transpose2d

```python
conv_transpose2d(x: 'Tensor', weight: 'Tensor', bias: 'Optional[Tensor]' = None, stride: 'IntPair' = 1, padding: 'IntPair' = 0, output_padding: 'IntPair' = 0) -> 'Tensor'
```

Convolução transposta 2D ("deconvolução"); ``weight``: (C_in, C_out, kH, kW).

### max_pool1d

```python
max_pool1d(x: 'Tensor', kernel_size: 'int', stride: 'Optional[int]' = None, padding: 'int' = 0) -> 'Tensor'
```

Max pooling 1D sobre (N, C, L).

### avg_pool1d

```python
avg_pool1d(x: 'Tensor', kernel_size: 'int', stride: 'Optional[int]' = None, padding: 'int' = 0) -> 'Tensor'
```

Average pooling 1D sobre (N, C, L).

### max_pool2d

```python
max_pool2d(x: 'Tensor', kernel_size: 'IntPair', stride: 'Optional[IntPair]' = None, padding: 'IntPair' = 0) -> 'Tensor'
```

Max pooling 2D (NCHW). ``stride`` padrão = ``kernel_size``.

### avg_pool2d

```python
avg_pool2d(x: 'Tensor', kernel_size: 'IntPair', stride: 'Optional[IntPair]' = None, padding: 'IntPair' = 0) -> 'Tensor'
```

Average pooling 2D (NCHW); o padding conta como zero na média.

### adaptive_avg_pool2d

```python
adaptive_avg_pool2d(x: 'Tensor', output_size: 'IntPair') -> 'Tensor'
```

Average pooling com saída de tamanho fixo (``1`` = pooling global).

### adaptive_max_pool2d

```python
adaptive_max_pool2d(x: 'Tensor', output_size: 'IntPair') -> 'Tensor'
```

Max pooling com saída de tamanho fixo.

### interpolate

```python
interpolate(x: 'Tensor', size: 'Optional[IntPair]' = None, scale_factor: 'Optional[Union[float, Sequence[float]]]' = None, mode: 'str' = 'nearest', align_corners: 'bool...)
```

Redimensiona (N, C, H, W) por ``size`` ou ``scale_factor`` ('nearest' ou 'bilinear').

### pixel_shuffle

```python
pixel_shuffle(x: 'Tensor', upscale_factor: 'int') -> 'Tensor'
```

(N, C·r², H, W) → (N, C, H·r, W·r) (sub-pixel convolution, Shi et al., 2016).

### pixel_unshuffle

```python
pixel_unshuffle(x: 'Tensor', downscale_factor: 'int') -> 'Tensor'
```

Inverso do ``pixel_shuffle``: (N, C, H·r, W·r) → (N, C·r², H, W).

### batch_norm

```python
batch_norm(x: 'Tensor', running_mean: 'Optional[np.ndarray]', running_var: 'Optional[np.ndarray]', weight: 'Optional[Tensor]' = None, bias: 'Optional[Tensor]' = None, ...)
```

Batch normalization sobre o eixo de canais (eixo 1).

### layer_norm

```python
layer_norm(x: 'Tensor', normalized_shape: 'Union[int, Sequence[int]]', weight: 'Optional[Tensor]' = None, bias: 'Optional[Tensor]' = None, eps: 'float' = 1e-05) -> 'Te...)
```

Layer normalization sobre as últimas dimensões (``normalized_shape``).

### rms_norm

```python
rms_norm(x: 'Tensor', normalized_shape: 'Union[int, Sequence[int]]', weight: 'Optional[Tensor]' = None, eps: 'float' = 1e-06) -> 'Tensor'
```

RMSNorm (Zhang & Sennrich, 2019): ``x / sqrt(mean(x²) + eps) · weight``.

### group_norm

```python
group_norm(x: 'Tensor', num_groups: 'int', weight: 'Optional[Tensor]' = None, bias: 'Optional[Tensor]' = None, eps: 'float' = 1e-05) -> 'Tensor'
```

Group normalization (Wu & He, 2018): normaliza grupos de canais por amostra.

### instance_norm

```python
instance_norm(x: 'Tensor', weight: 'Optional[Tensor]' = None, bias: 'Optional[Tensor]' = None, eps: 'float' = 1e-05) -> 'Tensor'
```

Instance normalization (Ulyanov et al., 2016): cada canal de cada amostra.

### scaled_dot_product_attention

```python
scaled_dot_product_attention(query: 'Tensor', key: 'Tensor', value: 'Tensor', attn_mask: 'Optional[Union[Tensor, np.ndarray]]' = None, dropout_p: 'float' = 0.0, is_causal: 'bool' = Fals...)
```

softmax(Q·Kᵀ/√d + máscara)·V, com shapes (..., L, d), (..., S, d), (..., S, dv).

### scatter_add

```python
scatter_add(src: 'Tensor', index: 'np.ndarray', dim_size: 'Optional[int]' = None) -> 'Tensor'
```

``out[i] = Σ_{e: index[e] = i} src[e]`` ao longo do eixo 0.

### scatter_mean

```python
scatter_mean(src: 'Tensor', index: 'np.ndarray', dim_size: 'Optional[int]' = None) -> 'Tensor'
```

Média por grupo (grupos vazios dão 0).

### scatter_max

```python
scatter_max(src: 'Tensor', index: 'np.ndarray', dim_size: 'Optional[int]' = None) -> 'Tensor'
```

Máximo por grupo; o gradiente vai para o(s) elemento(s) máximo(s) (empates dividem).

### segment_softmax

```python
segment_softmax(scores: 'Tensor', index: 'np.ndarray', num_segments: 'Optional[int]' = None) -> 'Tensor'
```

Softmax de ``scores`` (E, ...) **dentro de cada grupo** ``index`` (ex.: arestas que chegam ao mesmo nó, como na atenção do GAT).
