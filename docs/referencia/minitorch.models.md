# `minitorch.models` — Zoo de modelos

Zoo de modelos prontos: MLP configurável, LeNet-5, ResNet compacta, autoencoder, VAE e GPT (decoder-only) — todos montados só com as camadas do ``minitorch.nn``.

| Nome | Tipo | Descrição |
|---|---|---|
| [`MLP`](#mlp) | classe | Perceptron multicamadas: Linear → [BatchNorm] → ativação → [Dropout] → ... → Linear. |
| [`LeNet5`](#lenet5) | classe | LeNet-5 (LeCun et al., 1998) com ReLU e max-pool, para imagens 28x28. |
| [`BasicBlock`](#basicblock) | classe | Bloco residual (He et al., 2016): conv3-BN-ReLU-conv3-BN + atalho, depois ReLU. |
| [`ResNet`](#resnet) | classe | ResNet compacta: stem conv3 → estágios de BasicBlocks (stride 2 entre estágios) → average pooling global → Linear. |
| [`Autoencoder`](#autoencoder) | classe | Autoencoder MLP: comprime a entrada em ``latent`` dimensões e reconstrói em [0, 1]. |
| [`VAE`](#vae) | classe | Autoencoder variacional (Kingma & Welling, 2014) com o truque da reparametrização. |
| [`GPT`](#gpt) | classe | Modelo de linguagem decoder-only (Radford et al., 2018/2019) em miniatura. |
| [`LMBlock`](#lmblock) | classe | Bloco decoder "estilo LLaMA": pré-norm RMSNorm → GQA (RoPE) → RMSNorm → SwiGLU. |
| [`TransformerLM`](#transformerlm) | classe | Modelo de linguagem decoder-only com a receita dos LLMs atuais. |
| [`RealNVP`](#realnvp) | classe | Pilha de acoplamentos com máscaras alternadas sobre base N(0, I). |
| [`TimeMLP`](#timemlp) | classe | Rede de ruído ``ε_θ(x, t)``: MLP com SiLU sobre ``[x, embedding(t)]``. |
| [`UNet`](#unet) | classe | U-Net compacto para segmentação semântica em imagens NCHW. |
| [`VisionTransformer`](#visiontransformer) | classe | Vision Transformer para classificação de imagens pequenas/médias. |
| [`MobileNetV2`](#mobilenetv2) | classe | MobileNetV2 para classificação NCHW com blocos inverted-residual. |

## Detalhes

### MLP

```python
MLP(in_features: 'int', hidden_sizes: 'Sequence[int]', out_features: 'int', activation: 'str' = 'relu', dropout: 'float' = 0.0, batch_norm: 'bool' = False, rng:...)
```

Perceptron multicamadas: Linear → [BatchNorm] → ativação → [Dropout] → ... → Linear.

### LeNet5

```python
LeNet5(num_classes: 'int' = 10, in_channels: 'int' = 1, rng: 'Generator' = None) -> 'None'
```

LeNet-5 (LeCun et al., 1998) com ReLU e max-pool, para imagens 28x28.

### BasicBlock

```python
BasicBlock(in_channels: 'int', out_channels: 'int', stride: 'int' = 1, rng: 'Generator' = None) -> 'None'
```

Bloco residual (He et al., 2016): conv3-BN-ReLU-conv3-BN + atalho, depois ReLU.

### ResNet

```python
ResNet(blocks: 'Sequence[int]' = (2, 2), channels: 'Sequence[int]' = (16, 32), num_classes: 'int' = 10, in_channels: 'int' = 1, rng: 'Generator' = None) -> 'None'
```

ResNet compacta: stem conv3 → estágios de BasicBlocks (stride 2 entre estágios) → average pooling global → Linear.

### Autoencoder

```python
Autoencoder(in_features: 'int', hidden: 'int', latent: 'int', rng: 'Generator' = None) -> 'None'
```

Autoencoder MLP: comprime a entrada em ``latent`` dimensões e reconstrói em [0, 1].

### VAE

```python
VAE(in_features: 'int', hidden: 'int', latent: 'int', rng: 'Generator' = None) -> 'None'
```

Autoencoder variacional (Kingma & Welling, 2014) com o truque da reparametrização.

### GPT

```python
GPT(vocab_size: 'int', block_size: 'int', d_model: 'int' = 64, n_heads: 'int' = 4, n_layers: 'int' = 2, dim_feedforward: 'Optional[int]' = None, dropout: 'float...)
```

Modelo de linguagem decoder-only (Radford et al., 2018/2019) em miniatura.

### LMBlock

```python
LMBlock(d_model: 'int', n_heads: 'int', n_kv_heads: 'Optional[int]' = None, hidden: 'Optional[int]' = None, dropout: 'float' = 0.0, norm_eps: 'float' = 1e-06, rope_...)
```

Bloco decoder "estilo LLaMA": pré-norm RMSNorm → GQA (RoPE) → RMSNorm → SwiGLU.

### TransformerLM

```python
TransformerLM(vocab_size: 'int', d_model: 'int' = 64, n_heads: 'int' = 4, n_layers: 'int' = 2, n_kv_heads: 'Optional[int]' = None, hidden: 'Optional[int]' = None, max_seq...)
```

Modelo de linguagem decoder-only com a receita dos LLMs atuais.

### RealNVP

```python
RealNVP(dim: 'int', n_layers: 'int' = 6, hidden: 'int' = 64, mlp_layers: 'int' = 2, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Pilha de acoplamentos com máscaras alternadas sobre base N(0, I).

### TimeMLP

```python
TimeMLP(dim: 'int', hidden: 'int' = 128, time_dim: 'int' = 32, n_layers: 'int' = 3, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Rede de ruído ``ε_θ(x, t)``: MLP com SiLU sobre ``[x, embedding(t)]``.

### UNet

```python
UNet(in_channels: 'int' = 1, num_classes: 'int' = 1, base_channels: 'int' = 32, depth: 'int' = 3, rng: 'Generator' = None) -> 'None'
```

U-Net compacto para segmentação semântica em imagens NCHW.

### VisionTransformer

```python
VisionTransformer(image_size: 'Union[int, Tuple[int, int]]' = 32, patch_size: 'Union[int, Tuple[int, int]]' = 4, in_channels: 'int' = 3, num_classes: 'int' = 10, embed_dim: '...)
```

Vision Transformer para classificação de imagens pequenas/médias.

### MobileNetV2

```python
MobileNetV2(num_classes: 'int' = 1000, in_channels: 'int' = 3, width_mult: 'float' = 0.5, dropout: 'float' = 0.2, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

MobileNetV2 para classificação NCHW com blocos inverted-residual.
