# `minitorch.nn.vision` — Blocos de visão computacional

Blocos de visão computacional: patch embedding e stochastic depth.

| Nome | Tipo | Descrição |
|---|---|---|
| [`PatchEmbedding`](#patchembedding) | classe | Converte uma imagem NCHW em uma sequência de tokens de patches. |
| [`StochasticDepth`](#stochasticdepth) | classe | DropPath por amostra para regularizar caminhos residuais. |
| [`DepthwiseSeparableConv2d`](#depthwiseseparableconv2d) | classe | Convolução depthwise 2D espacial seguida de projeção pointwise 1×1. |
| [`InvertedResidual`](#invertedresidual) | classe | Bloco MobileNetV2: expansão, depthwise e projeção linear com atalho opcional. |

## Detalhes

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
