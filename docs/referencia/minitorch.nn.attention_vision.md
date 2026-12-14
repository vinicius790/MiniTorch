# `minitorch.nn.attention_vision` — SE, CBAM, ConvNeXt e FPN

Blocos modernos de visão 2D: SE, CBAM, ConvNeXt e Feature Pyramid Neck (FPN).

| Nome | Tipo | Descrição |
|---|---|---|
| [`SqueezeExcitation2d`](#squeezeexcitation2d) | classe | Bloco Squeeze-and-Excitation de atenção por canal para mapas NCHW. |
| [`ChannelAttention2d`](#channelattention2d) | classe | Atenção por canal do CBAM combinando pooling médio e máximo globais. |
| [`SpatialAttention2d`](#spatialattention2d) | classe | Atenção espacial do CBAM usando média e máximo ao longo dos canais. |
| [`CBAM2d`](#cbam2d) | classe | Convolutional Block Attention Module (atenção de canal seguida de atenção espacial). |
| [`ConvNeXtBlock`](#convnextblock) | classe | Bloco ConvNeXt: conv depthwise larga, LayerNorm NHWC, gargalo invertido GELU e LayerScale. |
| [`ConvNeXtTiny`](#convnexttiny) | classe | Classificador ConvNeXt configurável com extração de estágios multiescala. |
| [`FeaturePyramidNeck`](#featurepyramidneck) | classe | Pirâmide de características (FPN) fundindo mapas multiescala por caminho top-down. |

## Detalhes

### SqueezeExcitation2d

```python
SqueezeExcitation2d(channels: int, reduction: int = 4, rng: Optional[np.random.Generator] = None)
```

Bloco Squeeze-and-Excitation de atenção por canal para mapas NCHW.

### ChannelAttention2d

```python
ChannelAttention2d(channels: int, reduction: int = 4, rng: Optional[np.random.Generator] = None)
```

Atenção por canal do CBAM combinando pooling médio e máximo globais.

### SpatialAttention2d

```python
SpatialAttention2d(kernel_size: int = 7, rng: Optional[np.random.Generator] = None)
```

Atenção espacial do CBAM usando média e máximo ao longo dos canais.

### CBAM2d

```python
CBAM2d(channels: int, reduction: int = 4, spatial_kernel: int = 7, rng: Optional[np.random.Generator] = None)
```

Convolutional Block Attention Module (atenção de canal seguida de atenção espacial).

### ConvNeXtBlock

```python
ConvNeXtBlock(dim: int, kernel_size: int = 7, expansion: int = 4, layer_scale_init: float = 1e-06, drop_path: float = 0.0, rng: Optional[np.random.Generator] = None)
```

Bloco ConvNeXt: conv depthwise larga, LayerNorm NHWC, gargalo invertido GELU e LayerScale.

### ConvNeXtTiny

```python
ConvNeXtTiny(in_channels: int = 1, num_classes: int = 10, dims: Sequence[int] = (16, 32, 64), depths: Sequence[int] = (1, 1, 1), patch_size: int = 2, kernel_size: int = ...)
```

Classificador ConvNeXt configurável com extração de estágios multiescala.

### FeaturePyramidNeck

```python
FeaturePyramidNeck(in_channels_list: Sequence[int], out_channels: int, rng: Optional[np.random.Generator] = None)
```

Pirâmide de características (FPN) fundindo mapas multiescala por caminho top-down.
