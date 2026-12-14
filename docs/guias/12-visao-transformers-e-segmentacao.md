# Guia 12 — Visão moderna: patches, Vision Transformer e U-Net

Este guia acrescenta duas famílias arquiteturais ao percurso de visão: classificação
por tokens de imagem e segmentação densa com conexões de salto. Tudo usa o motor
NumPy/autograd do MiniTorch; não há pesos pré-treinados embutidos.

## 1. De pixels a tokens: `PatchEmbedding`

`nn.PatchEmbedding` recebe imagens NCHW e aplica uma `Conv2d` cuja janela e stride
são iguais ao tamanho do patch. A saída tem forma `(N, número_de_patches, embed_dim)`.
A operação equivale a achatar cada patch e multiplicá-lo por uma matriz compartilhada,
mas evita materializar uma matriz `im2col` separada no Python.

```python
import numpy as np
import minitorch as mt
from minitorch import nn

images = mt.Tensor(np.random.default_rng(0).normal(size=(2, 3, 32, 32)))
patches = nn.PatchEmbedding(3, embed_dim=64, patch_size=8)(images)
assert patches.shape == (2, 16, 64)
```

A divisibilidade de altura e largura é intencional: o módulo não faz padding
silencioso, porque isso mudaria o número e a posição dos tokens.

## 2. Classificação com `models.VisionTransformer`

O modelo cria os tokens de patch, acrescenta um token `[CLS]`, adiciona embeddings
de posição aprendidos e aplica blocos `TransformerEncoderLayer` pré-normalizados.
A cabeça linear classifica o token `[CLS]`.

```python
model = mt.models.VisionTransformer(
    image_size=32, patch_size=4, in_channels=3, num_classes=10,
    embed_dim=64, depth=2, num_heads=4,
    rng=np.random.default_rng(1),
)
logits = model(images)
assert logits.shape == (2, 10)
```

O número de parâmetros cresce aproximadamente com `embed_dim² × depth`; para
experimentos didáticos, comece com imagens pequenas, `embed_dim` moderado e poucos
blocos. O modelo implementa a arquitetura, não inclui pré-treino nem promete
acurácia de benchmark sem um protocolo e dataset explícitos.

## 3. Segmentação com `models.UNet`

A U-Net combina um caminho contrativo, que agrega contexto, com um expansivo, que
recupera resolução, e concatena mapas de características por conexões de salto.
A saída é um mapa de logits NCHW, apropriado para `BCEWithLogitsLoss` (uma classe)
ou `CrossEntropyLoss` (classes mutuamente exclusivas).

```python
segmenter = mt.models.UNet(
    in_channels=1, num_classes=2, base_channels=8, depth=2,
    rng=np.random.default_rng(2),
)
image_batch = mt.Tensor(np.random.default_rng(3).normal(size=(2, 1, 32, 32)))
mask_logits = segmenter(image_batch)
assert mask_logits.shape == (2, 2, 32, 32)
```

Altura e largura precisam ser divisíveis por `2 ** depth`; essa restrição mantém
as conexões de salto alinhadas e gera um erro explícito quando não é respeitada.

## 4. `StochasticDepth`

`nn.StochasticDepth(p)` descarta um caminho residual inteiro por amostra durante
`train()`, escalando caminhos mantidos por `1/(1-p)`. Em `eval()`, é identidade.
Use dentro de um bloco residual; não é um substituto de `Dropout` em qualquer
posição arbitrária da rede.

## 5. CNN eficiente: `MobileNetV2`

`models.MobileNetV2` acrescenta blocos inverted-residual com convoluções depthwise
e pointwise. `nn.DepthwiseSeparableConv2d` e `nn.InvertedResidual` também podem ser
usados isoladamente em arquiteturas próprias.

```python
mobile = mt.models.MobileNetV2(
    in_channels=3, num_classes=10, width_mult=0.5, dropout=0.2,
    rng=np.random.default_rng(4),
)
logits = mobile(mt.Tensor(np.random.default_rng(5).normal(size=(2, 3, 64, 64))))
assert logits.shape == (2, 10)
```

`width_mult` controla o número de canais. Reduzir largura pode tornar o modelo
mais adequado a experimentos CPU, mas não equivale a uma implementação otimizada
para dispositivos móveis: o runtime ainda usa as operações NumPy/im2col do MiniTorch.

## 6. Treino e cautelas

- Normalize os dados com estatísticas calculadas **somente no conjunto de treino**.
- Separe validação antes de ajustar hiperparâmetros; preserve um conjunto de teste
  final que não participe da seleção.
- Não compare ViT e CNN com budgets diferentes sem explicitar épocas, parâmetros,
  resolução, seed e protocolo de avaliação.
- Em segmentação, confira o alinhamento espacial e a codificação das máscaras.
- Um forward/backward bem-sucedido prova a compatibilidade com autograd, não a
  qualidade estatística de um modelo em dados reais.

Veja `examples/vision_architectures.py` para exemplos executáveis offline de ViT, U-Net e MobileNetV2.

## Referências

- Dosovitskiy et al., *An Image is Worth 16x16 Words* (ViT):
  https://arxiv.org/abs/2010.11929
- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*:
  https://arxiv.org/abs/1505.04597
