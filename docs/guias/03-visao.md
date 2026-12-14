# Guia 3 — Visão computacional

Convoluções, pooling, normalização e uma ResNet — tudo sobre NumPy.

## 1. Convolução = im2col + um matmul

Para uma entrada `(N, C, H, W)` e filtros `(C_out, C, kH, kW)`, o `im2col`
copia cada janela da imagem para uma linha de uma matriz `(N·H'·W', C·kH·kW)`.
A convolução vira **um único** produto matricial com os filtros achatados
`(C·kH·kW, C_out)`; o backward usa o adjunto (`col2im`), que soma as janelas de
volta na imagem.

```python
import numpy as np
import minitorch as mt
from minitorch import functional as F
from minitorch import nn

x = mt.Tensor(np.random.default_rng(0).standard_normal((2, 3, 9, 9)), requires_grad=True)
w = mt.Tensor(np.random.default_rng(1).standard_normal((8, 3, 3, 3)))
print(F.conv2d(x, w).shape)  # (2, 8, 7, 7)
print(F.conv2d(x, w, stride=2, padding=1).shape)  # (2, 8, 5, 5)
print(F.conv2d(x, w, padding="same", dilation=2).shape)  # campo receptivo 5x5, mesmo tamanho
print(F.conv2d(x, mt.Tensor(np.ones((3, 1, 3, 3))), groups=3).shape)  # depthwise
```

Tamanho da saída: `⌊(H + 2p - d·(k-1) - 1) / s⌋ + 1`. Convolução 1D (`conv1d`)
é a 2D com altura 1.

## 2. Convolução transposta (aumentar resolução)

A convolução transposta é o **adjunto** da convolução: `⟨conv(x), y⟩ =
⟨x, convᵀ(y)⟩` (a suíte de testes confere essa identidade). A saída tem
`(H-1)·s - 2p + k + output_padding`:

```python
up = nn.ConvTranspose2d(8, 4, kernel_size=4, stride=2, padding=1)
print(up(mt.Tensor(np.zeros((1, 8, 7, 7)))).shape)  # (1, 4, 14, 14): dobra H e W
```

## 3. Pooling, redimensionamento e normalização

```python
img = mt.Tensor(np.random.default_rng(2).random((1, 2, 8, 8)))
print(F.max_pool2d(img, 2).shape, F.avg_pool2d(img, (2, 4)).shape)
print(F.adaptive_avg_pool2d(img, 1).shape)  # pooling global
print(F.interpolate(img, scale_factor=2, mode="bilinear").shape)  # mesmos valores do PyTorch
print(nn.GroupNorm(2, 2)(img).shape, nn.BatchNorm2d(2)(img).shape)
```

- `BatchNorm2d`: estatísticas do lote em treino, médias móveis em `eval`;
- `GroupNorm`/`InstanceNorm2d`: por amostra (funcionam com lote 1);
- `PixelShuffle`: rearranja canais em resolução (*sub-pixel convolution*).

## 4. Uma ResNet e data augmentation

```python
from minitorch import data, metrics, models, optim
from minitorch import transforms as T
from minitorch.training import Trainer

X, y = mt.datasets.make_shapes(240, size=12, seed=0)  # quadrados, cruzes e anéis
aug = T.Compose([T.RandomCrop(12, padding=1), T.RandomHorizontalFlip()])
treino = data.TransformDataset(data.TensorDataset(X, y), transform=aug)
resnet = models.ResNet((1, 1), (8, 16), num_classes=3, rng=np.random.default_rng(0))
trainer = Trainer(
    resnet,
    optim.Adam(resnet.parameters(), lr=3e-3),
    nn.CrossEntropyLoss(),
    metrics={"acc": metrics.accuracy},
)
hist = trainer.fit(data.DataLoader(treino, 32, shuffle=True, seed=0), epochs=3)
print("acurácia de treino:", round(hist["acc"][-1], 3))
```

`models.ResNet` empilha `BasicBlock`s (conv3-BN-ReLU-conv3-BN + atalho, com
convolução 1x1 no atalho quando o shape muda) e termina com pooling global.
`models.LeNet5` é a clássica de LeCun (61.706 parâmetros).

## 5. MNIST e Fashion-MNIST de verdade

```bash
python -m minitorch train-mnist --model cnn --hidden 64 --epochs 3 --dtype float32
python -m minitorch train-mnist --dataset fashion --scheduler cosine
```

Os arquivos IDX são baixados uma vez (com verificação SHA-256) para
`~/.cache/minitorch/<dataset>`. Resultados medidos estão no [README](../../README.md).
