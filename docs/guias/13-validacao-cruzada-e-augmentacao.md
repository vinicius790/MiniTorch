# Guia 13 — Validação cruzada, MixUp e CutMix

O MiniTorch passa a oferecer divisores de avaliação leves e aumentos de lote para
classificação, sem exigir scikit-learn ou bibliotecas de visão no runtime básico.

## 1. Escolha o divisor de acordo com o problema

| Divisor | Quando usar | Regra crítica |
|---|---|---|
| `KFold` | Amostras independentes | Cada observação aparece uma vez na validação. |
| `StratifiedKFold` | Classificação desbalanceada | Preserva aproximadamente a proporção das classes. |
| `GroupKFold` | Pacientes, pessoas, dispositivos ou sessões | Um grupo nunca aparece em treino e validação do mesmo fold. |
| `TimeSeriesSplit` | Séries temporais | Treino sempre antecede o bloco de teste; `gap` evita vizinhança/leakage. |

```python
import numpy as np
from minitorch.model_selection import StratifiedKFold, TimeSeriesSplit

labels = np.array([0] * 40 + [1] * 20)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
for train_idx, valid_idx in cv.split(np.arange(len(labels)), labels):
    assert not np.intersect1d(train_idx, valid_idx).size
    print(np.bincount(labels[valid_idx], minlength=2))

for train_idx, valid_idx in TimeSeriesSplit(n_splits=4, test_size=10, gap=2).split(100):
    assert train_idx.max() < valid_idx.min() - 1
```

`GroupKFold` exige `groups=` e mantém cada grupo inteiro. `TimeSeriesSplit` não
embaralha a ordem. Não use K-Fold aleatório em séries temporais, nem divida por
linhas quando várias linhas pertencem à mesma pessoa/paciente/experimento.

## 2. MixUp

MixUp cria combinações convexas entre pares do lote:

`x' = λ x_i + (1−λ) x_j`

A função `mixed_loss` combina as perdas dos dois alvos usando o mesmo `λ`.

```python
import numpy as np
import minitorch as mt
from minitorch import nn
from minitorch.batch_augment import BatchMixup, mixed_loss

rng = np.random.default_rng(11)
x = rng.normal(size=(8, 3, 16, 16))
y = np.arange(8) % 4
mixed, y_a, y_b, lam = BatchMixup(alpha=0.2, rng=np.random.default_rng(12))(x, y)
logits = mt.Tensor(rng.normal(size=(8, 4)), requires_grad=True)
loss = mixed_loss(nn.CrossEntropyLoss(), logits, y_a, y_b, lam)
loss.backward()
```

## 3. CutMix

CutMix substitui uma região retangular de cada imagem pelo recorte de outra
amostra. `λ` é recalculado pela área efetivamente substituída depois de limitar
a caixa às bordas da imagem.

```python
from minitorch.batch_augment import BatchCutMix

cut, y_a, y_b, lam = BatchCutMix(alpha=1.0, rng=np.random.default_rng(13))(x, y)
```

## 4. Uso correto e limitações

- Aplique augmentations somente no conjunto de treino, nunca no teste final.
- O `λ` devolvido é escalar e compartilhado pelo lote; não misture esses alvos
  com uma perda que já espera um vetor de pesos por amostra.
- MixUp/CutMix de classificação não são automaticamente adequados para detecção,
  segmentação, áudio ou dados tabulares. Esses domínios exigem transformações e
  rótulos coerentes com a tarefa.
- O RNG é serializável via `state_dict()`/`load_state_dict()` para retomada
  reproduzível.
- As transformações atuam sobre arrays NumPy antes da criação do `Tensor` e não
  alteram o grafo/autograd do modelo.

## Referências

- Zhang et al., *mixup: Beyond Empirical Risk Minimization*:
  https://arxiv.org/abs/1710.09412
- Yun et al., *CutMix: Regularization Strategy to Train Strong Classifiers with
  Localizable Features*: https://arxiv.org/abs/1905.04899
- Scikit-learn, validação cruzada e riscos de leakage:
  https://scikit-learn.org/stable/modules/cross_validation.html
