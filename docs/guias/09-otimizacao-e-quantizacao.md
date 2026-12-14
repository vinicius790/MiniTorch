# Guia 9 — Otimização avançada e quantização

## 1. LBFGS

Quase-Newton com memória limitada. Reavalia a função várias vezes por passo,
então recebe uma `closure`; com `line_search_fn="armijo"` dispensa ajuste de lr:

```python
import numpy as np
import minitorch as mt
from minitorch import nn, optim

p = mt.Tensor(np.array([-1.2, 1.0]), requires_grad=True)
rosenbrock = lambda t: (1 - t[0]) ** 2 + 100 * (t[1] - t[0] ** 2) ** 2
opt = optim.LBFGS([p], line_search_fn="armijo", max_iter=50)


def closure():
    opt.zero_grad()
    perda = rosenbrock(p)
    perda.backward()
    return perda


for _ in range(20):
    opt.step(closure)
print(p.data.round(5), "em", opt.func_evals, "avaliações")
```

## 2. SAM, Lookahead e Rprop

```python
X, y = mt.datasets.make_moons(200, noise=0.2, seed=0)
modelo = mt.models.MLP(2, [32], 2, rng=np.random.default_rng(0))

sam = optim.SAM(modelo.parameters(), optim.SGD, rho=0.05, lr=0.1, momentum=0.9)


def closure():
    sam.zero_grad()
    perda = mt.F.cross_entropy(modelo(mt.Tensor(X)), y)
    perda.backward()
    return perda


for _ in range(30):
    perda = sam.step(closure)  # dois forward/backward por passo
print("SAM:", round(perda.item(), 3))

lookahead = optim.Lookahead(optim.Adam(modelo.parameters(), lr=0.01), k=5, alpha=0.5)
rprop = optim.Rprop(modelo.parameters(), lr=0.01)
```

Os wrappers compartilham `param_groups` com o otimizador interno: qualquer
`lr_scheduler` funciona sobre eles.

## 3. Médias de pesos: SWA e EMA

```python
from minitorch.optim.swa_utils import SWALR, AveragedModel, update_bn

base = optim.SGD(modelo.parameters(), lr=0.1)
swa = AveragedModel(modelo)  # média aritmética
ema = AveragedModel(modelo, decay=0.99)  # média móvel exponencial
agenda = SWALR(base, swa_lr=0.05, anneal_epochs=5)
for epoca in range(10):
    base.zero_grad()
    mt.F.cross_entropy(modelo(mt.Tensor(X)), y).backward()
    base.step()
    swa.update_parameters(modelo)
    ema.update_parameters(modelo)
    agenda.step()
print("médias:", int(swa.n_averaged), "| lr final:", round(base.lr, 3))
```

Com BatchNorm, chame `update_bn(loader, swa)` no fim para recalcular as
estatísticas com os pesos médios.

## 4. Quantização int8

Afim: `q = clip(round(x/s) + z)`, `x̂ = (q − z)·s`. Pesos usam a **simétrica por
canal** (z = 0), que permite acumular produtos em inteiros:

```python
from minitorch import quantization as Q

w = np.random.default_rng(0).normal(size=(4, 16))
qt = Q.quantize_tensor(w, symmetric=True, axis=0)
print(qt.int_repr.dtype, "| erro máx:", np.abs(qt.dequantize() - w).max() <= qt.scale.max() / 2)
```

Quantização dinâmica (sem calibração) e QAT:

```python
import copy

modelo.eval()
dinamico = Q.quantize_dynamic(copy.deepcopy(modelo))
print(Q.model_size_bytes(modelo), "->", Q.model_size_bytes(dinamico), "bytes")

qat = Q.prepare_qat(copy.deepcopy(modelo))  # fake-quant com STE no treino
opt = optim.Adam(qat.parameters(), lr=1e-3)
for _ in range(5):
    opt.zero_grad()
    mt.F.cross_entropy(qat(mt.Tensor(X)), y).backward()
    opt.step()
qat.eval()
inteiro = Q.convert(qat)  # QuantizedLinear: aritmética inteira
print(type(inteiro.net[0]).__name__)
```

Exemplos: `examples/optimizers_advanced.py`, `examples/quantization_demo.py`.
