# Guia 6 — Autograd avançado

Ferramentas para depurar, medir e economizar memória no autograd.

## 1. Profiler: onde o tempo vai

`profiler.profile` instrumenta, só dentro do bloco `with`, cada `Function`
(forward e backward). O **tempo próprio** desconta operações chamadas por dentro.

```python
import numpy as np
import minitorch as mt
from minitorch import nn, profiler

rede = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 10))
x = mt.Tensor(np.random.default_rng(0).normal(size=(128, 32)))

with profiler.profile(record_shapes=True) as prof:
    with profiler.record_function("passo de treino"):
        mt.F.cross_entropy(rede(x), np.arange(128) % 10).backward()

print(prof.table(sort_by="total", row_limit=4))
mais_cara = prof.key_averages()[0]
print(mais_cara.name, mais_cara.forward_calls, "chamadas")
prof.export_chrome_trace("trace.json")  # abra em chrome://tracing ou ui.perfetto.dev
```

## 2. Checkpoint de gradiente: menos memória, mesmos gradientes

Um trecho com `checkpoint` não guarda ativações intermediárias: no backward ele
é **recalculado**. O estado aleatório é restaurado, então Dropout gera a mesma
máscara e os gradientes são idênticos.

```python
from minitorch.utils.checkpoint import checkpoint, checkpoint_sequential


def bloco():
    return nn.Sequential(
        nn.Linear(32, 32, rng=np.random.default_rng(1)), nn.Tanh(), nn.Dropout(0.2)
    )


a, b = bloco(), bloco()
mt.manual_seed(0)
(a(x) ** 2).mean().backward()
mt.manual_seed(0)
(checkpoint(b, x) ** 2).mean().backward()
print("mesmos gradientes:", np.allclose(a[0].weight.grad, b[0].weight.grad))

profunda = nn.Sequential(*[nn.Linear(32, 32) for _ in range(9)])
saida = checkpoint_sequential(profunda, segments=3, x=x)  # ~√L segmentos
saida.sum().backward()
```

Para uma **função** (não `Module`) que usa pesos, passe-os em `params=[...]`,
senão eles não recebem gradiente.

## 3. Detecção de anomalias

`detect_anomaly()` guarda a pilha de chamadas de cada operação e, se um gradiente
virar NaN/Inf, diz **qual** operação falhou e **onde** ela foi criada:

```python
from minitorch.autograd import detect_anomaly

t = mt.Tensor(np.array([0.0, 4.0]), requires_grad=True)
try:
    with detect_anomaly():
        t.sqrt().sum().backward()  # d√x/dx = ∞ em 0
except RuntimeError as erro:
    print(str(erro).splitlines()[0])
```

`detect_anomaly(check_forward=True)` também verifica as saídas do forward. Tem
custo (captura de pilha por operação): use só para depurar.

## 4. Produto Hessiana-vetor

`hvp(f, x, v)` calcula `H(x)·v` com dois backward, sem montar a Hessiana (que
custaria `2n` backward). Base de métodos de segunda ordem e de análise de curvatura:

```python
from minitorch.autograd import hessian, hvp

f = lambda t: (t**4).sum() + (t[0] * t[1])
p = np.array([1.0, 2.0])
v = np.array([1.0, 0.0])
print(hvp(f, p, v), "≈", hessian(f, p) @ v)
```
