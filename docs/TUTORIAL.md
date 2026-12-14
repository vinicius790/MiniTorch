# Tutorial: autograd e redes neurais do zero

Este roteiro percorre o MiniTorch de baixo para cima: do tensor que guarda a
própria história até um loop de treino completo. Cada trecho roda como está
(`pip install -e .` e um terminal Python).

## 1. Um tensor que lembra de onde veio

```python
import numpy as np
import minitorch as mt

x = mt.Tensor([2.0, 3.0], requires_grad=True, name="x")
y = x * x + 3 * x  # cada operação cria um nó na fita
print(y)  # Tensor([10., 18.], grad_fn=<Add>)
print(y.grad_fn.parents)  # os tensores que entraram na soma
```

`requires_grad=True` liga o rastreamento. Toda operação sobre um tensor
rastreado cria um objeto `Function` (aqui `Mul`, `Add`...) que guarda **as
entradas** e **o que precisa para derivar** (por exemplo, os operandos da
multiplicação). Isso é o *define-by-run*: o grafo é construído enquanto o
código Python executa — `if`, `for` e funções comuns simplesmente funcionam.

## 2. backward: a regra da cadeia de trás para frente

```python
y.sum().backward()
print(x.grad)  # d/dx (x² + 3x) = 2x + 3 → [7. 9.]
```

`backward()` faz três coisas:

1. **Ordena o grafo topologicamente** (DFS pós-ordem *iterativa* — sem limite
   de recursão, então redes recorrentes longas funcionam).
2. Percorre os nós **do fim para o começo**; cada `Function.backward(g)` recebe
   dL/dsaída e devolve dL/dentrada para cada entrada (a regra da cadeia *local*).
3. Soma as contribuições que chegam a um mesmo tensor (um tensor usado duas
   vezes recebe dois gradientes) e grava o total em `.grad` das **folhas**.

> Os gradientes **acumulam**: chame `x.zero_grad()` (ou `optimizer.zero_grad()`)
> antes de cada novo passo.

## 3. Como uma operação deriva

A multiplicação em versão simplificada. A versão real, em `src/minitorch/tensor.py`, tem anotações de tipo e
pula o cálculo do gradiente de uma entrada que não precisa dele (`self.needs_input_grad`).

```python
from minitorch.autograd import Function
from minitorch.tensor import _wrap


class Mul(Function):
    @classmethod
    def apply(cls, a, b):
        ctx = cls(a, b)  # nó da fita com as entradas
        ctx.save_for_backward(a.data, b.data)  # o que o backward vai precisar
        return _wrap(a.data * b.data, ctx, (a, b))

    def backward(self, grad):
        a, b = self.saved
        return grad * b, grad * a  # d(ab)/da = b, d(ab)/db = a
```

E o **broadcasting**? Se `a` tem shape `(3, 4)` e `b` tem `(4,)`, o gradiente de
`b` chega com shape `(3, 4)`; o motor o reduz somando os eixos expandidos
(`_unbroadcast`). Toda operação ganha suporte a broadcasting de graça.

## 4. Conferindo um gradiente: gradcheck

O jeito confiável de saber se um `backward` está certo é compará-lo com
diferenças finitas centrais, `(f(x+ε) − f(x−ε)) / 2ε`:

```python
from minitorch.autograd import gradcheck

w = mt.Tensor(np.random.randn(4, 3), requires_grad=True)
print(gradcheck(lambda w: (w.tanh() @ w.T).softmax(axis=1), [w]))  # True
```

Todas as operações do projeto passam por esse teste (`tests/test_gradcheck_ops.py`).

## 5. Criando a sua operação

```python
from minitorch.autograd import Function, gradcheck
from minitorch.tensor import _wrap


class Cube(Function):
    @classmethod
    def apply(cls, a):
        ctx = cls(a)
        ctx.save_for_backward(a.data)
        return _wrap(a.data**3, ctx, (a,))

    def backward(self, grad):
        (x,) = self.saved
        return (grad * 3 * x**2,)


x = mt.Tensor([1.0, -2.0], requires_grad=True)
assert gradcheck(Cube.apply, [x])
```

`examples/custom_function.py` vai além: uma Swish com β treinável usada como
camada de rede.

## 6. Módulos e parâmetros

```python
from minitorch import nn


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 16)  # Parameters registrados automaticamente
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc2(self.fc1(x).relu())


model = MLP()
print(model)
print([name for name, _ in model.named_parameters()])
# ['fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias']
```

Atribuir um `nn.Parameter` ou outro `nn.Module` a um atributo o registra
(`Module.__setattr__`). Por isso `parameters()`, `state_dict()`, `train()`,
`eval()` e `zero_grad()` alcançam a árvore inteira.

## 7. O loop de treino

```python
from minitorch import data, optim

X, y = mt.datasets.make_spirals(n_samples=600, n_classes=3, seed=0)
loader = data.DataLoader(data.TensorDataset(X, y), batch_size=64, shuffle=True, seed=0)
opt = optim.Adam(model.parameters(), lr=0.01)

for epoch in range(50):
    model.train()
    for xb, yb in loader:
        opt.zero_grad()  # 1. limpa gradientes antigos
        loss = mt.F.cross_entropy(model(xb), yb)  # 2. forward (constrói a fita)
        loss.backward()  # 3. backward (preenche .grad)
        opt.step()  # 4. atualiza os pesos (fora da fita)

model.eval()
with mt.no_grad():  # avaliação sem construir grafo
    print("acurácia:", mt.metrics.accuracy(model(mt.Tensor(X)), y))
```

## 8. Salvando e retomando

```python
mt.save(model.state_dict(), "modelo.npz")  # ZIP de arrays, sem pickle
model.load_state_dict(mt.load("modelo.npz"))
```

Para retomar o treino exatamente de onde parou, salve também
`opt.state_dict()` (veja `examples/save_load_checkpoint.py`).

## 9. Exercícios sugeridos

1. Implemente `Tensor.cumprod(axis)` como `Function` e valide com `gradcheck`
   (cuidado com zeros! compare com `Tensor.prod`, que já tem gradiente exato).
2. Adicione `padding_mode="reflect"` ao `Conv2d` (hoje o padding preenche com zeros;
   dica: espelhe as bordas antes do `_im2col`).
3. Escreva um `nn.MultiheadAttention` usando só `matmul`, `softmax` e reshapes.
4. Troque o `Adam` do `train_mnist.py` por `SGD(nesterov=True)` +
   `CosineAnnealingLR` e compare as curvas.
5. Meça com `tools/bench.py` o ganho de `--dtype float32`.
