# Guia 1 — Autograd por dentro

Este guia aprofunda o [tutorial](../TUTORIAL.md): como o grafo é montado, como o
motor percorre esse grafo, e as ferramentas para inspecionar, estender e conferir
derivadas. Todos os trechos rodam como estão (a suíte de testes os executa).

## 1. O grafo é montado enquanto o código roda

```python
import numpy as np
import minitorch as mt

x = mt.Tensor([[1.0, -2.0]], requires_grad=True, name="x")
w = mt.nn.Parameter(np.array([[0.5], [0.25]]), name="w")
y = ((x @ w).tanh() * 3.0).sum()

print(y.grad_fn)  # <Sum>: o último nó
print(mt.viz.graph_stats(y))  # nós, arestas, folhas e operações
dot = mt.viz.to_dot(y)  # texto Graphviz: cole em um visualizador DOT
print(dot.splitlines()[0])
```

Cada operação sobre um tensor com `requires_grad=True` cria um objeto `Function`
(`MatMul`, `Tanh`, `Mul`, `Sum`...) que guarda **as entradas** (`parents`) e o
que precisa para derivar (`saved`). Tensores criados pelo usuário são **folhas**
(`is_leaf`); só elas guardam `.grad` depois do backward.

## 2. O motor: ordenação topológica + regra da cadeia

```python
y.backward()
print(x.grad, w.grad.ravel())
```

`backward()` (em `tensor.py`, função `_run_backward`):

1. ordena o grafo com uma **DFS pós-ordem iterativa** (pilha explícita: sem
   limite de recursão — grafos de milhares de nós, como RNNs longas, funcionam);
2. percorre os nós do fim para o começo chamando `ctx.backward(g)`, que devolve
   um gradiente por entrada;
3. desfaz o broadcasting (`_unbroadcast` soma os eixos expandidos), converte para
   o dtype da entrada e **soma** contribuições que chegam ao mesmo tensor.

## 3. Inspecionando gradientes intermediários

```python
a = mt.Tensor([1.0, 2.0], requires_grad=True)
h = (a * a).retain_grad()  # intermediários normalmente não guardam .grad
seen = []
handle = h.register_hook(lambda g: seen.append(g.copy()))  # observa (ou altera) o gradiente
(h * 3).sum().backward()
print(h.grad, a.grad, seen[0])
handle.remove()
```

Um *hook* pode devolver um array novo para **substituir** o gradiente (útil para
clipping por tensor ou para depurar).

## 4. Modos de gradiente

```python
with mt.no_grad():  # inferência: nada entra na fita
    z = a * 2
print(z.requires_grad, mt.is_grad_enabled())


@mt.no_grad()  # também funciona como decorator
def predict(t):
    return t * 2


with mt.no_grad():
    with mt.enable_grad():  # religa dentro de um bloco no_grad
        print((a * 2).requires_grad)
```

## 5. Uma operação nova em 15 linhas

```python
from minitorch.autograd import Function, gradcheck
from minitorch.tensor import _wrap


class Softsign(Function):
    """x / (1 + |x|), derivada 1 / (1 + |x|)²."""

    @classmethod
    def apply(cls, t):
        ctx = cls(t)
        ctx.save_for_backward(t.data)
        return _wrap(t.data / (1 + np.abs(t.data)), ctx, (t,))

    def backward(self, grad):
        (v,) = self.saved
        return (grad / (1 + np.abs(v)) ** 2,)


u = mt.Tensor(np.linspace(-3, 3, 7), requires_grad=True)
print(gradcheck(Softsign.apply, [u]))
```

`ctx.needs_input_grad[i]` diz se a i-ésima entrada precisa de gradiente — o
`MatMul`, por exemplo, pula a conta de dL/dx quando `x` é um dado de entrada.

## 6. Derivadas de funções inteiras

```python
from minitorch.autograd import grad, hessian, jacobian, vjp

f = lambda t: (t * t).sum() + t[0] * t[1]  # noqa: E731
p = mt.Tensor([1.0, 2.0], requires_grad=True)
(g,) = grad(f(p), [p])  # gradiente sem acumular em .grad
print(g, p.grad)
print(jacobian(lambda t: t.sin() * 2, np.array([0.0, 1.0])))  # exato, um backward por saída
print(hessian(f, np.array([1.0, 2.0])))  # [[2, 1], [1, 2]]
out, vj = vjp(lambda t: t**2, np.array([1.0, 3.0]), np.array([1.0, 1.0]))
print(out, vj)
```

O backward do MiniTorch é NumPy puro (fora da fita), então não há derivadas de
ordem superior automáticas: a `hessian` é **híbrida** — diferenças centrais do
gradiente analítico, simetrizada (precisão ~1e-8 em float64).

## 7. gradcheck: a rede de segurança

`gradcheck(fn, entradas)` reduz a saída a um escalar por uma projeção aleatória
fixa e compara o gradiente da fita com `(f(x+ε) - f(x-ε)) / 2ε`, elemento a
elemento. Todas as operações do projeto passam por ele em
`tests/test_gradcheck_ops.py` (e em vários outros arquivos de teste).

```python
assert gradcheck(
    lambda t: mt.einsum("ij,jk->ik", t, t.T).logsumexp(axis=1),
    [mt.Tensor(np.random.default_rng(0).standard_normal((3, 4)), requires_grad=True)],
)
```

## 8. Precisão e reprodutibilidade

```python
mt.set_default_dtype(np.float32)  # mais rápido nos modelos medidos por tools/bench.py; gradcheck pede float64
t32 = mt.Tensor([1.0, 2.0], requires_grad=True)
print((t32 * 2.0).dtype)  # escalares Python não promovem para float64
mt.set_default_dtype(np.float64)

mt.manual_seed(42)  # inicializações, randn e Dropout reprodutíveis
print(mt.randn(3))
```
