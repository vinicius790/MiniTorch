#!/usr/bin/env python3
"""Estendendo o autograd: uma operação nova (Swish com β treinável) em ~20 linhas.

1. Subclasse ``Function`` com ``apply`` (forward em NumPy) e ``backward``
   (regra da cadeia local, devolvendo um gradiente por entrada).
2. ``gradcheck`` confere o backward contra diferenças finitas.
3. A operação vira uma camada ``nn.Module`` com parâmetro aprendível.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import nn  # noqa: E402
from minitorch.autograd import Function, gradcheck  # noqa: E402
from minitorch.tensor import _wrap  # noqa: E402


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


class Swish(Function):
    """f(x, β) = x · σ(βx)."""

    @classmethod
    def apply(cls, x: mt.Tensor, beta: mt.Tensor) -> mt.Tensor:
        ctx = cls(x, beta)
        s = _sigmoid(beta.data * x.data)
        ctx.save_for_backward(x.data, beta.data, s)
        return _wrap(x.data * s, ctx, (x, beta))

    def backward(self, grad: np.ndarray):
        x, beta, s = self.saved
        ds = s * (1.0 - s)  # σ'(βx)
        gx = grad * (s + x * beta * ds)  # ∂f/∂x
        gbeta = grad * x * x * ds  # ∂f/∂β (o motor soma o broadcast de β)
        return gx, gbeta


class LearnableSwish(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.beta = nn.Parameter(np.array(1.0))

    def forward(self, x: mt.Tensor) -> mt.Tensor:
        return Swish.apply(x, self.beta)


def main() -> bool:
    x = mt.Tensor(np.random.default_rng(0).standard_normal((4, 3)), requires_grad=True)
    beta = mt.Tensor(np.array(1.7), requires_grad=True)
    ok = gradcheck(lambda a, b: Swish.apply(a, b), [x, beta])
    print(f"gradcheck(Swish): {ok}")

    # treina β para imitar um alvo gerado com β = 3
    target_layer = LearnableSwish()
    target_layer.beta.data[...] = 3.0
    layer = LearnableSwish()
    opt = mt.optim.Adam(layer.parameters(), lr=0.2)
    data = mt.Tensor(np.linspace(-3, 3, 50))
    with mt.no_grad():
        target = target_layer(data)
    for _ in range(300):
        opt.zero_grad()
        mt.F.mse_loss(layer(data), target).backward()
        opt.step()
    # só caracteres cp1252 nos prints: consoles Windows antigos quebram com "β"
    print(f"beta aprendido: {layer.beta.item():.3f} (alvo 3.0)")
    assert ok and abs(layer.beta.item() - 3.0) < 0.01
    return ok


if __name__ == "__main__":
    main()
