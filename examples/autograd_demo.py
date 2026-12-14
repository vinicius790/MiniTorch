#!/usr/bin/env python3
"""Demo da fita de autograd: f(x, w) = (x @ w).relu().sum().

Mostra o grafo construído durante o forward (via ``grad_fn`` / ``_ctx``), os
gradientes calculados pelo backward e a conferência com diferenças finitas.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minitorch.autograd import gradcheck  # noqa: E402
from minitorch.tensor import Tensor  # noqa: E402


def print_graph(t: Tensor, indent: int = 0) -> None:
    """Imprime a árvore de operações que produziu ``t`` (folhas = entradas)."""
    pad = "  " * indent
    if t.grad_fn is None:
        label = t._name or "folha"
        print(f"{pad}{label} shape={t.shape} requires_grad={t.requires_grad}")
        return
    print(f"{pad}{type(t.grad_fn).__name__} -> shape={t.shape}")
    for parent in t.grad_fn.parents:
        print_graph(parent, indent + 1)


def main() -> None:
    rng = np.random.default_rng(0)
    x = Tensor(rng.standard_normal((3, 4)), requires_grad=True, name="x")
    w = Tensor(rng.standard_normal((4, 2)), requires_grad=True, name="w")

    z = (x @ w).relu().sum()
    print("z =", z.item())
    print("\nGrafo (define-by-run):")
    print_graph(z)

    z.backward()
    # ASCII puro: "∂" quebra o print em consoles Windows cp1252
    print("\ndz/dx shape:", x.grad.shape)
    print("dz/dw shape:", w.grad.shape)
    print("dz/dx:\n", np.round(x.grad, 4))
    print("dz/dw:\n", np.round(w.grad, 4))

    ok = gradcheck(lambda a, b: (a @ b).relu().sum(), [x, w])
    print("\ngradcheck (analitico vs numerico):", ok)


if __name__ == "__main__":
    main()
