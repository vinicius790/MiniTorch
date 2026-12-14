"""Micro-benchmarks (CPU, dados aleatórios — sem download).

Mede o tempo médio de um passo de treino (forward + backward + Adam) para o MLP
e a CNN do ``train_mnist``, um GPT pequeno e um ``TransformerLM`` (RoPE, SwiGLU,
GQA), em float64 e float32.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List

import numpy as np

from minitorch import functional as F
from minitorch import models, optim
from minitorch.tensor import Tensor, get_default_dtype, set_default_dtype

__all__ = ["benchmark_step", "run"]


def benchmark_step(step: Callable[[], None], repeats: int) -> float:
    """Segundos por chamada de ``step`` (após uma chamada de aquecimento)."""
    step()
    t0 = time.perf_counter()
    for _ in range(repeats):
        step()
    return (time.perf_counter() - t0) / max(repeats, 1)


def _make_step(name: str, batch: int) -> Callable[[], None]:
    from minitorch.train_mnist import CNN, MLP

    rng = np.random.default_rng(0)
    if name == "lm":
        lm = models.TransformerLM(64, d_model=64, n_heads=4, n_kv_heads=2, n_layers=2, rng=rng)
        tokens = rng.integers(0, 64, size=(batch // 4, 33))
        lm_opt = optim.Adam(lm.parameters(), lr=1e-3)

        def lm_step() -> None:
            lm_opt.zero_grad()
            lm.loss(tokens[:, :-1], tokens[:, 1:]).backward()
            lm_opt.step()

        return lm_step
    if name == "gpt":
        model = models.GPT(64, 32, d_model=64, n_heads=4, n_layers=2, rng=rng)
        idx = rng.integers(0, 64, size=(batch // 4, 33))
        opt = optim.Adam(model.parameters(), lr=1e-3)

        def gpt_step() -> None:
            opt.zero_grad()
            model.loss(idx[:, :-1], idx[:, 1:]).backward()
            opt.step()

        return gpt_step
    model = MLP(256, rng=rng) if name == "mlp" else CNN(64, rng=rng)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    x = Tensor(rng.random((batch, 784)))
    y = rng.integers(0, 10, size=batch)

    def step() -> None:
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()

    return step


def run(
    repeats: int = 10,
    batch: int = 128,
    names: tuple = ("mlp", "cnn", "gpt"),
    dtypes: tuple = ("float64", "float32"),
) -> List[Dict[str, object]]:
    """Mede cada combinação modelo × dtype; devolve linhas com ms/passo e amostras/s."""
    rows = []
    previous = get_default_dtype()
    try:
        for name in names:
            for dtype in dtypes:
                set_default_dtype(dtype)
                seconds = benchmark_step(_make_step(name, batch), repeats)
                rows.append(
                    {
                        "modelo": name,
                        "dtype": dtype,
                        "ms_por_passo": seconds * 1e3,
                        "amostras_por_s": batch / seconds,
                    }
                )
    finally:
        set_default_dtype(previous)
    return rows
