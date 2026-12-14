#!/usr/bin/env python3
"""Benchmarks reproduzíveis do MiniTorch baseados em pyperf.

Uso normal: ``python tools/bench_pyperf.py --rigorous``.
Smoke test sem dependências adicionais: ``python tools/bench_pyperf.py --smoke``.
Os resultados pyperf são comparáveis apenas quando Python, NumPy, BLAS, CPU,
SO, dtype, forma e parâmetros do runner também são considerados.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from minitorch import __version__, functional as F, models, optim  # noqa: E402
from minitorch.tensor import Tensor, get_default_dtype, set_default_dtype  # noqa: E402


def _cases() -> dict[str, Callable[[], None]]:
    rng = np.random.default_rng(20261124)

    a = Tensor(rng.standard_normal((128, 128)), requires_grad=True)
    b = Tensor(rng.standard_normal((128, 128)), requires_grad=True)

    def matmul_backward() -> None:
        a.zero_grad()
        b.zero_grad()
        (a @ b).mean().backward()

    conv_x = Tensor(rng.standard_normal((4, 8, 32, 32)), requires_grad=True)
    conv_w = Tensor(rng.standard_normal((16, 8, 3, 3)), requires_grad=True)

    def conv2d_backward() -> None:
        conv_x.zero_grad()
        conv_w.zero_grad()
        F.conv2d(conv_x, conv_w, padding=1).mean().backward()

    pool_x = Tensor(rng.standard_normal((8, 16, 32, 32)), requires_grad=True)

    def max_pool_backward() -> None:
        pool_x.zero_grad()
        F.max_pool2d(pool_x, kernel_size=2).mean().backward()

    q = Tensor(rng.standard_normal((4, 4, 64, 32)), requires_grad=True)
    k = Tensor(rng.standard_normal((4, 4, 64, 32)), requires_grad=True)
    v = Tensor(rng.standard_normal((4, 4, 64, 32)), requires_grad=True)

    def attention_backward() -> None:
        q.zero_grad()
        k.zero_grad()
        v.zero_grad()
        F.scaled_dot_product_attention(q, k, v, is_causal=True).mean().backward()

    logits = Tensor(rng.standard_normal((256, 100)), requires_grad=True)
    targets = rng.integers(0, 100, size=256)

    def cross_entropy_backward() -> None:
        logits.zero_grad()
        F.cross_entropy(logits, targets).backward()

    softmax_input = Tensor(rng.standard_normal((512, 512)))

    def softmax_forward() -> None:
        F.softmax(softmax_input, axis=-1)

    model = models.MLP(784, [128], 10, rng=rng)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    train_x = Tensor(rng.standard_normal((64, 784)))
    train_y = rng.integers(0, 10, size=64)

    def mlp_step() -> None:
        optimizer.zero_grad()
        F.cross_entropy(model(train_x), train_y).backward()
        optimizer.step()

    return {
        "matmul.forward_backward.128x128": matmul_backward,
        "conv2d.forward_backward.n4_c8_hw32_k3": conv2d_backward,
        "max_pool2d.forward_backward.n8_c16_hw32": max_pool_backward,
        "attention.forward_backward.b4_h4_s64_d32": attention_backward,
        "cross_entropy.forward_backward.b256_c100": cross_entropy_backward,
        "softmax.forward.512x512": softmax_forward,
        "training.mlp.forward_backward_adam.b64": mlp_step,
    }


def _metadata() -> dict[str, str]:
    return {
        "minitorch_version": __version__,
        "python": sys.version.replace("\n", " "),
        "python_implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": str(os.cpu_count() or "unknown"),
        "dtype_default_before_run": str(get_default_dtype()),
        "benchmark_dtype": "float32",
        "blas_info": json.dumps(
            getattr(np.__config__, "CONFIG", {}), default=str, sort_keys=True
        )[:4000],
    }


def _smoke(output: Path | None) -> int:
    results: list[dict[str, object]] = []
    previous = get_default_dtype()
    try:
        set_default_dtype(np.float32)
        for name, func in _cases().items():
            func()  # warm-up
            samples: list[float] = []
            for _ in range(3):
                start = time.perf_counter()
                func()
                samples.append(time.perf_counter() - start)
            tracemalloc.start()
            func()
            _, peak_python_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            results.append(
                {
                    "name": name,
                    "samples_seconds": samples,
                    "median_seconds": statistics.median(samples),
                    "min_seconds": min(samples),
                    "max_seconds": max(samples),
                    "python_tracemalloc_peak_bytes": peak_python_bytes,
                    "note": "tracemalloc não mede integralmente alocações nativas do NumPy/BLAS",
                }
            )
            print(f"{name}: median={statistics.median(samples) * 1e3:.3f} ms", flush=True)
    finally:
        set_default_dtype(previous)
    payload = {"metadata": _metadata(), "mode": "smoke-not-pyperf", "results": results}
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Baseline exploratório salvo em: {output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="roda medição rápida sem pyperf")
    parser.add_argument("--output", type=Path, help="JSON de saída para --smoke")
    parser.add_argument("--rigorous", action="store_true", help="usa o runner pyperf")
    args, pyperf_args = parser.parse_known_args()
    if args.smoke:
        return _smoke(args.output)
    if not args.rigorous:
        parser.error("escolha --smoke ou --rigorous")
    try:
        import pyperf
    except ImportError as exc:
        raise SystemExit("Instale o extra de desenvolvimento: pip install -e '.[dev]'") from exc

    # pyperf possui seu próprio parser (ex.: --output, --rigorous, -p).
    sys.argv = [sys.argv[0], "--rigorous", *pyperf_args]
    runner = pyperf.Runner()
    for key, value in _metadata().items():
        runner.metadata[key] = value
    previous = get_default_dtype()
    try:
        set_default_dtype(np.float32)
        for name, func in _cases().items():
            runner.bench_func(name, func)
    finally:
        set_default_dtype(previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
