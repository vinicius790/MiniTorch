#!/usr/bin/env python3
"""Profile .npy memory-mapped benchmark data through MiniTorch's DataLoader.

This measures the local input pipeline only; it does not claim model accuracy
or accelerator throughput.  Results are JSON and include environment metadata.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from minitorch import __version__  # noqa: E402
from minitorch.data import DataLoader, TensorDataset  # noqa: E402

DEFAULT_CORPUS = ROOT / "benchmark_data" / "generated"


def profile(
    corpus: Path,
    *,
    dataset: str = "tabular_regression",
    split: str = "train",
    batch_size: int = 256,
    prefetch: int = 0,
    limit_batches: int = 32,
    shuffle: bool = True,
    seed: int = 20261201,
) -> dict[str, object]:
    if dataset not in {"tabular_regression", "sequence_forecasting", "vision_classification"}:
        raise ValueError("dataset inválido")
    if split not in {"train", "validation", "test"}:
        raise ValueError("split inválido")
    if batch_size < 1 or prefetch < 0 or limit_batches < 1:
        raise ValueError("batch_size/limit_batches devem ser positivos e prefetch não negativo")

    corpus = corpus.resolve()
    manifest_path = corpus / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = corpus / dataset
    X = np.load(base / f"{split}_X.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(base / f"{split}_y.npy", mmap_mode="r", allow_pickle=False)
    if len(X) != len(y):
        raise ValueError("X e y têm tamanhos diferentes")

    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
        prefetch=prefetch,
    )
    start = time.perf_counter()
    samples = batches = bytes_seen = 0
    for xb, yb in loader:
        batches += 1
        samples += len(xb)
        bytes_seen += xb.data.nbytes + yb.data.nbytes
        if batches >= limit_batches:
            break
    elapsed = time.perf_counter() - start
    return {
        "benchmark": "minitorch-dataloader-corpus-profile",
        "minitorch_version": __version__,
        "python": sys.version.replace("\n", " "),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": __import__("os").cpu_count(),
        "corpus_profile": manifest.get("profile"),
        "corpus_seed": manifest.get("seed"),
        "dataset": dataset,
        "split": split,
        "batch_size": batch_size,
        "prefetch": prefetch,
        "shuffle": shuffle,
        "batches": batches,
        "samples": samples,
        "bytes_read_into_batches": bytes_seen,
        "elapsed_seconds": elapsed,
        "samples_per_second": samples / elapsed if elapsed else None,
        "mib_per_second": bytes_seen / (1024**2) / elapsed if elapsed else None,
        "note": "pipeline de carregamento local; não mede treino, acurácia ou GPU",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument(
        "--dataset",
        choices=("tabular_regression", "sequence_forecasting", "vision_classification"),
        default="tabular_regression",
    )
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--prefetch", type=int, default=0)
    parser.add_argument("--limit-batches", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = profile(
        args.corpus,
        dataset=args.dataset,
        split=args.split,
        batch_size=args.batch_size,
        prefetch=args.prefetch,
        limit_batches=args.limit_batches,
        shuffle=not args.no_shuffle,
        seed=args.seed,
    )
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
