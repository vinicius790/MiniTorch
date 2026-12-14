#!/usr/bin/env python3
"""Generate, inspect and verify MiniTorch's optional synthetic benchmark corpus.

Large arrays live outside the Python distribution and Git history.  They are
stored as .npy files so NumPy can memory-map them without loading the whole
corpus into RAM.  The manifest records SHA-256, shape, dtype, seed and the
NumPy version used to generate the shipped data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "benchmark_data" / "generated"
CHUNK_ROWS = 128
HASH_CHUNK_BYTES = 1024 * 1024

PROFILES = {
    "smoke": {
        "tabular": {"train": 64, "validation": 16, "test": 16, "features": 16, "targets": 2},
        "sequence": {
            "train": 64,
            "validation": 16,
            "test": 16,
            "input_steps": 32,
            "output_steps": 8,
            "channels": 2,
        },
        "vision": {"train": 64, "validation": 16, "test": 16, "image_size": 16},
    },
    "standard": {
        "tabular": {"train": 8192, "validation": 1024, "test": 1024, "features": 128, "targets": 4},
        "sequence": {
            "train": 2048,
            "validation": 512,
            "test": 512,
            "input_steps": 128,
            "output_steps": 16,
            "channels": 4,
        },
        "vision": {"train": 2048, "validation": 512, "test": 512, "image_size": 32},
    },
    # ~151 MiB of raw arrays before file-system metadata and ZIP overhead.
    "large": {
        "tabular": {
            "train": 49152,
            "validation": 8192,
            "test": 8192,
            "features": 256,
            "targets": 8,
        },
        "sequence": {
            "train": 8192,
            "validation": 2048,
            "test": 2048,
            "input_steps": 256,
            "output_steps": 32,
            "channels": 4,
        },
        "vision": {"train": 8192, "validation": 2048, "test": 2048, "image_size": 32},
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _rng(seed: int, dataset_id: int, split_id: int) -> np.random.Generator:
    # Independent substreams make a split stable when another dataset is added.
    sequence = np.random.SeedSequence(seed, spawn_key=(dataset_id, split_id))
    return np.random.default_rng(sequence)


def _write_array(
    root: Path,
    relative_path: str,
    shape: tuple[int, ...],
    dtype: np.dtype | type,
    fill: Callable[[np.memmap], None],
) -> dict[str, object]:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    try:
        fill(array)
        array.flush()
    except BaseException:
        del array
        path.unlink(missing_ok=True)
        raise
    del array
    return {
        "path": relative_path.replace("\\", "/"),
        "shape": list(shape),
        "dtype": np.dtype(dtype).name,
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _write_tabular(root: Path, spec: dict[str, int], seed: int) -> list[dict[str, object]]:
    features, targets = spec["features"], spec["targets"]
    parameter_rng = _rng(seed, 0, 99)
    weights = parameter_rng.normal(0, 0.12, size=(features, targets)).astype(np.float32)
    nonlinear_weights = parameter_rng.normal(0, 0.04, size=(min(features, 8), targets)).astype(
        np.float32
    )
    bias = parameter_rng.normal(0, 0.1, size=(targets,)).astype(np.float32)
    records: list[dict[str, object]] = []

    for split_id, split in enumerate(("train", "validation", "test")):
        count = spec[split]
        rng = _rng(seed, 0, split_id)
        x_path = f"tabular_regression/{split}_X.npy"
        y_path = f"tabular_regression/{split}_y.npy"

        def fill_x(array: np.memmap, g: np.random.Generator = rng) -> None:
            for start in range(0, count, CHUNK_ROWS):
                stop = min(start + CHUNK_ROWS, count)
                array[start:stop] = g.standard_normal((stop - start, features)).astype(np.float32)

        x_record = _write_array(root, x_path, (count, features), np.float32, fill_x)
        X = np.load(root / x_path, mmap_mode="r", allow_pickle=False)

        def fill_y(array: np.memmap, g: np.random.Generator = rng) -> None:
            for start in range(0, count, CHUNK_ROWS):
                stop = min(start + CHUNK_ROWS, count)
                batch = np.asarray(X[start:stop], dtype=np.float32)
                nonlinear = np.tanh(batch[:, : nonlinear_weights.shape[0]]) @ nonlinear_weights
                noise = g.normal(0, 0.025, size=(stop - start, targets)).astype(np.float32)
                array[start:stop] = batch @ weights + nonlinear + bias + noise

        y_record = _write_array(root, y_path, (count, targets), np.float32, fill_y)
        del X
        records.extend([x_record, y_record])
    return records


def _write_sequence(root: Path, spec: dict[str, int], seed: int) -> list[dict[str, object]]:
    channels = spec["channels"]
    total_steps = spec["input_steps"] + spec["output_steps"]
    records: list[dict[str, object]] = []

    for split_id, split in enumerate(("train", "validation", "test")):
        count = spec[split]
        rng = _rng(seed, 1, split_id)
        x_path = root / f"sequence_forecasting/{split}_X.npy"
        y_path = root / f"sequence_forecasting/{split}_y.npy"
        x_path.parent.mkdir(parents=True, exist_ok=True)
        X = np.lib.format.open_memmap(
            x_path, mode="w+", dtype=np.float32,
            shape=(count, spec["input_steps"], channels),
        )
        y = np.lib.format.open_memmap(
            y_path, mode="w+", dtype=np.float32,
            shape=(count, spec["output_steps"], channels),
        )
        try:
            for start in range(0, count, 64):
                stop = min(start + 64, count)
                n = stop - start
                amplitude = rng.uniform(0.5, 1.5, size=(n, 1, channels)).astype(np.float32)
                frequency = rng.uniform(0.008, 0.055, size=(n, 1, channels)).astype(np.float32)
                phase = rng.uniform(-np.pi, np.pi, size=(n, 1, channels)).astype(np.float32)
                harmonic = rng.uniform(1.4, 2.6, size=(n, 1, channels)).astype(np.float32)
                t = np.arange(total_steps, dtype=np.float32).reshape(1, total_steps, 1)
                series = amplitude * np.sin(frequency * t + phase)
                series += 0.22 * np.sin(frequency * harmonic * t + 0.7 * phase)
                series += rng.normal(0, 0.035, size=series.shape).astype(np.float32)
                X[start:stop] = series[:, : spec["input_steps"], :]
                y[start:stop] = series[:, spec["input_steps"] :, :]
            X.flush()
            y.flush()
        except BaseException:
            del X, y
            x_path.unlink(missing_ok=True)
            y_path.unlink(missing_ok=True)
            raise
        del X, y
        for path, shape in (
            (x_path, (count, spec["input_steps"], channels)),
            (y_path, (count, spec["output_steps"], channels)),
        ):
            records.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "shape": list(shape),
                    "dtype": "float32",
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    return records


def _draw_motif(image: np.ndarray, label: int) -> None:
    """Overlay one of ten simple, machine-generated class motifs on CHW uint8 data."""
    _, height, width = image.shape
    channel = label % image.shape[0]
    value = np.uint8(240)
    mid_y, mid_x = height // 2, width // 2
    if label == 0:
        image[channel, max(0, mid_y - 1) : mid_y + 1, :] = value
    elif label == 1:
        image[channel, :, max(0, mid_x - 1) : mid_x + 1] = value
    elif label == 2:
        idx = np.arange(min(height, width))
        image[channel, idx, idx] = value
    elif label == 3:
        idx = np.arange(min(height, width))
        image[channel, idx, width - 1 - idx] = value
    elif label == 4:
        image[channel, mid_y, :] = value
        image[channel, :, mid_x] = value
    elif label == 5:
        margin = max(2, min(height, width) // 4)
        image[channel, margin:-margin, margin] = value
        image[channel, margin:-margin, width - margin - 1] = value
        image[channel, margin, margin:-margin] = value
        image[channel, height - margin - 1, margin:-margin] = value
    elif label == 6:
        margin = max(2, min(height, width) // 3)
        image[channel, mid_y - margin : mid_y + margin, mid_x - margin : mid_x + margin] = value
    elif label == 7:
        image[channel, max(0, height // 3 - 1) : height // 3 + 1, :] = value
        image[channel, min(height - 1, 2 * height // 3), :] = value
    elif label == 8:
        image[channel, :, max(0, width // 3 - 1) : width // 3 + 1] = value
        image[channel, :, min(width - 1, 2 * width // 3)] = value
    else:
        image[channel, ::4, ::4] = value


def _write_vision(root: Path, spec: dict[str, int], seed: int) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    size = spec["image_size"]
    for split_id, split in enumerate(("train", "validation", "test")):
        count = spec[split]
        rng = _rng(seed, 2, split_id)
        x_path = f"vision_classification/{split}_X.npy"
        y_path = f"vision_classification/{split}_y.npy"

        def make_labels() -> np.ndarray:
            return rng.integers(0, 10, size=count, dtype=np.int64)

        labels = make_labels()

        def fill_x(array: np.memmap) -> None:
            for start in range(0, count, 64):
                stop = min(start + 64, count)
                batch = rng.integers(
                    0, 256, size=(stop - start, 3, size, size), dtype=np.uint8
                )
                for offset, label in enumerate(labels[start:stop]):
                    _draw_motif(batch[offset], int(label))
                array[start:stop] = batch

        def fill_y(array: np.memmap) -> None:
            array[:] = labels

        records.append(
            _write_array(root, x_path, (count, 3, size, size), np.uint8, fill_x)
        )
        records.append(_write_array(root, y_path, (count,), np.int64, fill_y))
    return records


def generate_corpus(
    output: Path | str = DEFAULT_OUTPUT,
    *,
    profile: str = "large",
    seed: int = 20261201,
    replace: bool = False,
) -> dict[str, object]:
    """Generate the corpus transactionally and return its manifest."""
    if profile not in PROFILES:
        raise ValueError(f"perfil inválido: {profile}; opções: {', '.join(PROFILES)}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed deve ser inteiro não negativo")

    raw_destination = Path(output).expanduser()
    if raw_destination.is_symlink():
        raise ValueError("output não pode ser um link simbólico")
    destination = raw_destination.resolve()
    protected = {ROOT.resolve(), (ROOT / "benchmark_data").resolve(), Path.home().resolve()}
    if destination in protected or destination == Path(destination.anchor):
        raise ValueError(f"diretório de saída protegido: {destination}")
    if ROOT.resolve().is_relative_to(destination):
        raise ValueError(f"output não pode ser ancestral do repositório: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and any(destination.iterdir()) and not replace:
        raise FileExistsError(f"diretório não vazio: {destination}; use --replace conscientemente")

    with tempfile.TemporaryDirectory(prefix="minitorch-corpus-", dir=destination.parent) as temp:
        staging = Path(temp) / "generated"
        staging.mkdir()
        spec = PROFILES[profile]
        files = []
        files.extend(_write_tabular(staging, spec["tabular"], seed))
        files.extend(_write_sequence(staging, spec["sequence"], seed))
        files.extend(_write_vision(staging, spec["vision"], seed))
        manifest: dict[str, object] = {
            "schema_version": 1,
            "name": "MiniTorch Synthetic Benchmark Corpus",
            "profile": profile,
            "seed": seed,
            "generator": "tools/benchmark_corpus.py",
            "numpy_version": np.__version__,
            "bit_generator": "PCG64 via numpy.random.default_rng/SeedSequence",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "datasets": {
                "tabular_regression": {
                    "task": "multivariate regression; targets follow a known linear + tanh mapping",
                    "features": spec["tabular"]["features"],
                    "targets": spec["tabular"]["targets"],
                },
                "sequence_forecasting": {
                    "task": "multivariate periodic signal forecasting",
                    "input_steps": spec["sequence"]["input_steps"],
                    "output_steps": spec["sequence"]["output_steps"],
                    "channels": spec["sequence"]["channels"],
                },
                "vision_classification": {
                    "task": "10-class synthetic motif classification; CHW uint8 images with noisy backgrounds",
                    "classes": 10,
                    "image_shape": [3, spec["vision"]["image_size"], spec["vision"]["image_size"]],
                },
            },
            "files": files,
            "total_data_bytes": sum(int(record["bytes"]) for record in files),
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        backup = None
        if destination.exists() and any(destination.iterdir()):
            backup = destination.with_name(destination.name + ".previous")
            if backup.exists():
                shutil.rmtree(backup)
            destination.rename(backup)
        elif destination.exists():
            destination.rmdir()
        try:
            staging.rename(destination)
        except BaseException:
            if backup is not None and backup.exists() and not destination.exists():
                backup.rename(destination)
            raise
        if backup is not None:
            shutil.rmtree(backup)

    return manifest


def verify_corpus(root: Path | str = DEFAULT_OUTPUT, *, verify_hashes: bool = True) -> dict[str, int]:
    """Validate manifest, path containment, NPY headers, sizes and SHA-256 hashes."""
    corpus = Path(root).expanduser().resolve()
    manifest_path = corpus / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifesto não encontrado: {manifest_path}")
    if manifest_path.is_symlink():
        raise ValueError("manifest.json não pode ser link simbólico")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("schema_version de manifesto não suportado")

    seen: set[str] = set()
    total = 0
    verified = 0
    for record in manifest.get("files", []):
        relative = str(record["path"])
        if relative in seen:
            raise ValueError(f"caminho duplicado no manifesto: {relative}")
        seen.add(relative)
        candidate = (corpus / relative).resolve()
        if corpus not in candidate.parents:
            raise ValueError(f"caminho fora do corpus: {relative}")
        original = corpus / relative
        if original.is_symlink():
            raise ValueError(f"links simbólicos não são permitidos no corpus: {relative}")
        if not candidate.is_file():
            raise FileNotFoundError(f"arquivo ausente: {relative}")
        actual_size = candidate.stat().st_size
        if actual_size != int(record["bytes"]):
            raise ValueError(f"tamanho divergente em {relative}: {actual_size} != {record['bytes']}")
        array = np.load(candidate, mmap_mode="r", allow_pickle=False)
        if list(array.shape) != record["shape"]:
            raise ValueError(f"shape divergente em {relative}")
        if array.dtype.name != record["dtype"]:
            raise ValueError(f"dtype divergente em {relative}")
        for start in range(0, len(array), 1024):
            block = array[start : start + 1024]
            if array.dtype.kind in "fc" and not np.isfinite(block).all():
                raise ValueError(f"NaN/Inf encontrado em {relative}")
            if relative.startswith("vision_classification/") and relative.endswith("_y.npy"):
                if block.size and (int(block.min()) < 0 or int(block.max()) > 9):
                    raise ValueError(f"rótulo fora de [0, 9] em {relative}")
        del array
        if verify_hashes and _sha256(candidate) != record["sha256"]:
            raise ValueError(f"SHA-256 divergente em {relative}")
        total += actual_size
        verified += 1

    if not verified:
        raise ValueError("manifesto não contém arquivos")
    actual_arrays = {
        path.relative_to(corpus).as_posix()
        for path in corpus.rglob("*.npy")
        if path.is_file()
    }
    if actual_arrays != seen:
        raise ValueError(
            f"conjunto de arrays diverge do manifesto: extras={sorted(actual_arrays - seen)}, "
            f"ausentes={sorted(seen - actual_arrays)}"
        )
    if total != int(manifest.get("total_data_bytes", -1)):
        raise ValueError("total_data_bytes não corresponde à soma dos arquivos")
    return {"files_verified": verified, "data_bytes": total}


def describe_corpus(root: Path | str = DEFAULT_OUTPUT) -> dict[str, object]:
    """Return a concise, machine-readable corpus summary after structural validation."""
    corpus = Path(root).expanduser().resolve()
    summary = verify_corpus(corpus, verify_hashes=False)
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    return {
        "name": manifest["name"],
        "profile": manifest["profile"],
        "seed": manifest["seed"],
        "numpy_version": manifest["numpy_version"],
        **summary,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate", help="gera o corpus em formato .npy")
    generate.add_argument("--profile", choices=tuple(PROFILES), default="large")
    generate.add_argument("--seed", type=int, default=20261201)
    generate.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    generate.add_argument("--replace", action="store_true")

    verify = subparsers.add_parser("verify", help="valida shape, dtype, tamanho e hashes")
    verify.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    verify.add_argument("--skip-hashes", action="store_true")

    info = subparsers.add_parser("info", help="mostra resumo do corpus")
    info.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "generate":
            result = generate_corpus(args.output, profile=args.profile, seed=args.seed, replace=args.replace)
            print(json.dumps({"manifest": str(args.output / "manifest.json"), "total_data_bytes": result["total_data_bytes"], "files": len(result["files"])}, indent=2))
        elif args.command == "verify":
            result = verify_corpus(args.input, verify_hashes=not args.skip_hashes)
            print(json.dumps({"status": "ok", **result}, indent=2))
        else:
            print(json.dumps(describe_corpus(args.input), indent=2, ensure_ascii=False))
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
