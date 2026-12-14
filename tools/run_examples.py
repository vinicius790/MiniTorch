#!/usr/bin/env python3
"""Run example scripts in isolated interpreters with a strict CP1252 console.

Use ``python tools/run_examples.py`` to run all scripts, or ``--chunk-index N``
to run a stable chunk. ``--coverage`` appends each child process to the active
coverage data file (requires the development extra).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def example_chunks(
    paths: Sequence[Path], chunk_size: int = 3
) -> list[tuple[int, list[Path]]]:
    """Return deterministic, zero-based chunks for a sorted sequence of scripts."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size deve ser um inteiro positivo")
    ordered = sorted(paths)
    return [
        (index, list(ordered[start : start + chunk_size]))
        for index, start in enumerate(range(0, len(ordered), chunk_size))
    ]


def select_chunks(
    chunks: list[tuple[int, list[Path]]], chunk_index: int | None
) -> list[tuple[int, list[Path]]]:
    """Select a chunk while preserving its original stable ID."""
    if chunk_index is None:
        return chunks
    if (
        isinstance(chunk_index, bool)
        or not isinstance(chunk_index, int)
        or not 0 <= chunk_index < len(chunks)
    ):
        raise ValueError(f"chunk_index deve estar entre 0 e {len(chunks) - 1}")
    return [chunks[chunk_index]]


def _environment() -> dict[str, str]:
    env = os.environ.copy()
    paths = (str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", ""))
    env["PYTHONPATH"] = os.pathsep.join(value for value in paths if value)
    env["PYTHONIOENCODING"] = "cp1252:strict"
    env["PYTHONUTF8"] = "0"
    return env


def _run_one(path: Path, timeout: float, coverage: bool) -> bool:
    command = [sys.executable]
    if coverage:
        command.extend(
            ["-m", "coverage", "run", "--append", "--branch", "--source=minitorch"]
        )
    command.append(str(path))

    with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                env=_environment(),
                stdout=stdout_file,
                stderr=stderr_file,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            result_code = None
            failure = f"timeout após {timeout:g}s"
        else:
            result_code = result.returncode
            failure = ""
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout_bytes = stdout_file.read()
        stderr_bytes = stderr_file.read()

    try:
        stdout = stdout_bytes.decode("cp1252", errors="strict")
        stderr = stderr_bytes.decode("cp1252", errors="strict")
    except UnicodeDecodeError as exc:
        print(f"[FALHA] {path.name}: saída não decodificável em CP1252: {exc}")
        return False

    if result_code != 0 or not stdout.strip():
        reason = failure or f"exit code {result_code}; stdout vazio={not bool(stdout.strip())}"
        print(f"[FALHA] {path.name}: {reason}")
        if stdout:
            print(f"stdout:\n{stdout}")
        if stderr:
            print(f"stderr:\n{stderr}")
        return False

    print(f"[OK] {path.name}")
    for line in stdout.rstrip().splitlines():
        print(f"  {line}")
    if stderr.strip():
        print(f"  stderr: {stderr.strip()}")
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-size", type=int, default=3)
    parser.add_argument("--chunk-index", type=int)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--coverage", action="store_true")
    args = parser.parse_args(argv)

    if args.timeout <= 0:
        parser.error("--timeout deve ser positivo")
    try:
        chunks = select_chunks(
            example_chunks(list(EXAMPLES.glob("*.py")), args.chunk_size), args.chunk_index
        )
    except ValueError as exc:
        parser.error(str(exc))

    total = sum(len(paths) for _, paths in chunks)
    failed: list[str] = []
    passed = 0
    for chunk_index, paths in chunks:
        print(f"\n=== examples-{chunk_index:02d}: {len(paths)} scripts ===", flush=True)
        for path in paths:
            if _run_one(path, args.timeout, args.coverage):
                passed += 1
            else:
                failed.append(path.name)

    print(f"\nExemplos: {passed}/{total} aprovados; {len(failed)} falharam.")
    if failed:
        print("Falhas: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
