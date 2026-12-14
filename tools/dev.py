#!/usr/bin/env python3
"""Comandos do projeto.

Uso: python tools/dev.py {test,test-matrix,cov,lint,format,examples,bench,bench-pyperf,build,package,apiref}
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
    "htmlcov",
}


def run(args: list[str], env: dict | None = None) -> None:
    subprocess.run(args, cwd=ROOT, env=env, check=True)


def _env() -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")) if p
    )
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def _inside_venv(path: Path) -> bool:
    """Um diretório do projeto com ``pyvenv.cfg`` é um ambiente virtual, qualquer que seja o nome."""
    return any(
        (parent / "pyvenv.cfg").is_file() for parent in path.parents if ROOT in parent.parents
    )


def package() -> Path:
    """Gera dist/<projeto>.zip com fontes (sem caches/venv/dist/corpus binário)."""
    destination = ROOT / "dist" / (ROOT.name + ".zip")
    destination.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as out:
        for path in sorted(ROOT.rglob("*")):
            parts = path.relative_to(ROOT).parts
            if not path.is_file() or path.is_symlink():
                continue
            if any(p in EXCLUDE or p.endswith(".egg-info") for p in parts):
                continue
            # O corpus é um pacote complementar distribuído pelo ZIP de entrega,
            # não pelo ZIP genérico de fontes nem pelo wheel/sdist Python.
            if parts[:2] == ("benchmark_data", "generated"):
                continue
            if _inside_venv(path):
                continue
            if (
                path.suffix in {".pyc", ".pyo"}
                or path.name == ".coverage"
                or path.name.startswith(".coverage.")
            ):
                continue
            out.write(path, Path(ROOT.name) / path.relative_to(ROOT))
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "test",
            "test-matrix",
            "cov",
            "lint",
            "format",
            "examples",
            "bench",
            "bench-pyperf",
            "build",
            "package",
            "apiref",
        ],
    )
    args = parser.parse_args()
    py = sys.executable

    if args.command == "package":
        print(package())
    elif args.command == "apiref":
        run([py, str(ROOT / "tools" / "gen_api_ref.py")], _env())
    elif args.command == "test":
        run([py, str(ROOT / "tools" / "test_matrix.py"), "--no-coverage"], _env())
    elif args.command == "test-matrix":
        run([py, str(ROOT / "tools" / "test_matrix.py"), "--no-coverage"], _env())
    elif args.command == "cov":
        run(
            [py, str(ROOT / "tools" / "test_matrix.py"), "--coverage", "--fail-under", "95"], _env()
        )
    elif args.command == "lint":
        run([py, "-m", "ruff", "check", "."])
        run([py, "-m", "ruff", "format", "--check", "."])
    elif args.command == "format":
        run([py, "-m", "ruff", "check", "--fix", "."])
        run([py, "-m", "ruff", "format", "."])
    elif args.command == "examples":
        # Cada script recebe um processo próprio para isolar RNG/estado global
        # e executar com a codificação CP1252 estrita documentada.
        run([py, str(ROOT / "tools" / "run_examples.py")], _env())
    elif args.command == "bench":
        run([py, str(ROOT / "tools" / "bench.py")], _env())
    elif args.command == "bench-pyperf":
        run([py, str(ROOT / "tools" / "bench_pyperf.py"), "--rigorous"], _env())
    else:  # build
        run([py, "-m", "build", "--sdist", "--wheel", "--outdir", str(ROOT / "dist")])
        run([py, str(ROOT / "tools" / "check_dist.py")], _env())


if __name__ == "__main__":
    main()
