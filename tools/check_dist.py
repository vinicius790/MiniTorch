#!/usr/bin/env python3
"""Validate the wheel and source distribution produced for the current project version.

Usage: ``python tools/check_dist.py [dist-directory]``.
The check is intentionally offline and uses only the Python standard library.
"""
from __future__ import annotations

import argparse
from email.parser import BytesParser
from pathlib import Path, PurePosixPath, PureWindowsPath
import tarfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_WHEEL_FILES = {
    "minitorch/__init__.py",
    "minitorch/py.typed",
    "minitorch/tensor.py",
    "minitorch/nn/utils.py",
}
REQUIRED_SDIST_FILES = {
    "pyproject.toml",
    "MANIFEST.in",
    "src/minitorch/__init__.py",
    "src/minitorch/py.typed",
    "src/minitorch/tensor.py",
    "tests/test_tensor_ops.py",
    "docs/README.md",
    "projects/README.md",
    "docs/historico/planos/PLANO_MESTRE_DESENVOLVIMENTO_EVOLUCAO.md",
    "docs/historico/relatorios/RELATORIO_IMPLEMENTACAO_ROADMAP.md",
    "docs/historico/relatorios/RELATORIO_BASELINE_MINITORCH.md",
    "docs/historico/relatorios/RELATORIO_TESTES_E_COBERTURA_5.0.0.md",
    "docs/historico/relatorios/RELATORIO_TESTES_E_COBERTURA_5.1.0.md",
    "docs/historico/relatorios/LEIA-ME-ENTREGA.md",
    "docs/historico/manifests/INVENTARIO_ARQUIVO_MINITORCH.json",
    "docs/historico/manifests/MANIFESTO_SHA256_EXTRACAO.json",
    "docs/historico/manifests/MANIFESTO_RELEASE_5.0.0.json",
    "docs/historico/manifests/MANIFESTO_RELEASE_5.1.0.json",
    "docs/historico/manifests/SHA256SUMS_MINITORCH_5.1.0.txt",
    "tests/support/golden.py",
    "tests/fixtures/vectors.bin",
    "benchmarks/README.md",
    "benchmarks/profile_corpus.py",
    "benchmarks/train_corpus.py",
    "benchmark_data/README.md",
    "docs/ENTREGA_ENGENHARIA_CORPUS_2026-12-01.md",
}
EXCLUDED_PARTS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", "htmlcov", "dist", "build",
}


def _safe_member_name(name: str, *, allowed_egg_info: str | None = None) -> None:
    path = PurePosixPath(name)
    windows_path = PureWindowsPath(name)
    raw_parts = (name[:-1] if name.endswith("/") else name).split("/")
    if (
        not name
        or path.is_absolute()
        or windows_path.is_absolute()
        or bool(windows_path.drive)
        or ".." in path.parts
        or "\\" in name
        or any(part in ("", ".") for part in raw_parts)
    ):
        raise ValueError(f"caminho inseguro no artefato: {name!r}")
    if any(part in EXCLUDED_PARTS for part in path.parts):
        raise ValueError(f"arquivo temporário/privado presente no artefato: {name!r}")
    if path.parts[:2] == ("benchmark_data", "generated"):
        raise ValueError(f"corpus binário não pode entrar na distribuição Python: {name!r}")
    if any(part.endswith(".egg-info") for part in path.parts) and not (
        allowed_egg_info is not None
        and (name == allowed_egg_info or name.startswith(allowed_egg_info + "/"))
    ):
        raise ValueError(f"metadados egg-info inesperados no artefato: {name!r}")


def _metadata(payload: bytes, label: str, expected_version: str) -> None:
    metadata = BytesParser().parsebytes(payload)
    if metadata.get("Name", "").lower().replace("_", "-") != "minitorch":
        raise ValueError(f"{label}: Name inesperado: {metadata.get('Name')!r}")
    if metadata.get("Version") != expected_version:
        raise ValueError(
            f"{label}: versão {metadata.get('Version')!r}; esperada {expected_version!r}"
        )


def check_wheel(path: Path, version: str) -> None:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError(f"{path.name}: caminhos duplicados no wheel")
        for name in names:
            _safe_member_name(name)
        missing = sorted(REQUIRED_WHEEL_FILES - set(names))
        if missing:
            raise ValueError(f"{path.name}: arquivos obrigatórios ausentes: {missing}")
        metadata_files = [n for n in names if n.endswith(".dist-info/METADATA")]
        if len(metadata_files) != 1:
            raise ValueError(f"{path.name}: esperado um único dist-info/METADATA")
        _metadata(archive.read(metadata_files[0]), path.name, version)
        entry_files = [n for n in names if n.endswith(".dist-info/entry_points.txt")]
        if len(entry_files) != 1:
            raise ValueError(f"{path.name}: entry_points.txt ausente ou duplicado")
        entries = archive.read(entry_files[0]).decode("utf-8")
        for script in ("minitorch =", "minitorch-train-mnist ="):
            if script not in entries:
                raise ValueError(f"{path.name}: console script ausente: {script}")


def check_sdist(path: Path, version: str) -> None:
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)):
            raise ValueError(f"{path.name}: caminhos duplicados no sdist")
        expected_root = f"minitorch-{version}"
        for member in members:
            _safe_member_name(
                member.name,
                allowed_egg_info=f"{expected_root}/src/minitorch.egg-info",
            )
            if member.issym() or member.islnk():
                raise ValueError(f"{path.name}: links não são permitidos: {member.name!r}")
        roots = {PurePosixPath(name).parts[0] for name in names if PurePosixPath(name).parts}
        if roots != {expected_root}:
            raise ValueError(f"{path.name}: raiz {roots!r}; esperada {expected_root!r}")
        relative = {"/".join(PurePosixPath(name).parts[1:]) for name in names}
        missing = sorted(REQUIRED_SDIST_FILES - relative)
        if missing:
            raise ValueError(f"{path.name}: arquivos obrigatórios ausentes: {missing}")
        metadata_path = f"{expected_root}/PKG-INFO"
        metadata_member = archive.getmember(metadata_path)
        stream = archive.extractfile(metadata_member)
        if stream is None:
            raise ValueError(f"{path.name}: PKG-INFO não pode ser lido")
        _metadata(stream.read(), path.name, version)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dist", nargs="?", type=Path, default=ROOT / "dist")
    args = parser.parse_args(argv)
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = str(config["project"]["version"])
    if not args.dist.is_dir():
        raise SystemExit(f"diretório de distribuição não existe: {args.dist}")
    wheels = sorted(args.dist.glob(f"minitorch-{version}-*.whl"))
    sdists = sorted(args.dist.glob(f"minitorch-{version}.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit(
            f"esperado um wheel e um sdist da versão {version}; encontrados "
            f"wheels={len(wheels)}, sdists={len(sdists)} em {args.dist}"
        )
    check_wheel(wheels[0], version)
    check_sdist(sdists[0], version)
    print(f"Artefatos válidos: {wheels[0].name} e {sdists[0].name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
