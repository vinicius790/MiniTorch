"""Contratos locais do verificador dos artefatos de release."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _checker():
    spec = importlib.util.spec_from_file_location("check_dist", ROOT / "tools" / "check_dist.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name",
    [
        "../escape.py",
        "/absolute/file",
        "pkg/../../escape",
        "pkg\\file.py",
        "C:/escape.py",
        "pkg//file.py",
        "pkg/./file.py",
    ],
)
def test_release_verifier_rejects_unsafe_archive_paths(name):
    with pytest.raises(ValueError, match="caminho inseguro"):
        _checker()._safe_member_name(name)


@pytest.mark.parametrize(
    "name", [".git/config", "project/.venv/bin/python", "pkg/__pycache__/x.pyc", "pkg/build/temp.py"]
)
def test_release_verifier_rejects_private_build_content(name):
    with pytest.raises(ValueError, match="temporário/privado"):
        _checker()._safe_member_name(name)


def test_release_verifier_accepts_normal_package_paths():
    checker = _checker()
    for name in (
        "minitorch/__init__.py",
        "minitorch-10.0.1.dist-info/METADATA",
        "src/minitorch/tensor.py",
    ):
        checker._safe_member_name(name)


def test_release_verifier_allows_only_sdist_generated_metadata_directory():
    checker = _checker()
    checker._safe_member_name(
        "minitorch-10.0.1/src/minitorch.egg-info/PKG-INFO",
        allowed_egg_info="minitorch-10.0.1/src/minitorch.egg-info",
    )
    with pytest.raises(ValueError, match="egg-info inesperados"):
        checker._safe_member_name(
            "minitorch-10.0.1/src/other.egg-info/PKG-INFO",
            allowed_egg_info="minitorch-10.0.1/src/minitorch.egg-info",
        )


def test_release_verifier_keeps_synthetic_corpus_out_of_python_distributions():
    checker = _checker()
    for name in (
        "benchmarks/README.md",
        "benchmarks/profile_corpus.py",
        "benchmarks/train_corpus.py",
        "benchmark_data/README.md",
        "docs/ENTREGA_ENGENHARIA_CORPUS_2026-12-01.md",
        "docs/historico/planos/PLANO_MESTRE_DESENVOLVIMENTO_EVOLUCAO.md",
        "docs/historico/manifests/MANIFESTO_RELEASE_5.1.0.json",
        "tests/support/golden.py",
        "tests/fixtures/vectors.bin",
    ):
        assert name in checker.REQUIRED_SDIST_FILES
    with pytest.raises(ValueError, match="corpus binário"):
        checker._safe_member_name("benchmark_data/generated/tabular/train_X.npy")
