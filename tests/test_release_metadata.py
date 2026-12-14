"""A versão e os documentos obrigatórios precisam permanecer coerentes."""

import os
import re
import subprocess
import sys
from pathlib import Path

import minitorch as mt

ROOT = Path(__file__).resolve().parents[1]


def _search(path: str, pattern: str) -> str:
    text = (ROOT / path).read_text(encoding="utf-8")
    match = re.search(pattern, text, flags=re.M)
    assert match, f"padrão não encontrado em {path}: {pattern}"
    return match.group(1)


def test_version_is_consistent_everywhere():
    version = mt.__version__
    assert _search("pyproject.toml", r'^version\s*=\s*"([^"]+)"') == version
    assert _search("CITATION.cff", r"^version:\s*(\S+)") == version
    assert _search("docs/API.md", r"^# Visão geral da API \(v([^)]+)\)") == version
    assert _search("CHANGELOG.md", r"^## \[(\d[^\]]*)\]") == version


def test_version_follows_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", mt.__version__)


def test_public_names_all_resolve():
    missing = [name for name in mt.__all__ if not hasattr(mt, name)]
    assert missing == []


def test_stability_policy_is_documented():
    policy = (ROOT / "docs" / "ESTABILIDADE.md").read_text(encoding="utf-8")
    assert "DeprecationWarning" in policy
    assert "MAJOR" in policy


def test_documentation_internal_links_resolve():
    """Todo link relativo da documentação aponta para um arquivo que existe no repositório."""
    quebrados = []
    for md in ROOT.rglob("*.md"):
        if ".git" in md.parts:
            continue
        for alvo in re.findall(r"\]\(([^)\s]+)\)", md.read_text(encoding="utf-8")):
            if alvo.startswith(("http", "mailto:", "#")):
                continue
            arq = alvo.split("#")[0]
            if arq and not ((md.parent / arq).exists() or (ROOT / arq).exists()):
                quebrados.append(f"{md.relative_to(ROOT)} -> {alvo}")
    assert quebrados == [], quebrados


def test_architecture_counts_match_cli_inventory():
    result = subprocess.run(
        [sys.executable, "-m", "minitorch", "info"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=True,
    )
    output = result.stdout
    assert "camadas nn: 90" in output
    assert "otimizadores: 15" in output
    architecture = (ROOT / "docs" / "ARQUITETURA.md").read_text(encoding="utf-8")
    assert "90 camadas" in architecture
    assert "15 otim." in architecture


def test_52_release_files_and_public_modules_are_registered():
    for path in ("docs/MIGRACAO_5_2.md", "docs/RELEASE_5_2_0.md", "docs/RASTREABILIDADE_5_2_0.md",
                 "docs/COVERAGE_BRANCH_5_2_0_2026-11-26.md", "MODEL_CARD.md",
                 "projects/README.md"):
        assert (ROOT / path).is_file(), path
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "recursive-include projects" in manifest
    assert "minitorch.experiment" in (ROOT / "tools/gen_api_ref.py").read_text(encoding="utf-8")
    assert "minitorch.reproducibility" in (ROOT / "tools/gen_api_ref.py").read_text(
        encoding="utf-8"
    )
    classifiers = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "Development Status :: 4 - Beta" in classifiers
    assert "Development Status :: 5 - Production/Stable" not in classifiers


def test_release_verifier_is_part_of_build_pipeline():
    checker = ROOT / "tools" / "check_dist.py"
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    dev_tool = (ROOT / "tools" / "dev.py").read_text(encoding="utf-8")
    assert checker.is_file()
    build_system = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'setuptools>=77.0.3' in build_system
    assert 'license = "MIT"' in build_system
    assert "python tools/check_dist.py" in workflow
    assert '"-m", "build", "--sdist", "--wheel"' in dev_tool
    assert "5.2.0" not in workflow.split("  build:", 1)[1]
    assert "mypy==2.4.1" in build_system
    assert 'python -m pip install "mypy==2.4.1"' in workflow
