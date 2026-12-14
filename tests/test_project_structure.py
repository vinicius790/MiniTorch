"""Contratos de organização da árvore de fontes e da documentação local."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN_LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)|!\[[^\]]*\]\(([^)]+)\)")


def test_canonical_directories_and_support_files_exist():
    expected = (
        "src/minitorch",
        "tests/fixtures/vectors.bin",
        "tests/support/golden.py",
        "docs/PROJECT_STRUCTURE.md",
        "docs/adr/0027-organizacao-da-arvore.md",
        "docs/historico/README.md",
        "docs/historico/planos/PLANO_MESTRE_DESENVOLVIMENTO_EVOLUCAO.md",
        "docs/historico/relatorios/README.md",
        "docs/historico/manifests/README.md",
        "benchmark_data/README.md",
        "benchmarks/README.md",
        "tools/README.md",
    )
    missing = [name for name in expected if not (ROOT / name).exists()]
    assert not missing, f"Caminhos canônicos ausentes: {missing}"


def test_legacy_files_are_not_left_in_the_repository_root():
    moved = (
        "golden.py",
        "fixtures",
        "PLANO_MESTRE_DESENVOLVIMENTO_EVOLUCAO.md",
        "RELATORIO_BASELINE_MINITORCH.md",
        "RELATORIO_IMPLEMENTACAO_ROADMAP.md",
        "RELATORIO_TESTES_E_COBERTURA_5.0.0.md",
        "RELATORIO_TESTES_E_COBERTURA_5.1.0.md",
        "LEIA-ME-ENTREGA.md",
        "INVENTARIO_ARQUIVO_MINITORCH.json",
        "MANIFESTO_SHA256_EXTRACAO.json",
        "MANIFESTO_RELEASE_5.0.0.json",
        "MANIFESTO_RELEASE_5.1.0.json",
        "SHA256SUMS_MINITORCH_5.1.0.txt",
    )
    leftovers = [name for name in moved if (ROOT / name).exists()]
    assert not leftovers, f"Arquivos históricos ainda misturados à raiz: {leftovers}"
    assert not (ROOT / "src" / "minitorch.egg-info").exists(), "egg-info gerado não deve ser distribuído"


def test_documentation_local_links_resolve():
    broken: list[str] = []
    for document in sorted(ROOT.rglob("*.md")):
        if ".git" in document.parts:
            continue
        text = document.read_text(encoding="utf-8")
        for match in MARKDOWN_LINK.finditer(text):
            raw = (match.group(1) or match.group(2) or "").strip()
            if not raw or raw.startswith(("http://", "https://", "mailto:", "#", "data:")):
                continue
            destination = raw.split("#", 1)[0].split("?", 1)[0]
            if not destination:
                continue
            target = (document.parent / unquote(destination)).resolve()
            try:
                target.relative_to(ROOT)
            except ValueError:
                broken.append(f"{document.relative_to(ROOT)} -> link fora da árvore: {raw}")
                continue
            if not target.exists():
                broken.append(f"{document.relative_to(ROOT)} -> destino ausente: {raw}")
    assert not broken, "Links Markdown locais inválidos:\n" + "\n".join(broken)


def test_historical_release_manifest_checksum_is_preserved():
    checksums = ROOT / "docs" / "historico" / "manifests" / "SHA256SUMS_MINITORCH_5.1.0.txt"
    lines = [line.split() for line in checksums.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines, "manifesto de checksums histórico vazio"
    verified = []
    unavailable_historical_artifacts = []
    for digest, name in lines:
        # The old wheel/sdist are referenced by the 5.1.0 checksum record, but
        # are not part of this 10.0.1 project archive. The manifest itself is
        # preserved and must still match its original checksum.
        target = checksums.parent / name
        if not target.is_file():
            unavailable_historical_artifacts.append(name)
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual == digest, f"checksum histórico divergente: {name}"
        verified.append(name)
    assert verified == ["MANIFESTO_RELEASE_5.1.0.json"]
    assert set(unavailable_historical_artifacts) == {
        "dist/minitorch-5.1.0-py3-none-any.whl",
        "dist/minitorch-5.1.0.tar.gz",
    }
