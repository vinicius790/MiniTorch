"""Integridade dos artefatos de verificação (tests/support/golden.py, tests/fixtures/, docs/SPEC.md)."""

from __future__ import annotations

import re
from pathlib import Path

from tests.support import golden

ROOT = Path(__file__).resolve().parents[1]


def test_fnv1a64_known_vectors():
    assert golden.fnv1a64(b"") == 0xCBF29CE484222325
    assert golden.fnv1a64(b"a") == 0xAF63DC4C8601EC8C


def test_fixture_header_and_size():
    blob = (ROOT / "tests" / "fixtures" / "vectors.bin").read_bytes()
    assert golden.check_header(blob)
    assert len(blob) == 36 + 200 * 560  # cabeçalho de 36 bytes + 200 registros de 560


def test_spec_has_200_well_formed_hashes():
    text = (ROOT / "docs" / "SPEC.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\d+) \| ([0-9a-f]{16}) \|$", text, flags=re.MULTILINE)
    assert [int(i) for i, _ in rows] == list(range(200))
