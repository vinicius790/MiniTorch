"""Os trechos de código Python da documentação precisam rodar como estão."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = [
    ROOT / "README.md",
    ROOT / "docs" / "TUTORIAL.md",
    *sorted((ROOT / "docs" / "guias").glob("*.md")),
]


def test_all_guides_are_tested():
    assert len(DOCS) >= 13  # README + tutorial + 11 guias


BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


@pytest.mark.parametrize("doc", DOCS, ids=[d.name for d in DOCS])
def test_python_blocks_execute(doc, tmp_path, monkeypatch, capsys):
    blocks = BLOCK.findall(doc.read_text(encoding="utf-8"))
    assert blocks, f"{doc.name} sem blocos ```python"
    monkeypatch.chdir(tmp_path)  # trechos que gravam arquivos ficam no tmp
    namespace: dict = {"__name__": "__doc_test__"}
    for i, code in enumerate(blocks):
        try:
            exec(compile(code, f"{doc.name}[bloco {i}]", "exec"), namespace)
        except Exception as exc:  # pragma: no cover - mensagem de diagnóstico
            pytest.fail(f"{doc.name}, bloco {i} falhou: {exc!r}\n{code}")
    capsys.readouterr()
    mt = namespace.get("mt")
    if mt is not None:  # trechos podem mudar o dtype global; restaura para os demais testes
        mt.set_default_dtype("float64")
