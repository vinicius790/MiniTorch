"""Qualidade da API pública: docstrings em tudo e referência gerada em dia."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("gen_api_ref", ROOT / "tools" / "gen_api_ref.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_every_public_callable_has_a_docstring():
    assert _tool().missing_docstrings() == []


def test_reference_is_up_to_date(capsys):
    code = _tool().main(["--check"])
    out = capsys.readouterr().out
    assert code == 0, f"docs/referencia desatualizada — rode python tools/gen_api_ref.py\n{out}"


def test_every_module_in_package_is_documented():
    tool = _tool()
    documented = {name for name, _ in tool.MODULES}
    import minitorch

    exported_modules = {
        f"minitorch.{n}" for n in minitorch.__all__ if hasattr(getattr(minitorch, n), "__file__")
    }
    exported_modules -= {"minitorch.F"}
    missing = sorted(m for m in exported_modules if m not in documented and m != "minitorch.utils")
    assert missing == []
