"""Verifica o diagnóstico do runtime e o formato JSON da CLI."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from minitorch import __version__ as VERSAO

ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run([sys.executable, "-m", "minitorch", "doctor", *args],
                          cwd=ROOT, env=env, text=True, capture_output=True, check=True)


def test_doctor_human_output_reports_runtime():
    result = _run()
    assert f"MiniTorch {VERSAO}" in result.stdout
    assert "Python:" in result.stdout
    assert "NumPy:" in result.stdout
    assert "extras" in result.stdout.lower()


def test_doctor_json_is_machine_readable():
    result = _run("--json")
    report = json.loads(result.stdout)
    assert report["minitorch"] == VERSAO
    assert report["checks"]["python_supported"] is True
    assert report["checks"]["numpy_supported"] is True
    assert "tokenizers" in report["optional_dependencies"]
