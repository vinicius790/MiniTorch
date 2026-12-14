"""Auxiliary checks for the example catalog and console-facing CLI."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))


def test_examples_exist_and_define_entrypoints():
    assert len(EXAMPLES) == 40
    for path in EXAMPLES:
        source = path.read_text(encoding="utf-8")
        assert 'if __name__ == "__main__"' in source, f"{path.name} não tem entrypoint"
        assert "def main(" in source, f"{path.name} não expõe main()"


def test_training_script_help_is_cp1252_safe():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT)))
    env["PYTHONIOENCODING"] = "cp1252:strict"
    env["PYTHONUTF8"] = "0"
    completed = subprocess.run(
        [sys.executable, "-m", "minitorch.train_mnist", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="cp1252",
        errors="strict",
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--model" in completed.stdout
