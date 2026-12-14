"""As contagens citadas na documentação precisam bater com `python -m minitorch info`."""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _cli_counts() -> dict[str, int]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run(
        [sys.executable, "-m", "minitorch", "info"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout
    return {
        "camadas": int(re.search(r"camadas nn: (\d+)", out).group(1)),
        "otimizadores": int(re.search(r"otimizadores: (\d+)", out).group(1)),
        "schedulers": int(re.search(r"schedulers: (\d+)", out).group(1)),
    }


PATTERNS = {
    "camadas": r"~?(\d+)\s+(?:módulos/)?camadas",
    "otimizadores": r"(\d+) otim(?:izadores|\.)",
    "schedulers": r"(\d+) schedulers",
}

DOCS = [
    ROOT / "README.md",
    ROOT / "docs" / "ARQUITETURA.md",
    ROOT / "src" / "minitorch" / "__init__.py",
]


def test_documented_counts_match_cli():
    expected = _cli_counts()
    for doc in DOCS:
        text = doc.read_text(encoding="utf-8")
        for key, pattern in PATTERNS.items():
            found = [int(n) for n in re.findall(pattern, text)]
            assert found, f"{doc.name}: nenhuma menção a {key}"
            assert all(n == expected[key] for n in found), (
                f"{doc.name}: {key} citado como {found}, mas o CLI diz {expected[key]}"
            )
