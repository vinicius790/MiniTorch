#!/usr/bin/env python3
"""Micro-benchmarks do MiniTorch (atalho para ``python -m minitorch bench``).

Uso: python tools/bench.py [--repeats 10] [--batch 128] [--models mlp cnn gpt]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minitorch.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["bench", *sys.argv[1:]]))
