#!/usr/bin/env python3
"""Atalho: ``python train_mnist.py [opções]`` sem precisar instalar o pacote.

A implementação vive em ``src/minitorch/train_mnist.py`` (também exposta como
o comando ``minitorch-train-mnist`` após ``pip install -e .``).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from minitorch.train_mnist import main  # noqa: E402

if __name__ == "__main__":
    main()
