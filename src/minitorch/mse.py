"""MSE sobre sequências Python/NumPy (versão sem autograd).

Para treinar com autograd use ``minitorch.functional.mse_loss``.
"""

from __future__ import annotations

from typing import Sequence


def mse(y: Sequence[float], p: Sequence[float]) -> float:
    """Erro quadrático médio entre ``y`` (alvo) e ``p`` (predição)."""
    if len(y) != len(p):
        raise ValueError(f"tamanhos diferentes: {len(y)} vs {len(p)}")
    n = max(1, len(y))
    return sum((a - b) ** 2 for a, b in zip(y, p)) / n
