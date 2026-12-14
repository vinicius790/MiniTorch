"""Gradient clipping pela norma global."""

from __future__ import annotations

from typing import Iterable, List

import numpy as np


def clip_grad(gs: Iterable, maxn: float = 1.0) -> List:
    """Reescala os gradientes ``gs`` (escalares ou arrays) para que a norma L2
    global seja no máximo ``maxn``. Devolve uma nova lista; não altera a entrada.
    """
    if maxn < 0:
        raise ValueError(f"maxn deve ser >= 0; recebeu {maxn}")
    gs = list(gs)
    n = float(np.sqrt(sum(float(np.sum(np.square(g))) for g in gs)))
    if n <= maxn or n == 0:
        return gs
    s = maxn / n
    return [g * s for g in gs]
