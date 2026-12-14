"""Regularização por Dropout."""

from __future__ import annotations

from typing import Optional

import numpy as np

from minitorch import functional as F
from minitorch.nn.module import Module
from minitorch.tensor import Tensor


class Dropout(Module):
    """Em treino zera cada elemento com probabilidade ``p`` e escala o resto por
    1/(1-p); em ``eval()`` é a identidade."""

    def __init__(self, p: float = 0.5, rng: Optional[np.random.Generator] = None) -> None:
        super().__init__()
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p deve estar em [0, 1]; recebeu {p}")
        self.p = p
        self.rng = rng

    def forward(self, x: Tensor) -> Tensor:
        return F.dropout(x, self.p, self.training, self.rng)

    def extra_repr(self) -> str:
        return f"p={self.p}"
