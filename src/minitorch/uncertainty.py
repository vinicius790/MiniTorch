"""Quantificação de incerteza: temperature scaling e predição conforme."""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from minitorch import functional as F
from minitorch.nn.module import Module, Parameter
from minitorch.optim import Adam
from minitorch.tensor import Tensor, get_default_dtype

__all__ = ["TemperatureScaler", "SplitConformalClassifier"]


class TemperatureScaler(Module):
    """Calibra logits dividindo-os por uma temperatura T = exp(log_temp) > 0."""

    def __init__(self) -> None:
        """Inicializa com T = 1 (log_temp = 0)."""
        super().__init__()
        self.log_temp = Parameter(np.zeros(1, dtype=get_default_dtype()))

    def forward(self, logits: Tensor) -> Tensor:
        """Devolve ``logits / exp(log_temp)``; o argmax não muda."""
        return logits / self.log_temp.exp()

    def fit(
        self, logits: Any, targets: Any, lr: float = 0.05, max_iter: int = 100
    ) -> float:
        """Ajusta a temperatura minimizando a NLL com Adam e devolve T."""
        x = (
            logits
            if isinstance(logits, Tensor)
            else Tensor(np.asarray(logits, dtype=get_default_dtype()), requires_grad=False)
        )
        y = np.asarray(targets.data if isinstance(targets, Tensor) else targets, dtype=np.int64)
        opt = Adam([self.log_temp], lr=lr)
        for _ in range(max_iter):
            opt.zero_grad()
            loss = F.cross_entropy(self.forward(x), y)
            loss.backward()
            opt.step()
        return float(np.exp(self.log_temp.data[0]))


class SplitConformalClassifier:
    """Classificador conforme dividido com score ``1 - p(classe verdadeira)``."""

    def __init__(self, alpha: float = 0.1) -> None:
        """Define o nível de erro ``alpha`` (cobertura alvo 1 - alpha)."""
        if isinstance(alpha, bool) or not (0.0 < float(alpha) < 1.0):
            raise ValueError("alpha deve estar estritamente em (0, 1)")
        self.alpha = float(alpha)
        self.qhat: Optional[float] = None

    def calibrate(self, probs: Any, y: Any) -> float:
        """Calcula o quantil conforme a partir de probabilidades e rótulos de calibração."""
        p_arr = np.asarray(probs.data if isinstance(probs, Tensor) else probs, dtype=np.float64)
        y_arr = np.asarray(y.data if isinstance(y, Tensor) else y, dtype=np.int64)
        n = len(y_arr)
        if n == 0 or p_arr.ndim != 2 or p_arr.shape[0] != n:
            raise ValueError("probs deve ter shape (N, K) compatível com y não vazio")
        scores = 1.0 - p_arr[np.arange(n), y_arr]
        level = min(np.ceil((n + 1) * (1.0 - self.alpha)) / n, 1.0)
        self.qhat = float(np.quantile(scores, level, method="higher"))
        return self.qhat

    def predict_sets(self, probs: Any) -> np.ndarray:
        """Devolve máscara booleana (n, K) das classes no conjunto de predição."""
        if self.qhat is None:
            raise RuntimeError("Chame calibrate antes de predict_sets.")
        p_arr = np.asarray(probs.data if isinstance(probs, Tensor) else probs, dtype=np.float64)
        return (1.0 - p_arr) <= self.qhat

    def evaluate(self, probs: Any, y: Any) -> Dict[str, float]:
        """Calcula cobertura empírica e tamanho médio dos conjuntos."""
        sets = self.predict_sets(probs)
        y_arr = np.asarray(y.data if isinstance(y, Tensor) else y, dtype=np.int64)
        cov = sets[np.arange(len(y_arr)), y_arr].mean()
        return {
            "empirical_coverage": float(cov),
            "average_set_size": float(sets.sum(axis=1).mean()),
        }
