"""Perdas de destilação e contrastivas (InfoNCE) compostas de ops diferenciáveis."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

import minitorch.functional as F
from minitorch.tensor import Tensor

__all__ = ["info_nce_loss", "distillation_loss"]


def info_nce_loss(
    queries: Tensor,
    keys: Tensor,
    temperature: float = 0.07,
    normalize: bool = True,
) -> Tensor:
    """Perda InfoNCE com negativos no lote.

    Calcula ``cross_entropy(queries @ keys.T / temperature, arange(N))``: o par
    ``(queries[i], keys[i])`` é positivo e os demais pares do lote são negativos.
    """
    if temperature <= 0:
        raise ValueError("temperature deve ser > 0")
    if queries.shape != keys.shape or len(queries.shape) != 2:
        raise ValueError("queries e keys devem ter o mesmo shape (N, D)")
    if normalize:
        queries = F.normalize(queries, axis=1)
        keys = F.normalize(keys, axis=1)
    logits = (queries @ keys.T) / temperature
    targets = np.arange(queries.shape[0])
    return F.cross_entropy(logits, targets)


def distillation_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    targets: Optional[Any] = None,
    temperature: float = 2.0,
    alpha: float = 0.5,
) -> Tensor:
    """Perda de destilação de conhecimento (Hinton et al.).

    ``alpha * T² * KL(softmax(teacher/T) || softmax(student/T))`` com o professor
    desconectado do grafo; se ``targets`` for dado, soma ``(1-alpha) * cross_entropy``.
    """
    if temperature <= 0:
        raise ValueError("temperature deve ser > 0")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha deve estar em [0, 1]")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student_logits e teacher_logits devem ter o mesmo shape")
    t = teacher_logits.detach()
    log_p_t = F.log_softmax(t / temperature, axis=-1)
    p_t = log_p_t.exp()
    log_p_s = F.log_softmax(student_logits / temperature, axis=-1)
    n = student_logits.shape[0]
    kl = (p_t * (log_p_t - log_p_s)).sum() / n
    kd = kl * (temperature**2)
    if targets is None:
        return kd
    return kd * alpha + F.cross_entropy(student_logits, targets) * (1.0 - alpha)
