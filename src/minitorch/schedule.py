"""Agendadores de learning rate."""

from __future__ import annotations


def step_lr(lr: float, epoch: int, step: int = 10, gamma: float = 0.1) -> float:
    """Decai ``lr`` por ``gamma`` a cada ``step`` épocas (``epoch`` começa em 0)."""
    if step < 1:
        raise ValueError(f"step deve ser >= 1; recebeu {step}")
    return lr * (gamma ** (epoch // step))
