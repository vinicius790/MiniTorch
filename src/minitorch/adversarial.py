"""Ataques adversariais por gradiente e avaliação de robustez.

* :func:`fgsm` — Fast Gradient Sign Method (Goodfellow et al., 2015):
  ``x' = x + ε·sinal(∇ₓ L)`` — um passo.
* :func:`pgd` — Projected Gradient Descent (Madry et al., 2018): vários passos
  com projeção na bola ``‖x' − x‖ ≤ ε`` (norma L∞ ou L2), início aleatório.
* :func:`adversarial_accuracy` — acurácia sob ataque.

``targeted=True`` *diminui* a perda em relação a ``y`` (leva o modelo à classe
``y`` escolhida pelo atacante). ``clip=(lo, hi)`` mantém as entradas válidas
(ex.: pixels em [0, 1]).
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple, Union

import numpy as np

from minitorch import functional as F
from minitorch.nn.module import Module
from minitorch.tensor import Tensor, no_grad

__all__ = ["fgsm", "pgd", "adversarial_accuracy"]

Model = Union[Module, Callable[[Tensor], Tensor]]
LossFn = Callable[[Tensor, np.ndarray], Tensor]


def _loss_grad(model: Model, x: np.ndarray, y: np.ndarray, loss_fn: LossFn) -> np.ndarray:
    leaf = Tensor(x, requires_grad=True)
    loss_fn(model(leaf), y).backward()
    return leaf.grad if leaf.grad is not None else np.zeros_like(x)


def _clip(x: np.ndarray, clip: Optional[Tuple[float, float]]) -> np.ndarray:
    return x if clip is None else np.clip(x, clip[0], clip[1])


def _prepare(model: Model, x: Union[Tensor, np.ndarray]) -> Tuple[np.ndarray, Optional[bool]]:
    arr = np.asarray(x.data if isinstance(x, Tensor) else x, dtype=np.float64)
    was = None
    if isinstance(model, Module):
        was = model.training
        model.eval()
    return arr, was


def _restore(model: Model, was: Optional[bool]) -> None:
    if isinstance(model, Module) and was is not None:
        model.train(was)


def fgsm(
    model: Model,
    x: Union[Tensor, np.ndarray],
    y: np.ndarray,
    epsilon: float,
    loss_fn: LossFn = F.cross_entropy,
    clip: Optional[Tuple[float, float]] = None,
    targeted: bool = False,
) -> np.ndarray:
    """Um passo de tamanho ``epsilon`` na direção do sinal do gradiente da perda."""
    if epsilon < 0:
        raise ValueError("epsilon deve ser >= 0")
    arr, was = _prepare(model, x)
    try:
        g = _loss_grad(model, arr, np.asarray(y), loss_fn)
    finally:
        _restore(model, was)
    step = -epsilon * np.sign(g) if targeted else epsilon * np.sign(g)
    return _clip(arr + step, clip)


def _l2_norm(v: np.ndarray) -> np.ndarray:
    return np.sqrt((v.reshape(v.shape[0], -1) ** 2).sum(axis=1)).reshape(
        (-1,) + (1,) * (v.ndim - 1)
    )


def pgd(
    model: Model,
    x: Union[Tensor, np.ndarray],
    y: np.ndarray,
    epsilon: float,
    alpha: Optional[float] = None,
    steps: int = 10,
    norm: str = "linf",
    random_start: bool = True,
    loss_fn: LossFn = F.cross_entropy,
    clip: Optional[Tuple[float, float]] = None,
    targeted: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """PGD com ``steps`` passos de tamanho ``alpha`` (padrão 2.5·ε/steps)."""
    if norm not in ("linf", "l2"):
        raise ValueError("norm deve ser 'linf' ou 'l2'")
    if epsilon < 0 or steps < 1:
        raise ValueError("epsilon >= 0 e steps >= 1")
    a = alpha if alpha is not None else 2.5 * epsilon / steps
    g = rng if rng is not None else np.random.default_rng()
    arr, was = _prepare(model, x)
    labels = np.asarray(y)
    sign = -1.0 if targeted else 1.0
    try:
        delta = np.zeros_like(arr)
        if random_start and epsilon > 0:
            if norm == "linf":
                delta = g.uniform(-epsilon, epsilon, size=arr.shape)
            else:
                d = g.standard_normal(arr.shape)
                d /= _l2_norm(d) + 1e-12
                radius = epsilon * g.random((arr.shape[0],) + (1,) * (arr.ndim - 1))
                delta = d * radius
        delta = _clip(arr + delta, clip) - arr
        for _ in range(steps):
            grad = _loss_grad(model, arr + delta, labels, loss_fn)
            if norm == "linf":
                delta = np.clip(delta + sign * a * np.sign(grad), -epsilon, epsilon)
            else:
                delta = delta + sign * a * grad / (_l2_norm(grad) + 1e-12)
                factor = np.minimum(1.0, epsilon / (_l2_norm(delta) + 1e-12))
                delta = delta * factor
            delta = _clip(arr + delta, clip) - arr
    finally:
        _restore(model, was)
    return arr + delta


def adversarial_accuracy(
    model: Model,
    x: Union[Tensor, np.ndarray],
    y: np.ndarray,
    attack: str = "pgd",
    **kwargs: object,
) -> float:
    """Acurácia em exemplos atacados com ``"fgsm"`` ou ``"pgd"`` (kwargs vão ao ataque)."""
    if attack not in ("fgsm", "pgd"):
        raise ValueError("attack deve ser 'fgsm' ou 'pgd'")
    fn = fgsm if attack == "fgsm" else pgd
    x_adv = fn(model, x, y, **kwargs)  # type: ignore[arg-type]
    was = model.training if isinstance(model, Module) else None
    if isinstance(model, Module):
        model.eval()
    try:
        with no_grad():
            pred = np.argmax(model(Tensor(x_adv)).data, axis=1)
    finally:
        _restore(model, was)
    return float((pred == np.asarray(y)).mean())
