"""Funções de perda (todas com ``reduction="mean"|"sum"|"none"``)."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from minitorch.functional._utils import (
    _check_reduction,
    _grad_scale,
    _int_targets,
    _reduce,
    _reduce_array,
)
from minitorch.functional.basic import cosine_similarity, pairwise_distance
from minitorch.tensor import Function, Tensor, _lift, _sigmoid, _wrap, where

__all__ = [
    "cross_entropy",
    "nll_loss",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "sigmoid_focal_loss",
    "mse_loss",
    "l1_loss",
    "smooth_l1_loss",
    "huber_loss",
    "kl_div",
    "gaussian_nll_loss",
    "poisson_nll_loss",
    "margin_ranking_loss",
    "hinge_embedding_loss",
    "cosine_embedding_loss",
    "triplet_margin_loss",
    "multi_margin_loss",
]

Target = Union[Tensor, np.ndarray, Sequence[float]]


# ---------------------------------------------------------- classificação
class CrossEntropy(Function):
    """log-softmax + NLL fundidos: estável e com backward ``p·S − qw``.

    ``q`` é o alvo efetivo (one-hot suavizado para rótulos, ou as próprias probabilidades);
    ``qw = w ⊙ q`` aplica os pesos por classe e zera as linhas com ``ignore_index``.
    """

    @classmethod
    def apply(cls, logits, targets, reduction, label_smoothing, weight, ignore_index):
        ctx = cls(logits, targets)
        x = logits.data
        if x.ndim != 2:
            raise ValueError(f"cross_entropy espera logits (N, C); recebeu shape={x.shape}")
        n, c = x.shape
        t = targets.data
        soft = t.ndim == 2
        if soft:
            if t.shape != x.shape:
                raise ValueError(
                    f"alvo com probabilidades deve ter shape {x.shape}; recebeu {t.shape}"
                )
            if not np.all(np.isfinite(t)) or (t < 0).any():
                raise ValueError("probabilidades-alvo devem ser finitas e não negativas")
            q = t.astype(x.dtype, copy=False)
            valid = np.ones(n, dtype=bool)
        else:
            if t.shape != (n,):
                raise ValueError(
                    f"targets deve ter shape ({n},) (rótulos) ou ({n}, {c}) (probabilidades); "
                    f"recebeu shape={t.shape}"
                )
            y = _int_targets(t)
            valid = y != ignore_index
            yv = y[valid]
            if yv.size and (yv.min() < 0 or yv.max() >= c):
                raise ValueError(f"targets fora do intervalo [0, {c})")
            q = np.zeros_like(x)
            q[np.nonzero(valid)[0], yv] = 1.0
        if label_smoothing:
            q = (1.0 - label_smoothing) * q + label_smoothing / c
        q = np.where(valid[:, None], q, 0.0).astype(x.dtype, copy=False)
        w = np.ones(c, dtype=x.dtype) if weight is None else weight
        qw = q * w
        shift = x - x.max(axis=1, keepdims=True)
        log_probs = shift - np.log(np.exp(shift).sum(axis=1, keepdims=True))
        per = -(qw * log_probs).sum(axis=1)
        denom = qw.sum(axis=1)
        total_w = float(denom.sum())
        ctx.save_for_backward(
            log_probs, qw, denom, total_w, reduction, soft, label_smoothing, valid, w, float(
                per.sum()
            )
        )
        if reduction == "none":
            out = per
        elif reduction == "sum":
            out = np.asarray(per.sum())
        else:  # média ponderada; NaN quando todas as amostras são ignoradas (como no PyTorch)
            out = np.asarray(per.sum() / total_w if total_w > 0 else np.nan, dtype=x.dtype)
        return _wrap(out, ctx, (logits, targets))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        log_probs, qw, denom, total_w, reduction, soft, eps, valid, w, loss_total = self.saved
        g_logits = np.exp(log_probs) * denom[:, None] - qw
        if reduction == "mean":
            scale = grad / total_w if total_w > 0 else grad * 0.0
        elif reduction == "sum":
            scale = grad
        else:
            scale = grad[:, None]
        g_targets = None
        if soft and self.needs_input_grad[1]:
            # dL_i/dq_ic = −w_c·log p_ic, e dq/dt = (1−ε)
            base = (1.0 - eps) * valid[:, None] * (-(w * log_probs))
            if reduction == "mean":
                # na média, D = Σ w·q também depende de t: d(L/D)/dt = (dL/dt)/D − (L/D²)·dD/dt
                if total_w > 0:
                    g_targets = (
                        base / total_w - (1.0 - eps) * valid[:, None] * w * (
                            loss_total / total_w**2
                        )
                    ) * grad
                else:
                    g_targets = base * 0.0
            else:
                g_targets = base * scale
        return g_logits * scale, g_targets

def cross_entropy(
    logits: Tensor,
    targets: Union[Tensor, np.ndarray, Sequence[int]],
    reduction: str = "mean",
    label_smoothing: float = 0.0,
    weight: Optional[Union[Tensor, np.ndarray, Sequence[float]]] = None,
    ignore_index: int = -100,
) -> Tensor:
    """Cross-entropy entre ``logits`` (N, C) e o alvo, que pode ser:

    * rótulos inteiros de shape ``(N,)`` em ``[0, C)`` (``ignore_index`` é ignorado); ou
    * probabilidades (*soft labels*) de shape ``(N, C)``, não negativas.

    ``label_smoothing`` ε troca o alvo q por (1-ε)·q + ε/C. ``weight`` (shape ``(C,)``, >= 0)
    pondera cada classe; ``reduction='mean'`` divide pela soma dos pesos das amostras válidas.
    """
    _check_reduction(reduction)
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError(f"label_smoothing deve estar em [0, 1); recebeu {label_smoothing}")
    if not isinstance(targets, Tensor):
        targets = Tensor(targets)
    w = None
    if weight is not None:
        w = np.asarray(weight.data if isinstance(weight, Tensor) else weight, dtype=np.float64)
        if w.shape != (logits.shape[-1],) or (w < 0).any():
            raise ValueError("weight deve ter shape (C,) com valores >= 0")
        w = w.astype(logits.data.dtype)
    return CrossEntropy.apply(
        logits, targets, reduction, float(label_smoothing), w, int(ignore_index)
    )


def nll_loss(
    log_probs: Tensor, targets: Union[Tensor, np.ndarray, Sequence[int]], reduction: str = "mean"
) -> Tensor:
    """Negative log-likelihood sobre log-probabilidades (N, C) (ex.: saída de log_softmax)."""
    y = _int_targets(targets)
    if log_probs.ndim != 2 or y.shape != (log_probs.shape[0],):
        raise ValueError(
            f"nll_loss espera log_probs (N, C) e targets (N,); recebeu {log_probs.shape} e {y.shape}"
        )
    if y.size and (y.min() < 0 or y.max() >= log_probs.shape[1]):
        raise ValueError(f"targets fora do intervalo [0, {log_probs.shape[1]})")
    picked = log_probs[np.arange(y.shape[0]), y]
    return _reduce(-picked, reduction)


class BinaryCrossEntropy(Function):
    @classmethod
    def apply(cls, p: Tensor, t: Tensor, reduction: str) -> Tensor:
        ctx = cls(p, t)
        pd, td = p.data, t.data
        with np.errstate(divide="ignore"):
            # como no PyTorch, log é limitado a >= -100 (evita inf em p = 0 ou 1)
            log_p = np.maximum(np.log(pd), -100.0)
            log_1mp = np.maximum(np.log1p(-pd), -100.0)
        per = -(td * log_p + (1.0 - td) * log_1mp)
        ctx.save_for_backward(pd, td, log_p, log_1mp, reduction, per.size)
        return _wrap(_reduce_array(per, reduction), ctx, (p, t))

    def backward(self, grad: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        pd, td, log_p, log_1mp, reduction, n = self.saved
        g = _grad_scale(grad, reduction, n)
        gp = gt = None
        if self.needs_input_grad[0]:
            gp = g * (pd - td) / np.maximum(pd * (1.0 - pd), 1e-12)
        if self.needs_input_grad[1]:
            gt = g * (log_1mp - log_p)
        return gp, gt


def binary_cross_entropy(probs: Tensor, targets: Target, reduction: str = "mean") -> Tensor:
    """BCE sobre probabilidades em [0, 1] (prefira ``binary_cross_entropy_with_logits``)."""
    _check_reduction(reduction)
    t = _lift(targets, probs)
    if t.shape != probs.shape:
        raise ValueError(f"shapes diferentes: probs {probs.shape} vs targets {t.shape}")
    if probs.data.size and (probs.data.min() < 0 or probs.data.max() > 1):
        raise ValueError("binary_cross_entropy espera probabilidades em [0, 1]")
    return BinaryCrossEntropy.apply(probs, t, reduction)


class BCEWithLogits(Function):
    @classmethod
    def apply(cls, x: Tensor, t: Tensor, reduction: str, pos_weight: np.ndarray) -> Tensor:
        ctx = cls(x, t)
        xd, td = x.data, t.data
        sp_pos = np.logaddexp(0.0, xd)  # softplus(x)  = -log(1 - σ(x))
        sp_neg = np.logaddexp(0.0, -xd)  # softplus(-x) = -log σ(x)
        per = pos_weight * td * sp_neg + (1.0 - td) * sp_pos
        ctx.save_for_backward(xd, td, sp_pos, sp_neg, pos_weight, reduction, per.size)
        return _wrap(_reduce_array(per, reduction), ctx, (x, t))

    def backward(self, grad: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        xd, td, sp_pos, sp_neg, w, reduction, n = self.saved
        g = _grad_scale(grad, reduction, n)
        gx = gt = None
        if self.needs_input_grad[0]:
            s = _sigmoid(xd)
            gx = g * ((1.0 - td) * s - w * td * (1.0 - s))
        if self.needs_input_grad[1]:
            gt = g * (w * sp_neg - sp_pos)
        return gx, gt


def binary_cross_entropy_with_logits(
    logits: Tensor,
    targets: Target,
    reduction: str = "mean",
    pos_weight: Optional[Union[float, np.ndarray, Tensor]] = None,
) -> Tensor:
    """BCE sobre logits (sigmoide embutida, estável). ``pos_weight`` pesa os positivos."""
    _check_reduction(reduction)
    t = _lift(targets, logits)
    if t.shape != logits.shape:
        raise ValueError(f"shapes diferentes: logits {logits.shape} vs targets {t.shape}")
    if pos_weight is None:
        w = np.ones((), dtype=logits.data.dtype)
    else:
        w = np.asarray(pos_weight.data if isinstance(pos_weight, Tensor) else pos_weight)
        w = w.astype(logits.data.dtype)
    return BCEWithLogits.apply(logits, t, reduction, w)


def sigmoid_focal_loss(
    logits: Tensor,
    targets: Target,
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> Tensor:
    """Focal loss (Lin et al., 2017): BCE · (1 - p_t)^γ, com peso α para positivos
    (``alpha < 0`` desliga). Foca o treino nos exemplos difíceis."""
    t = _lift(targets, logits)
    ce = binary_cross_entropy_with_logits(logits, t, reduction="none")
    p = logits.sigmoid()
    p_t = p * t + (1.0 - p) * (1.0 - t)
    loss = ce * (1.0 - p_t) ** gamma
    if alpha >= 0:
        loss = loss * (t * alpha + (1.0 - t) * (1.0 - alpha))
    return _reduce(loss, reduction)


# --------------------------------------------------------------- regressão
def mse_loss(pred: Tensor, target: Target, reduction: str = "mean") -> Tensor:
    """Erro quadrático médio: mean((pred - target)²)."""
    diff = pred - _lift(target, pred)
    return _reduce(diff * diff, reduction)


def l1_loss(pred: Tensor, target: Target, reduction: str = "mean") -> Tensor:
    """Erro absoluto médio: mean(|pred - target|)."""
    return _reduce((pred - _lift(target, pred)).abs(), reduction)


def smooth_l1_loss(
    pred: Tensor, target: Target, reduction: str = "mean", beta: float = 1.0
) -> Tensor:
    """0.5·d²/β se |d| < β, senão |d| - 0.5·β (β = 0 vira L1)."""
    if beta < 0:
        raise ValueError(f"beta deve ser >= 0; recebeu {beta}")
    d = pred - _lift(target, pred)
    ad = d.abs()
    if beta == 0:
        return _reduce(ad, reduction)
    return _reduce(where(ad.data < beta, 0.5 * d * d / beta, ad - 0.5 * beta), reduction)


def huber_loss(pred: Tensor, target: Target, reduction: str = "mean", delta: float = 1.0) -> Tensor:
    """0.5·d² se |d| < δ, senão δ·(|d| - 0.5·δ)."""
    if delta <= 0:
        raise ValueError(f"delta deve ser > 0; recebeu {delta}")
    d = pred - _lift(target, pred)
    ad = d.abs()
    return _reduce(where(ad.data < delta, 0.5 * d * d, delta * (ad - 0.5 * delta)), reduction)


def gaussian_nll_loss(
    pred: Tensor,
    target: Target,
    var: Union[Tensor, float, np.ndarray],
    full: bool = False,
    eps: float = 1e-6,
    reduction: str = "mean",
) -> Tensor:
    """NLL gaussiana: 0.5·(log σ² + (pred - y)²/σ²) [+ 0.5·log 2π], com σ² >= eps.
    Útil para redes que preveem a própria incerteza (``var`` pode ter gradiente)."""
    v = _lift(var, pred)
    if (v.data < 0).any():
        raise ValueError("gaussian_nll_loss: var não pode ser negativa")
    v = v.clamp(min=eps)
    d = pred - _lift(target, pred)
    loss = 0.5 * (v.log() + d * d / v)
    if full:
        loss = loss + 0.5 * math.log(2 * math.pi)
    return _reduce(loss, reduction)


def poisson_nll_loss(
    pred: Tensor, target: Target, log_input: bool = True, eps: float = 1e-8, reduction: str = "mean"
) -> Tensor:
    """NLL de Poisson: exp(pred) - y·pred (``log_input=True``) ou pred - y·log(pred + eps)."""
    t = _lift(target, pred)
    loss = pred.exp() - t * pred if log_input else pred - t * (pred + eps).log()
    return _reduce(loss, reduction)


def kl_div(log_input: Tensor, target: Target, reduction: str = "batchmean") -> Tensor:
    """KL(target ‖ input) com ``log_input`` em log-probabilidades e ``target`` em
    probabilidades (como ``torch.nn.functional.kl_div``). ``batchmean`` divide por N."""
    t = _lift(target, log_input)
    # t·log t entra no grafo (o gradiente em relação ao alvo também é correto);
    # onde t = 0 o termo vale 0 e o ramo de log usa 1 para não produzir NaN.
    pos = t.data > 0
    safe = where(pos, t, 1.0)
    per = where(pos, t * safe.log(), 0.0) - t * log_input
    if reduction == "batchmean":
        return per.sum() / log_input.shape[0]
    return _reduce(per, reduction)


# ---------------------------------------------------- ranking / métricas
def _sign_target(y: Target, like: Tensor) -> Tensor:
    t = _lift(y, like)
    if not np.isin(t.data, (-1.0, 1.0)).all():
        raise ValueError("o alvo deve conter apenas 1 ou -1")
    return t


def margin_ranking_loss(
    x1: Tensor, x2: Tensor, target: Target, margin: float = 0.0, reduction: str = "mean"
) -> Tensor:
    """max(0, -y·(x1 - x2) + margin), com y ∈ {1, -1} indicando quem deve ser maior."""
    y = _sign_target(target, x1)
    return _reduce((-y * (x1 - x2) + margin).relu(), reduction)


def hinge_embedding_loss(
    x: Tensor, target: Target, margin: float = 1.0, reduction: str = "mean"
) -> Tensor:
    """x se y = 1; max(0, margin - x) se y = -1 (x costuma ser uma distância)."""
    y = _sign_target(target, x)
    return _reduce(where(y.data == 1, x, (margin - x).relu()), reduction)


def cosine_embedding_loss(
    x1: Tensor, x2: Tensor, target: Target, margin: float = 0.0, reduction: str = "mean"
) -> Tensor:
    """1 - cos(x1, x2) se y = 1; max(0, cos(x1, x2) - margin) se y = -1."""
    y = _sign_target(target, x1)
    cos = cosine_similarity(x1, x2, axis=-1)
    return _reduce(where(y.data == 1, 1.0 - cos, (cos - margin).relu()), reduction)


def triplet_margin_loss(
    anchor: Tensor,
    positive: Tensor,
    negative: Tensor,
    margin: float = 1.0,
    p: float = 2.0,
    eps: float = 1e-6,
    reduction: str = "mean",
) -> Tensor:
    """max(d(a, p) - d(a, n) + margin, 0): aproxima a âncora do positivo e afasta do negativo."""
    d_pos = pairwise_distance(anchor, positive, p, eps)
    d_neg = pairwise_distance(anchor, negative, p, eps)
    return _reduce((d_pos - d_neg + margin).relu(), reduction)


def multi_margin_loss(
    logits: Tensor,
    targets: Union[Tensor, np.ndarray, Sequence[int]],
    p: int = 1,
    margin: float = 1.0,
    reduction: str = "mean",
) -> Tensor:
    """Hinge multiclasse (SVM): Σ_{j≠y} max(0, margin - x_y + x_j)^p / C."""
    if p not in (1, 2):
        raise ValueError(f"p deve ser 1 ou 2; recebeu {p}")
    y = _int_targets(targets)
    n, c = logits.shape
    if y.shape != (n,) or (y.size and (y.min() < 0 or y.max() >= c)):
        raise ValueError("targets deve ter shape (N,) com valores em [0, C)")
    x_y = logits.gather(1, y[:, None])
    hinge = (logits - x_y + margin).relu()
    if p == 2:
        hinge = hinge * hinge
    not_target = np.ones((n, c), dtype=bool)
    not_target[np.arange(n), y] = False
    per = where(not_target, hinge, 0.0).sum(axis=1) / c
    return _reduce(per, reduction)
