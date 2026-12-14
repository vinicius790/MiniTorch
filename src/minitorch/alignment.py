"""Perdas de alinhamento por preferência para LLMs (DPO, IPO, SimPO e ORPO)."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import numpy as np

from minitorch import functional as F
from minitorch.tensor import Tensor, _to_int_array

__all__ = [
    "sequence_log_probs",
    "dpo_loss",
    "ipo_loss",
    "simpo_loss",
    "orpo_loss",
]


def _check_positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} deve ser numérico")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} deve ser finito e > 0")
    return val


def sequence_log_probs(
    logits: Tensor,
    labels: Any,
    mask: Optional[Any] = None,
    average_log_prob: bool = False,
) -> Tensor:
    """Log-probabilidade somada ou média por sequência ``(B, T, V) -> (B,)``."""
    if not isinstance(logits, Tensor):
        logits = Tensor(logits)
    if logits.ndim != 3:
        raise ValueError(f"logits deve ter shape (B, T, V); recebeu {logits.shape}")
    bsz, seq_len, vocab = logits.shape
    raw_lbl = labels.data if isinstance(labels, Tensor) else np.asarray(labels)
    lbl = _to_int_array(raw_lbl, ValueError, "labels")
    if lbl.shape != (bsz, seq_len):
        raise ValueError(f"labels deve ter shape {(bsz, seq_len)}; recebeu {lbl.shape}")
    if np.any((lbl < 0) | (lbl >= vocab)):
        raise ValueError("labels contém índices fora do vocabulário")
    log_p = F.log_softmax(logits, axis=-1)
    token_log_p = log_p.gather(2, lbl[:, :, None]).squeeze(-1)
    if mask is None:
        m_arr = np.ones((bsz, seq_len), dtype=logits.data.dtype)
    else:
        m_raw = mask.data if isinstance(mask, Tensor) else np.asarray(mask)
        if m_raw.shape != (bsz, seq_len):
            raise ValueError(f"mask deve ter shape {(bsz, seq_len)}; recebeu {m_raw.shape}")
        m_arr = m_raw.astype(logits.data.dtype)
    m_t = Tensor(m_arr, dtype=logits.data.dtype)
    summed = (token_log_p * m_t).sum(axis=-1)
    if average_log_prob:
        counts = np.maximum(m_arr.sum(axis=-1), 1.0).astype(logits.data.dtype)
        return summed / Tensor(counts, dtype=logits.data.dtype)
    return summed


def dpo_loss(
    policy_chosen_logps: Tensor,
    policy_rejected_logps: Tensor,
    ref_chosen_logps: Tensor,
    ref_rejected_logps: Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Direct Preference Optimization: devolve ``(loss, chosen_rewards, rejected_rewards)``."""
    beta_v = _check_positive(beta, "beta")
    if isinstance(label_smoothing, bool) or not (0.0 <= float(label_smoothing) < 0.5):
        raise ValueError("label_smoothing deve estar em [0, 0.5)")
    eps = float(label_smoothing)
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps.detach() - ref_rejected_logps.detach()
    logits = (pi_logratios - ref_logratios) * beta_v
    if eps > 0.0:
        losses = -(1.0 - eps) * F.logsigmoid(logits) - eps * F.logsigmoid(-logits)
    else:
        losses = -F.logsigmoid(logits)
    chosen_rewards = ((policy_chosen_logps - ref_chosen_logps) * beta_v).detach()
    rejected_rewards = ((policy_rejected_logps - ref_rejected_logps) * beta_v).detach()
    return losses.mean(), chosen_rewards, rejected_rewards


def ipo_loss(
    policy_chosen_logps: Tensor,
    policy_rejected_logps: Tensor,
    ref_chosen_logps: Tensor,
    ref_rejected_logps: Tensor,
    tau: float = 0.1,
) -> Tensor:
    """Identity Preference Optimization (Azar et al.) com regularização quadrática."""
    tau_v = _check_positive(tau, "tau")
    diff = (policy_chosen_logps - policy_rejected_logps) - (
        ref_chosen_logps.detach() - ref_rejected_logps.detach()
    )
    err = diff - (1.0 / (2.0 * tau_v))
    return (err * err).mean()


def simpo_loss(
    policy_chosen_avg_logps: Tensor,
    policy_rejected_avg_logps: Tensor,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> Tensor:
    """Simple Preference Optimization sem modelo de referência (Meng et al.)."""
    beta_v = _check_positive(beta, "beta")
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma):
        raise ValueError("gamma deve ser numérico e finito")
    logits = (policy_chosen_avg_logps - policy_rejected_avg_logps) * beta_v - float(gamma)
    return (-F.logsigmoid(logits)).mean()


def orpo_loss(
    sft_loss: Tensor,
    policy_chosen_avg_logps: Tensor,
    policy_rejected_avg_logps: Tensor,
    lambd: float = 0.1,
    eps: float = 1e-7,
) -> Tensor:
    """Odds Ratio Preference Optimization (Hong et al.) combinando SFT e razão de chances."""
    lam = _check_positive(lambd, "lambd")
    eps_v = _check_positive(eps, "eps")
    c_clamped = policy_chosen_avg_logps.clamp(max=-eps_v)
    r_clamped = policy_rejected_avg_logps.clamp(max=-eps_v)
    log_odds_c = c_clamped - (1.0 - c_clamped.exp()).clamp(min=eps_v).log()
    log_odds_r = r_clamped - (1.0 - r_clamped.exp()).clamp(min=eps_v).log()
    or_penalty = (-F.logsigmoid(log_odds_c - log_odds_r)).mean()
    return sft_loss + or_penalty * lam
