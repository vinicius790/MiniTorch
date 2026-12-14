"""Atenção por produto escalar (núcleo da MultiheadAttention e do Transformer)."""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import numpy as np

from minitorch.functional.basic import dropout
from minitorch.tensor import Tensor

__all__ = ["scaled_dot_product_attention"]


def _attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    allowed: Optional[np.ndarray] = None,
    additive: Optional[np.ndarray] = None,
    is_causal: bool = False,
    dropout_p: float = 0.0,
    training: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[Tensor, Tensor]:
    """Núcleo da atenção: devolve (saída, pesos). ``allowed`` (bool, True = pode
    atender) e ``additive`` (float, somado aos scores) são broadcastáveis a (..., L, S)."""
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError(f"atenção: shapes incompatíveis q={q.shape}, k={k.shape}, v={v.shape}")
    scores = (q @ k.swapaxes(-1, -2)) / math.sqrt(q.shape[-1])
    length, src_len = scores.shape[-2], scores.shape[-1]
    mask = None if allowed is None else np.asarray(allowed, dtype=bool)
    if is_causal:
        causal = np.tril(np.ones((length, src_len), dtype=bool))
        mask = causal if mask is None else (mask & causal)
    # linha sem nenhuma chave permitida daria softmax de -inf (NaN silencioso): falha com a causa
    blocked = np.zeros(scores.shape[:-1], dtype=bool)
    if mask is not None:
        blocked |= ~np.broadcast_to(mask, scores.shape).any(axis=-1)
    if additive is not None:
        blocked |= np.all(np.isneginf(np.broadcast_to(additive, scores.shape)), axis=-1)
    if blocked.any():
        amostras, consultas = np.nonzero(blocked)
        raise ValueError(
            "atenção sem chave permitida para algumas consultas (máscara bloqueia tudo): "
            f"índice(s) {sorted(set(amostras.tolist()))[:5]}, "
            f"consulta(s) {sorted(set(consultas.tolist()))[:5]}"
        )
    if additive is not None:
        scores = scores + Tensor(additive, dtype=scores.data.dtype)
    if mask is not None:
        scores = scores.masked_fill(~mask, -np.inf)
    attn = scores.softmax(axis=-1)
    if dropout_p > 0.0 and training:
        attn = dropout(attn, dropout_p, True, rng)
    return attn @ v, attn


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask: Optional[Union[Tensor, np.ndarray]] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    training: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Tensor:
    """softmax(Q·Kᵀ/√d + máscara)·V, com shapes (..., L, d), (..., S, d), (..., S, dv).

    ``attn_mask`` booleana: **True = participa** da atenção (como em
    ``torch.nn.functional.scaled_dot_product_attention``); float: somada aos
    scores. ``is_causal`` impede cada posição de olhar para o futuro.
    Uma consulta sem nenhuma chave permitida levanta ``ValueError`` (em vez de NaN silencioso).
    """
    allowed = additive = None
    if attn_mask is not None:
        m = attn_mask.data if isinstance(attn_mask, Tensor) else np.asarray(attn_mask)
        if m.dtype == bool:
            allowed = m
        else:
            additive = m
    out, _ = _attention(query, key, value, allowed, additive, is_causal, dropout_p, training, rng)
    return out
