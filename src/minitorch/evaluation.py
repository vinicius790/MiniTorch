"""Métricas de avaliação: ranking, calibração, deriva de dados e justiça."""

from __future__ import annotations

import numpy as np

__all__ = [
    "ndcg_score",
    "mean_reciprocal_rank",
    "brier_score",
    "psi_score",
    "wasserstein_1d",
    "demographic_parity_difference",
    "equalized_odds_difference",
]


def _arr(x) -> np.ndarray:
    """Converte lista, ndarray ou Tensor (via ``.data``) em ndarray float."""
    if hasattr(x, "data") and not isinstance(x, np.ndarray):
        x = x.data
    return np.asarray(x, dtype=float)


def _rank_inputs(y_true, y_score):
    """Valida e converte entradas de ranking para matrizes 2D."""
    t, s = _arr(y_true), _arr(y_score)
    if t.shape != s.shape or t.ndim not in (1, 2):
        raise ValueError("y_true e y_score devem ter a mesma forma 1D ou 2D")
    if t.ndim == 1:
        t, s = t[None, :], s[None, :]
    if t.shape[1] == 0:
        raise ValueError("entrada vazia")
    return t, s


def ndcg_score(y_true, y_score, k=None) -> float:
    """Calcula o NDCG@k médio; retorna 0.0 se todas as relevâncias forem zero."""
    if k is not None and k < 1:
        raise ValueError("k deve ser >= 1")
    t, s = _rank_inputs(y_true, y_score)
    kk = t.shape[1] if k is None else min(int(k), t.shape[1])
    disc = 1.0 / np.log2(np.arange(2, kk + 2))
    vals = []
    for ti, si in zip(t, s):
        order = np.argsort(-si, kind="stable")[:kk]
        dcg = float(np.sum(ti[order] * disc))
        idcg = float(np.sum(np.sort(ti)[::-1][:kk] * disc))
        vals.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(vals))


def mean_reciprocal_rank(y_true, y_score) -> float:
    """Calcula o MRR: média de 1/posição do primeiro item relevante (>0)."""
    t, s = _rank_inputs(y_true, y_score)
    out = []
    for ti, si in zip(t, s):
        order = np.argsort(-si, kind="stable")
        hits = np.nonzero(ti[order] > 0)[0]
        out.append(1.0 / (hits[0] + 1) if hits.size else 0.0)
    return float(np.mean(out))


def brier_score(probs, targets) -> float:
    """Calcula o Brier score, binário (1D) ou multiclasse (2D, alvos inteiros ou one-hot)."""
    p, t = _arr(probs), _arr(targets)
    if p.ndim == 1:
        if t.shape != p.shape:
            raise ValueError("probs e targets devem ter a mesma forma")
        return float(np.mean((p - t) ** 2))
    if p.ndim != 2:
        raise ValueError("probs deve ser 1D ou 2D")
    if t.ndim == 1:
        if t.shape[0] != p.shape[0]:
            raise ValueError("número de amostras incompatível")
        idx = t.astype(int)
        if idx.size and (idx.min() < 0 or idx.max() >= p.shape[1]):
            raise ValueError("classe fora do intervalo")
        oh = np.zeros_like(p)
        oh[np.arange(p.shape[0]), idx] = 1.0
        t = oh
    elif t.shape != p.shape:
        raise ValueError("probs e targets devem ter a mesma forma")
    return float(np.mean(np.sum((p - t) ** 2, axis=1)))


def psi_score(reference, current, bins: int = 10, eps: float = 1e-6) -> float:
    """Calcula o Population Stability Index com bins por quantis da referência."""
    r, c = _arr(reference).ravel(), _arr(current).ravel()
    if r.size == 0 or c.size == 0 or bins < 1:
        raise ValueError("amostras vazias ou bins inválido")
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
    edges[0], edges[-1] = -np.inf, np.inf
    pr = np.histogram(r, edges)[0] / r.size
    pc = np.histogram(c, edges)[0] / c.size
    pr, pc = np.maximum(pr, eps), np.maximum(pc, eps)
    return float(np.sum((pc - pr) * np.log(pc / pr)))


def wasserstein_1d(u, v) -> float:
    """Calcula a distância de Wasserstein-1 exata entre duas amostras 1D."""
    a, b = np.sort(_arr(u).ravel()), np.sort(_arr(v).ravel())
    if a.size == 0 or b.size == 0:
        raise ValueError("amostras vazias")
    grid = np.union1d(np.arange(a.size + 1) / a.size, np.arange(b.size + 1) / b.size)
    mid = (grid[:-1] + grid[1:]) / 2
    qa = a[np.minimum((mid * a.size).astype(int), a.size - 1)]
    qb = b[np.minimum((mid * b.size).astype(int), b.size - 1)]
    return float(np.sum(np.abs(qa - qb) * np.diff(grid)))


def _group_args(*arrays):
    """Valida que todos os vetores são 1D, não vazios e de mesmo tamanho."""
    arrs = [np.asarray(_arr(a)).ravel() if _arr(a).ndim <= 1 else None for a in arrays]
    if any(a is None for a in arrs) or len({a.size for a in arrs}) != 1 or arrs[0].size == 0:
        raise ValueError("vetores devem ser 1D, não vazios e de mesmo tamanho")
    return arrs


def demographic_parity_difference(y_pred, sensitive) -> float:
    """Diferença máxima entre taxas de predição positiva dos grupos."""
    p, s = _group_args(y_pred, sensitive)
    rates = [np.mean(p[s == g] > 0) for g in np.unique(s)]
    return float(max(rates) - min(rates))


def equalized_odds_difference(y_true, y_pred, sensitive) -> float:
    """Maior diferença entre grupos em TPR ou FPR (grupos sem a classe são ignorados)."""
    t, p, s = _group_args(y_true, y_pred, sensitive)
    worst = 0.0
    for label in (1, 0):
        rates = []
        for g in np.unique(s):
            m = (s == g) & ((t > 0) == bool(label))
            if m.any():
                rates.append(np.mean(p[m] > 0))
        if len(rates) > 1:
            worst = max(worst, max(rates) - min(rates))
    return float(worst)
