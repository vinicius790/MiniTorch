"""Métricas de avaliação sobre Tensors ou arrays.

Classificação (acurácia, top-k, matriz de confusão, precisão/revocação/F1,
acurácia balanceada, MCC, kappa de Cohen, log-loss, relatório), ranking binário
(curva ROC/AUC, curva PR e precisão média), calibração (ECE), regressão (MSE,
MAE, MAPE, R², variância explicada) e sequências (perplexidade, BLEU, distância
de edição).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from minitorch.tensor import Tensor, _to_int_array

__all__ = [
    "accuracy",
    "top_k_accuracy",
    "confusion_matrix",
    "precision_recall_f1",
    "mean_squared_error",
    "mean_absolute_error",
    "r2_score",
    "balanced_accuracy",
    "matthews_corrcoef",
    "cohen_kappa",
    "log_loss",
    "classification_report",
    "roc_curve",
    "roc_auc_score",
    "precision_recall_curve",
    "average_precision_score",
    "expected_calibration_error",
    "mean_absolute_percentage_error",
    "explained_variance",
    "perplexity",
    "edit_distance",
    "bleu_score",
]

ArrayOrTensor = Union[Tensor, np.ndarray, Any]


def _np(x: ArrayOrTensor) -> np.ndarray:
    return x.data if isinstance(x, Tensor) else np.asarray(x)


def _labels(output: ArrayOrTensor) -> np.ndarray:
    """Logits/probabilidades (N, C) → argmax; rótulos (N,) → int64."""
    arr = _np(output)
    return arr.argmax(axis=1) if arr.ndim == 2 else _to_int_array(arr)


def _check_same_len(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"tamanhos diferentes: {a.shape[0]} vs {b.shape[0]}")


def accuracy(output: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """Fração de acertos; ``output`` pode ser logits (N, C) ou rótulos (N,)."""
    pred, y = _labels(output), _to_int_array(_np(target))
    _check_same_len(pred, y)
    return float((pred == y).mean()) if y.size else 0.0


def top_k_accuracy(logits: ArrayOrTensor, target: ArrayOrTensor, k: int = 5) -> float:
    """Fração de amostras cujo rótulo está entre os ``k`` maiores logits."""
    arr, y = _np(logits), _to_int_array(_np(target))
    if arr.ndim != 2:
        raise ValueError("top_k_accuracy espera logits (N, C)")
    if k < 1:
        raise ValueError(f"k deve ser >= 1; recebeu {k}")
    _check_same_len(arr, y)
    k = min(k, arr.shape[1])
    topk = np.argpartition(-arr, k - 1, axis=1)[:, :k]
    return float((topk == y[:, None]).any(axis=1).mean()) if y.size else 0.0


def confusion_matrix(
    output: ArrayOrTensor, target: ArrayOrTensor, num_classes: Optional[int] = None
) -> np.ndarray:
    """Matriz (C, C): linhas = classe verdadeira, colunas = classe prevista."""
    pred, y = _labels(output), _to_int_array(_np(target))
    _check_same_len(pred, y)
    c = num_classes or int(max(pred.max(initial=-1), y.max(initial=-1)) + 1)
    cm = np.zeros((c, c), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    return cm


def precision_recall_f1(
    output: ArrayOrTensor,
    target: ArrayOrTensor,
    num_classes: Optional[int] = None,
    average: str = "macro",
) -> Dict[str, Any]:
    """Precisão, revocação e F1 (``average``: 'macro', 'micro' ou 'none')."""
    if average not in ("macro", "micro", "none"):
        raise ValueError(f"average deve ser 'macro', 'micro' ou 'none'; recebeu {average!r}")
    cm = confusion_matrix(output, target, num_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    if average == "micro":
        p = tp.sum() / max(tp.sum() + fp.sum(), 1)
        r = tp.sum() / max(tp.sum() + fn.sum(), 1)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": float(p), "recall": float(r), "f1": float(f1)}
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        r = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    if average == "none":
        return {"precision": p, "recall": r, "f1": f1}
    return {"precision": float(p.mean()), "recall": float(r.mean()), "f1": float(f1.mean())}


def mean_squared_error(pred: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """Erro quadrático médio."""
    a, b = _np(pred).astype(np.float64), _np(target).astype(np.float64)
    return float(np.mean((a - b) ** 2))


def mean_absolute_error(pred: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """Erro absoluto médio."""
    a, b = _np(pred).astype(np.float64), _np(target).astype(np.float64)
    return float(np.mean(np.abs(a - b)))


def r2_score(pred: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """Coeficiente de determinação R² = 1 - SS_res / SS_tot."""
    a, b = _np(pred).astype(np.float64), _np(target).astype(np.float64)
    ss_res = float(np.sum((b - a) ** 2))
    ss_tot = float(np.sum((b - b.mean()) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


# ======================================================== classificação (extra)
def balanced_accuracy(
    output: ArrayOrTensor, target: ArrayOrTensor, num_classes: Optional[int] = None
) -> float:
    """Média das revocações por classe (robusta a classes desbalanceadas)."""
    cm = confusion_matrix(output, target, num_classes)
    support = cm.sum(axis=1)
    present = support > 0
    return float((np.diag(cm)[present] / support[present]).mean()) if present.any() else 0.0


def matthews_corrcoef(
    output: ArrayOrTensor, target: ArrayOrTensor, num_classes: Optional[int] = None
) -> float:
    """Coeficiente de correlação de Matthews (multiclasse, Gorodkin 2004): de -1 a 1."""
    cm = confusion_matrix(output, target, num_classes).astype(np.float64)
    t, p = cm.sum(axis=1), cm.sum(axis=0)
    c, s = np.trace(cm), cm.sum()
    denom = math.sqrt(max(s * s - (p * p).sum(), 0.0)) * math.sqrt(max(s * s - (t * t).sum(), 0.0))
    return float((c * s - (t * p).sum()) / denom) if denom else 0.0


def cohen_kappa(
    output: ArrayOrTensor, target: ArrayOrTensor, num_classes: Optional[int] = None
) -> float:
    """Concordância além do acaso: κ = (p_o − p_e) / (1 − p_e)."""
    cm = confusion_matrix(output, target, num_classes).astype(np.float64)
    n = cm.sum()
    if n == 0:
        return 0.0
    po = np.trace(cm) / n
    pe = float((cm.sum(axis=0) * cm.sum(axis=1)).sum()) / (n * n)
    return float((po - pe) / (1.0 - pe)) if pe != 1.0 else 1.0


def log_loss(probs: ArrayOrTensor, target: ArrayOrTensor, eps: float = 1e-15) -> float:
    """Entropia cruzada média de probabilidades (N, C) — ou (N,) de P(classe 1)."""
    p = _np(probs).astype(np.float64)
    y = _to_int_array(_np(target))
    if p.ndim == 1:
        p = np.stack([1.0 - p, p], axis=1)
    _check_same_len(p, y)
    p = np.clip(p, eps, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def classification_report(
    output: ArrayOrTensor,
    target: ArrayOrTensor,
    class_names: Optional[Sequence[str]] = None,
    num_classes: Optional[int] = None,
    digits: int = 3,
) -> str:
    """Tabela de texto com precisão, revocação, F1 e suporte por classe + médias."""
    cm = confusion_matrix(output, target, num_classes)
    k = cm.shape[0]
    names = list(class_names) if class_names is not None else [str(i) for i in range(k)]
    if len(names) != k:
        raise ValueError(f"class_names tem {len(names)} nomes para {k} classes")
    per = precision_recall_f1(output, target, k, average="none")
    support = cm.sum(axis=1)
    w = max(len("weighted avg"), *(len(n) for n in names))
    lines = [f"{'':<{w}} {'precisão':>9} {'revocação':>9} {'f1':>9} {'suporte':>8}"]
    for i, name in enumerate(names):
        lines.append(
            f"{name:<{w}} {per['precision'][i]:>9.{digits}f} {per['recall'][i]:>9.{digits}f} "
            f"{per['f1'][i]:>9.{digits}f} {support[i]:>8d}"
        )
    total = int(support.sum())
    acc = float(np.trace(cm) / total) if total else 0.0
    lines.append("")
    lines.append(f"{'acurácia':<{w}} {'':>9} {'':>9} {acc:>9.{digits}f} {total:>8d}")
    for label, wts in (("macro avg", np.ones(k)), ("weighted avg", support.astype(np.float64))):
        norm = wts.sum() or 1.0
        vals = [float((per[m] * wts).sum() / norm) for m in ("precision", "recall", "f1")]
        lines.append(
            f"{label:<{w}} {vals[0]:>9.{digits}f} {vals[1]:>9.{digits}f} "
            f"{vals[2]:>9.{digits}f} {total:>8d}"
        )
    return "\n".join(lines)


# ============================================================ ranking binário
def _binary(scores: ArrayOrTensor, target: ArrayOrTensor) -> Tuple[np.ndarray, np.ndarray]:
    s = _np(scores).astype(np.float64).reshape(-1)
    y = _to_int_array(_np(target)).reshape(-1)
    _check_same_len(s, y)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("rótulos binários devem ser 0 ou 1")
    return s, y


def _sorted_counts(s: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    distinct = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]  # último índice de cada limiar
    tps = np.cumsum(y)[distinct]
    return s[distinct], tps.astype(np.float64), (distinct + 1 - tps).astype(np.float64)


def roc_curve(
    scores: ArrayOrTensor, target: ArrayOrTensor
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(fpr, tpr, limiares)`` para cada limiar distinto (decrescente), a partir de (0, 0)."""
    s, y = _binary(scores, target)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos == 0 or neg == 0:
        raise ValueError("roc_curve exige exemplos das duas classes")
    thr, tps, fps = _sorted_counts(s, y)
    return np.r_[0.0, fps / neg], np.r_[0.0, tps / pos], np.r_[np.inf, thr]


def roc_auc_score(scores: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """Área sob a curva ROC = P(score de um positivo > score de um negativo), com
    empates valendo 1/2 (estatística U de Mann-Whitney, via postos médios)."""
    s, y = _binary(scores, target)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos == 0 or neg == 0:
        raise ValueError("roc_auc_score exige exemplos das duas classes")
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def precision_recall_curve(
    scores: ArrayOrTensor, target: ArrayOrTensor
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(precisão, revocação, limiares)`` com limiares decrescentes."""
    s, y = _binary(scores, target)
    if y.sum() == 0:
        raise ValueError("precision_recall_curve exige ao menos um positivo")
    thr, tps, fps = _sorted_counts(s, y)
    return tps / (tps + fps), tps / y.sum(), thr


def average_precision_score(scores: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """AP = Σ (R_n − R_{n−1})·P_n (área sob a curva PR, sem interpolação)."""
    precision, recall, _ = precision_recall_curve(scores, target)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def expected_calibration_error(
    probs: ArrayOrTensor, target: ArrayOrTensor, n_bins: int = 10
) -> float:
    """ECE (Guo et al., 2017): média ponderada de |acurácia − confiança| por faixa de
    confiança. ``probs`` (N, C) ou (N,) com P(classe 1)."""
    p = _np(probs).astype(np.float64)
    y = _to_int_array(_np(target))
    if p.ndim == 1:
        p = np.stack([1.0 - p, p], axis=1)
    _check_same_len(p, y)
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


# ========================================================== regressão (extra)
def mean_absolute_percentage_error(
    pred: ArrayOrTensor, target: ArrayOrTensor, eps: float = 1e-12
) -> float:
    """Erro percentual absoluto médio (fração, não %)."""
    a, b = _np(pred).astype(np.float64), _np(target).astype(np.float64)
    return float(np.mean(np.abs(a - b) / np.maximum(np.abs(b), eps)))


def explained_variance(pred: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """1 − Var(y − ŷ)/Var(y) (ignora viés constante, ao contrário do R²)."""
    a, b = _np(pred).astype(np.float64), _np(target).astype(np.float64)
    var_y = float(np.var(b))
    if var_y == 0.0:
        return 1.0 if float(np.var(b - a)) == 0.0 else 0.0
    return 1.0 - float(np.var(b - a)) / var_y


# ================================================================ sequências
def perplexity(logits: ArrayOrTensor, target: ArrayOrTensor) -> float:
    """exp(cross-entropy média) de logits (..., V) contra índices (...)."""
    z = _np(logits).astype(np.float64)
    y = _to_int_array(_np(target))
    z = z.reshape(-1, z.shape[-1])
    y = y.reshape(-1)
    _check_same_len(z, y)
    m = z.max(axis=1, keepdims=True)
    logp = z - m - np.log(np.exp(z - m).sum(axis=1, keepdims=True))
    return float(np.exp(-logp[np.arange(len(y)), y].mean()))


def edit_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Distância de Levenshtein (inserção, remoção e substituição custam 1)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def _ngrams(tokens: Sequence[Any], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def bleu_score(
    candidates: Sequence[Sequence[Any]],
    references: Sequence[Sequence[Sequence[Any]]],
    max_n: int = 4,
    smooth: bool = False,
) -> float:
    """BLEU de corpus (Papineni et al., 2002): média geométrica das precisões de
    n-gramas recortadas × penalidade de brevidade.

    ``references[i]`` é a lista de referências do candidato ``i`` (sequências de
    tokens). ``smooth`` soma 1 aos contadores (frases curtas)."""
    if len(candidates) != len(references):
        raise ValueError("um conjunto de referências por candidato")
    matches = np.zeros(max_n)
    totals = np.zeros(max_n)
    cand_len = ref_len = 0
    for cand, refs in zip(candidates, references):
        if not refs:
            raise ValueError("cada candidato precisa de ao menos uma referência")
        cand_len += len(cand)
        ref_len += min((abs(len(r) - len(cand)), len(r)) for r in refs)[1]
        for n in range(1, max_n + 1):
            counts = _ngrams(cand, n)
            max_ref: Counter = Counter()
            for r in refs:
                for gram, c in _ngrams(r, n).items():
                    max_ref[gram] = max(max_ref[gram], c)
            matches[n - 1] += sum(min(c, max_ref[gram]) for gram, c in counts.items())
            totals[n - 1] += max(len(cand) - n + 1, 0)
    if smooth:
        matches, totals = matches + 1, totals + 1
    if np.any(matches == 0) or np.any(totals == 0):
        return 0.0
    log_p = float(np.mean(np.log(matches / totals)))
    bp = 1.0 if cand_len > ref_len else math.exp(1.0 - ref_len / max(cand_len, 1))
    return float(bp * math.exp(log_p))
