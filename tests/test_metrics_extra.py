"""Métricas novas: valores conferidos à mão ou por definição."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from minitorch import metrics as M

_trapz = getattr(np, "trapezoid", None) or np.trapz  # NumPy 1.x não tem trapezoid


def test_balanced_accuracy_mcc_kappa():
    y = np.array([0, 0, 0, 0, 1, 1])
    pred = np.array([0, 0, 0, 1, 1, 0])
    assert M.balanced_accuracy(pred, y) == pytest.approx((3 / 4 + 1 / 2) / 2)
    # binário: MCC = (TP·TN − FP·FN)/sqrt(...) com TP=1, TN=3, FP=1, FN=1
    assert M.matthews_corrcoef(pred, y) == pytest.approx((1 * 3 - 1 * 1) / math.sqrt(2 * 2 * 4 * 4))
    po, pe = 4 / 6, (4 * 4 + 2 * 2) / 36
    assert M.cohen_kappa(pred, y) == pytest.approx((po - pe) / (1 - pe))
    assert M.matthews_corrcoef(y, y) == pytest.approx(1.0)
    assert M.cohen_kappa(y, y) == pytest.approx(1.0)
    assert M.matthews_corrcoef(np.zeros(4, int), np.zeros(4, int)) == 0.0
    assert M.cohen_kappa(np.array([], int), np.array([], int), num_classes=2) == 0.0
    assert M.balanced_accuracy(np.array([], int), np.array([], int), num_classes=2) == 0.0


def test_log_loss_and_ece():
    p = np.array([[0.8, 0.2], [0.3, 0.7]])
    assert M.log_loss(p, [0, 1]) == pytest.approx(-(math.log(0.8) + math.log(0.7)) / 2)
    assert M.log_loss(np.array([0.2, 0.7]), [0, 1]) == pytest.approx(M.log_loss(p, [0, 1]))
    assert np.isfinite(M.log_loss(np.array([[1.0, 0.0]]), [1]))
    perfect = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert M.expected_calibration_error(perfect, [0, 1]) == 0.0
    over = np.array([[0.9, 0.1]] * 10)
    assert M.expected_calibration_error(over, [0] * 5 + [1] * 5) == pytest.approx(0.4)
    assert M.expected_calibration_error(np.array([0.9, 0.1]), [1, 0]) == pytest.approx(0.1)


def test_roc_auc_matches_pairwise_definition_with_ties():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, size=40).astype(float)  # muitos empates
    y = rng.integers(0, 2, size=40)
    pos, neg = s[y == 1], s[y == 0]
    pairs = [(1.0 if a > b else 0.5 if a == b else 0.0) for a, b in itertools.product(pos, neg)]
    assert M.roc_auc_score(s, y) == pytest.approx(np.mean(pairs))
    fpr, tpr, thr = M.roc_curve(s, y)
    assert fpr[0] == tpr[0] == 0 and fpr[-1] == tpr[-1] == 1 and np.isinf(thr[0])
    assert _trapz(tpr, fpr) == pytest.approx(M.roc_auc_score(s, y))
    assert M.roc_auc_score([0.1, 0.9], [0, 1]) == 1.0
    with pytest.raises(ValueError):
        M.roc_auc_score([0.1, 0.2], [1, 1])
    with pytest.raises(ValueError):
        M.roc_curve([0.1, 0.2], [0, 0])
    with pytest.raises(ValueError):
        M.roc_auc_score([0.1, 0.2], [0, 2])


def test_precision_recall_curve_and_average_precision():
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    y = np.array([1, 0, 1, 0, 1])
    p, r, thr = M.precision_recall_curve(s, y)
    np.testing.assert_allclose(p, [1, 1 / 2, 2 / 3, 2 / 4, 3 / 5])
    np.testing.assert_allclose(r, [1 / 3, 1 / 3, 2 / 3, 2 / 3, 1])
    np.testing.assert_allclose(thr, s)
    assert M.average_precision_score(s, y) == pytest.approx((1 + 2 / 3 + 3 / 5) / 3)
    with pytest.raises(ValueError):
        M.precision_recall_curve(s, np.zeros(5, int))


def test_classification_report():
    rep = M.classification_report([0, 1, 1, 2], [0, 1, 2, 2], class_names=["a", "b", "c"])
    assert "precisão" in rep and "weighted avg" in rep and "acurácia" in rep
    assert rep.splitlines()[1].split()[0] == "a"
    assert "0.750" in rep
    with pytest.raises(ValueError):
        M.classification_report([0, 1], [0, 1], class_names=["só"])


def test_regression_extras():
    y = np.array([1.0, 2.0, 4.0])
    pred = np.array([1.5, 2.0, 3.0])
    assert M.mean_absolute_percentage_error(pred, y) == pytest.approx((0.5 + 0 + 0.25) / 3)
    assert M.explained_variance(y + 10, y) == pytest.approx(1.0)  # viés constante não conta
    assert M.r2_score(y + 10, y) < 0
    assert M.explained_variance(np.ones(3), np.ones(3)) == 1.0
    assert M.explained_variance(np.array([1.0, 2, 3]), np.ones(3)) == 0.0


def test_perplexity():
    uniform = np.zeros((4, 5, 7))
    assert M.perplexity(uniform, np.zeros((4, 5), int)) == pytest.approx(7.0)
    confident = np.full((2, 3), -1e9)
    confident[:, 1] = 0
    assert M.perplexity(confident, [1, 1]) == pytest.approx(1.0)


def test_edit_distance_and_bleu():
    assert M.edit_distance("kitten", "sitting") == 3
    assert M.edit_distance("", "abc") == 3
    assert M.edit_distance(["a", "b"], ["a", "b"]) == 0
    ref = "o gato está no tapete".split()
    assert M.bleu_score([ref], [[ref]]) == pytest.approx(1.0)
    cand = "o gato no tapete".split()
    # unigramas 4/4, bigramas 2/3 ("o gato", "no tapete"), trigramas 0 → BLEU-4 = 0
    assert M.bleu_score([cand], [[ref]]) == 0.0
    b2 = M.bleu_score([cand], [[ref]], max_n=2)
    assert b2 == pytest.approx(math.exp(1 - 5 / 4) * math.sqrt(1.0 * 2 / 3))
    assert 0 < M.bleu_score([cand], [[ref]], smooth=True) < 1
    with pytest.raises(ValueError):
        M.bleu_score([cand], [])
    with pytest.raises(ValueError):
        M.bleu_score([cand], [[]])
