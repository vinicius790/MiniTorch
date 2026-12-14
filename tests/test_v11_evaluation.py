"""Testes das métricas de avaliação v11."""

import warnings

import numpy as np
import pytest

from minitorch.evaluation import (
    brier_score,
    demographic_parity_difference,
    equalized_odds_difference,
    mean_reciprocal_rank,
    ndcg_score,
    psi_score,
    wasserstein_1d,
)


def test_ndcg():
    assert ndcg_score([3, 2, 1], [3, 2, 1]) == pytest.approx(1.0)
    # ordem invertida: dcg = 1 + 2/1.5849625 + 3/2 ; idcg = 3 + 2/log2(3) + 0.5
    inv = (1 + 2 / np.log2(3) + 3 / 2) / (3 + 2 / np.log2(3) + 0.5)
    assert ndcg_score([3, 2, 1], [1, 2, 3]) == pytest.approx(inv)
    assert ndcg_score([0, 0], [1, 2]) == 0.0
    assert ndcg_score([[1, 0], [0, 1]], [[1, 0], [1, 0]], k=1) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        ndcg_score([1, 0], [1, 0], k=0)
    with pytest.raises(ValueError):
        ndcg_score([1, 0], [1, 0, 1])


def test_mrr():
    assert mean_reciprocal_rank([[0, 1, 0], [1, 0, 0]], [[3, 2, 1], [3, 2, 1]]) == pytest.approx(0.75)


def test_brier():
    assert brier_score([0.5, 1.0], [1, 1]) == pytest.approx(0.125)
    assert brier_score([[0.5, 0.5], [1.0, 0.0]], [0, 0]) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        brier_score([0.5], [1, 0])


def test_psi_wasserstein():
    x = np.arange(100.0)
    assert psi_score(x, x) == pytest.approx(0.0)
    assert psi_score(x, x + 30) > 0
    assert wasserstein_1d([0, 1], [2, 3]) == 2.0
    assert wasserstein_1d([0, 1], [0, 1]) == 0.0
    with pytest.raises(ValueError):
        wasserstein_1d([], [1])


def test_fairness():
    assert demographic_parity_difference([1, 1, 0, 0], [0, 0, 1, 1]) == 1.0
    assert equalized_odds_difference([1, 0, 1, 0], [1, 0, 0, 0], [0, 0, 1, 1]) == 1.0
    with pytest.raises(ValueError):
        demographic_parity_difference([1, 0], [1])


def test_no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        psi_score([1, 1, 1], [1, 1, 2])
        ndcg_score([0, 0, 0], [1, 2, 3])
