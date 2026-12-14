"""Testes de Latin Hypercube, Processo Gaussiano, aquisições e BayesianOptimizer."""

from __future__ import annotations

import numpy as np
import pytest

from minitorch.bayes_opt import (
    BayesianOptimizer,
    GaussianProcessSurrogate,
    SearchDimension,
    expected_improvement,
    latin_hypercube_sample,
    probability_of_improvement,
    upper_confidence_bound,
)


def test_latin_hypercube_strata():
    samples = latin_hypercube_sample(10, 3, rng=np.random.default_rng(0))
    assert samples.shape == (10, 3)
    for col in range(3):
        ordered = np.sort(samples[:, col])
        lows = np.arange(10) / 10.0
        highs = (np.arange(10) + 1) / 10.0
        assert np.all((ordered >= lows) & (ordered <= highs))


def test_gp_interpolation_and_acquisitions():
    X = np.array([[0.1], [0.5], [0.9]])
    y = np.sin(X[:, 0] * 3.0)
    gp = GaussianProcessSurrogate(length_scale=0.3, noise=1e-8, kernel="matern52").fit(X, y)
    mean_tr, std_tr = gp.predict(X)
    assert np.allclose(mean_tr, y, atol=1e-4)
    assert np.all(std_tr < 1e-2)
    _, std_mid = gp.predict(np.array([[0.3], [0.7]]))
    assert np.all(std_mid > std_tr.max())

    # std == 0 não gera RuntimeWarning
    ei = expected_improvement(np.array([1.0, 2.0]), np.array([0.0, 0.5]), best_y=1.0)
    pi = probability_of_improvement(np.array([1.0, 2.0]), np.array([0.0, 0.5]), best_y=1.0)
    ucb = upper_confidence_bound(np.array([1.0, 2.0]), np.array([0.0, 0.5]), kappa=2.0)
    assert ei[0] == 0.0 and ei[1] > 0.0 and pi[0] == 0.0 and ucb[1] == 3.0


def test_bayesian_optimizer_min_and_max():
    space = {
        "x": (-2.0, 2.0),
        "y": SearchDimension("float", -2.0, 2.0),
        "n": ("int", 1, 4),
        "scale": ("log", 1e-2, 1.0),
        "act": ["relu", "tanh"],
    }
    bo = BayesianOptimizer(space, mode="min", n_initial=5, n_candidates=128, seed=42)
    res = bo.optimize(lambda p: (p["x"] - 0.5) ** 2 + (p["y"] + 0.5) ** 2, n_trials=16)
    assert res["best_score"] < 0.15 and len(res["trials"]) == 16

    bo_max = BayesianOptimizer({"x": (-2.0, 2.0)}, mode="max", acquisition="ucb", n_initial=4, seed=1)
    res_max = bo_max.optimize(lambda p: -((p["x"] - 0.7) ** 2), n_trials=12)
    assert res_max["best_score"] > -0.05

    with pytest.raises(ValueError):
        BayesianOptimizer({}, mode="min")
