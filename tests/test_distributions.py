"""Distribuições: momentos, densidades, entropias, KL analítica e gradientes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from minitorch import distributions as D
from minitorch import functional as F
from minitorch.autograd import gradcheck
from minitorch.tensor import Tensor

_trapz = getattr(np, "trapezoid", None) or np.trapz  # NumPy 1.x não tem trapezoid

RNG = np.random.default_rng(0)
N = 200_000


def _leaf(x):
    return Tensor(np.asarray(x, dtype=np.float64), requires_grad=True)


CONTINUOUS = [
    lambda: D.Normal([0.5, -1.0], [1.5, 0.3]),
    lambda: D.LogNormal([0.1, -0.2], [0.4, 0.25]),
    lambda: D.Uniform([-1.0, 2.0], [3.0, 2.5]),
    lambda: D.Exponential([0.5, 3.0]),
    lambda: D.Laplace([1.0, -2.0], [0.5, 2.0]),
    lambda: D.Gumbel([0.0, 1.0], [1.0, 0.5]),
]


@pytest.mark.parametrize("make", CONTINUOUS, ids=lambda f: type(f()).__name__)
def test_sample_moments_match_mean_and_variance(make):
    d = make()
    s = d.sample(N, rng=np.random.default_rng(1)).data
    assert s.shape == (N,) + d.batch_shape
    np.testing.assert_allclose(s.mean(0), d.mean.data, rtol=0.03, atol=0.02)
    np.testing.assert_allclose(s.var(0), d.variance.data, rtol=0.06, atol=0.02)
    np.testing.assert_allclose(d.stddev.data, np.sqrt(d.variance.data))


@pytest.mark.parametrize("make", CONTINUOUS, ids=lambda f: type(f()).__name__)
def test_entropy_matches_monte_carlo(make):
    d = make()
    s = d.sample(N, rng=np.random.default_rng(2))
    mc = -d.log_prob(s).data.mean(0)
    np.testing.assert_allclose(d.entropy().data, mc, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("make", CONTINUOUS, ids=lambda f: type(f()).__name__)
def test_density_integrates_to_one(make):
    d = make()
    lo = d.mean.data - 12 * d.stddev.data
    hi = d.mean.data + 12 * d.stddev.data
    for j in range(len(lo)):
        grid = np.linspace(max(lo[j], 1e-9) if d.support == "positive" else lo[j], hi[j], 200_001)
        full = np.stack([grid, grid], axis=1)
        dens = np.exp(d.log_prob(full).data[:, j])
        assert _trapz(dens, grid) == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize(
    "make",
    [c for c in CONTINUOUS if type(c()).__name__ != "LogNormal"],
    ids=lambda f: type(f()).__name__,
)
def test_cdf_matches_empirical(make):
    d = make()
    s = d.sample(N, rng=np.random.default_rng(3)).data
    q = np.quantile(s, [0.1, 0.5, 0.9], axis=0)
    np.testing.assert_allclose(
        d.cdf(q).data, np.array([[0.1] * 2, [0.5] * 2, [0.9] * 2]), atol=0.01
    )


def test_normal_log_prob_closed_form_and_gradcheck():
    loc, scale = _leaf([0.3, -0.7]), _leaf([1.2, 0.4])
    x = np.array([[0.1, 0.2], [2.0, -1.0]])
    expected = (
        -((x - loc.data) ** 2) / (2 * scale.data**2)
        - np.log(scale.data)
        - 0.5 * math.log(2 * math.pi)
    )
    np.testing.assert_allclose(D.Normal(loc, scale).log_prob(x).data, expected)
    assert gradcheck(lambda m, s: D.Normal(m, s).log_prob(x).sum(), [loc, scale])


def test_rsample_gradient_reparameterization():
    # d/dμ E[x²] = 2μ e d/dσ E[x²] = 2σ para x ~ N(μ, σ²)
    loc, scale = _leaf(0.7), _leaf(1.3)
    x = D.Normal(loc, scale).rsample(N, rng=np.random.default_rng(4))
    (x * x).mean().backward()
    assert loc.grad == pytest.approx(1.4, rel=0.03)
    assert scale.grad == pytest.approx(2.6, rel=0.03)


def test_sample_has_no_grad_and_rsample_unsupported_for_discrete():
    loc = _leaf([0.0])
    assert not D.Normal(loc, 1.0).sample(3).requires_grad
    with pytest.raises(NotImplementedError):
        D.Bernoulli(probs=0.3).rsample()


def test_bernoulli_probs_and_logits_agree():
    a, b = D.Bernoulli(probs=[0.2, 0.9]), D.Bernoulli(logits=np.log([0.25, 9.0]))
    v = np.array([1.0, 0.0])
    np.testing.assert_allclose(a.log_prob(v).data, np.log([0.2, 0.1]), rtol=1e-10)
    np.testing.assert_allclose(b.log_prob(v).data, np.log([0.2, 0.1]), rtol=1e-10)
    np.testing.assert_allclose(a.entropy().data, b.entropy().data)
    s = a.sample(N, rng=np.random.default_rng(5)).data
    np.testing.assert_allclose(s.mean(0), [0.2, 0.9], atol=0.01)
    np.testing.assert_allclose(a.variance.data, [0.16, 0.09])
    lg = _leaf([0.0, 1.5])
    assert gradcheck(
        lambda t: D.Bernoulli(logits=t).log_prob(v).sum() + D.Bernoulli(logits=t).entropy().sum(),
        [lg],
    )


def test_categorical_sampling_log_prob_and_entropy():
    p = np.array([[0.1, 0.6, 0.3], [0.5, 0.25, 0.25]])
    d = D.Categorical(probs=p)
    s = d.sample(N, rng=np.random.default_rng(6)).data
    assert s.shape == (N, 2) and s.dtype == np.int64
    freq = np.stack([(s[:, 0] == k).mean() for k in range(3)])
    np.testing.assert_allclose(freq, p[0], atol=0.01)
    np.testing.assert_allclose(d.log_prob(np.array([1, 0])).data, np.log([0.6, 0.5]))
    lp = d.log_prob(np.array([[2, 1], [0, 2]])).data  # (sample, batch)
    np.testing.assert_allclose(lp, np.log([[0.3, 0.25], [0.1, 0.25]]))
    np.testing.assert_allclose(d.entropy().data, -(p * np.log(p)).sum(-1))
    lg = _leaf(np.log(p))
    assert gradcheck(lambda t: D.Categorical(logits=t).log_prob(np.array([1, 2])).sum(), [lg])


def test_one_hot_categorical():
    d = D.OneHotCategorical(logits=np.log([0.2, 0.3, 0.5]))
    s = d.sample(4000, rng=np.random.default_rng(7)).data
    assert s.shape == (4000, 3) and np.all(s.sum(-1) == 1)
    assert d.event_shape == (3,) and d.batch_shape == ()
    assert d.log_prob(np.array([0.0, 0.0, 1.0])).item() == pytest.approx(math.log(0.5))
    np.testing.assert_allclose(d.mean.data, [0.2, 0.3, 0.5])
    assert d.entropy().item() == pytest.approx(-sum(q * math.log(q) for q in (0.2, 0.3, 0.5)))


def test_independent_sums_event_dims():
    base = D.Normal(np.zeros((4, 3)), np.ones((4, 3)))
    d = D.Independent(base, 1)
    assert d.batch_shape == (4,) and d.event_shape == (3,)
    x = np.random.default_rng(8).normal(size=(4, 3))
    np.testing.assert_allclose(d.log_prob(x).data, base.log_prob(x).data.sum(-1))
    np.testing.assert_allclose(d.entropy().data, base.entropy().data.sum(-1))
    assert d.rsample((2,)).shape == (2, 4, 3)
    with pytest.raises(ValueError):
        D.Independent(base, 3)


KL_PAIRS = [
    (lambda: D.Normal([0.0, 1.0], [1.0, 0.5]), lambda: D.Normal([0.5, -1.0], [2.0, 1.5])),
    (lambda: D.LogNormal(0.2, 0.5), lambda: D.LogNormal(-0.1, 0.8)),
    (lambda: D.Exponential([0.5, 2.0]), lambda: D.Exponential([1.0, 1.5])),
    (lambda: D.Laplace([0.0, 1.0], [1.0, 0.5]), lambda: D.Laplace([0.5, -1.0], [2.0, 1.0])),
    (lambda: D.Uniform(0.0, 1.0), lambda: D.Uniform(-1.0, 2.0)),
    (lambda: D.Bernoulli(probs=[0.3, 0.8]), lambda: D.Bernoulli(probs=[0.5, 0.6])),
    (lambda: D.Categorical(probs=[0.2, 0.5, 0.3]), lambda: D.Categorical(probs=[0.4, 0.4, 0.2])),
    (
        lambda: D.Independent(D.Normal(np.zeros(3), np.ones(3)), 1),
        lambda: D.Independent(D.Normal(np.ones(3), 2 * np.ones(3)), 1),
    ),
]


@pytest.mark.parametrize("mk_p,mk_q", KL_PAIRS, ids=lambda f: type(f()).__name__)
def test_kl_matches_monte_carlo(mk_p, mk_q):
    p, q = mk_p(), mk_q()
    s = p.sample(N, rng=np.random.default_rng(9))
    mc = (p.log_prob(s) - q.log_prob(s)).data.mean(0)
    np.testing.assert_allclose(D.kl_divergence(p, q).data, mc, rtol=0.03, atol=0.01)
    np.testing.assert_allclose(D.kl_divergence(p, p).data, 0.0, atol=1e-12)


def test_kl_special_cases_and_registry():
    assert np.isinf(D.kl_divergence(D.Uniform(-1.0, 2.0), D.Uniform(0.0, 1.0)).item())
    oh = D.kl_divergence(
        D.OneHotCategorical(probs=[0.2, 0.8]), D.OneHotCategorical(probs=[0.5, 0.5])
    )
    assert oh.item() == pytest.approx(0.2 * math.log(0.4) + 0.8 * math.log(1.6))
    with pytest.raises(NotImplementedError):
        D.kl_divergence(D.Normal(0.0, 1.0), D.Laplace(0.0, 1.0))

    @D.register_kl(D.Normal, D.Laplace)
    def _kl(p, q):  # registro do usuário
        return p.loc * 0.0 + 123.0

    assert D.kl_divergence(D.Normal(0.0, 1.0), D.Laplace(0.0, 1.0)).item() == 123.0
    with pytest.raises(NotImplementedError):
        D.kl_divergence(
            D.Independent(D.Normal(np.zeros((2, 2)), 1.0), 1),
            D.Independent(D.Normal(np.zeros((2, 2)), 1.0), 2),
        )


def test_vae_style_kl_gradient():
    mu, sigma = _leaf([0.3, -0.2]), _leaf([0.8, 1.4])
    assert gradcheck(
        lambda m, s: D.kl_divergence(D.Normal(m, s), D.Normal(0.0, 1.0)).sum(), [mu, sigma]
    )


def test_parameter_validation_and_repr():
    with pytest.raises(ValueError):
        D.Normal(0.0, -1.0)
    with pytest.raises(ValueError):
        D.Uniform(1.0, 1.0)
    with pytest.raises(ValueError):
        D.Bernoulli(probs=1.5)
    with pytest.raises(ValueError):
        D.Bernoulli()
    with pytest.raises(ValueError):
        D.Categorical(probs=0.5)
    with pytest.raises(ValueError):
        D.Categorical(logits=1.0)
    with pytest.raises(ValueError):
        D.Exponential(0.0)
    assert "Normal(batch_shape=(2,)" in repr(D.Normal([0.0, 1.0], 1.0))
    assert D.Normal(0.0, 1.0).prob(0.0).item() == pytest.approx(1 / math.sqrt(2 * math.pi))
    for name in ("entropy", "mean", "variance"):
        with pytest.raises(NotImplementedError):
            attr = getattr(D.Distribution(), name)
            attr() if callable(attr) else None
    with pytest.raises(NotImplementedError):
        D.Bernoulli(probs=0.5).cdf(0.0)


def test_support_outside_gives_minus_inf():
    assert D.Uniform(0.0, 1.0).log_prob(2.0).item() == -np.inf
    assert D.Exponential(1.0).log_prob(-1.0).item() == -np.inf
    assert D.Exponential(1.0).cdf(-1.0).item() == 0.0


def test_gumbel_softmax():
    logits = _leaf(np.log([[0.1, 0.2, 0.7]]))
    y = F.gumbel_softmax(logits, tau=0.5, rng=np.random.default_rng(10))
    assert y.shape == (1, 3) and y.data.sum() == pytest.approx(1.0)
    hard = F.gumbel_softmax(logits, tau=0.5, hard=True, rng=np.random.default_rng(10))
    assert sorted(hard.data[0].tolist()) == [0.0, 0.0, 1.0]
    (hard * Tensor(np.array([[1.0, 2.0, 3.0]]))).sum().backward()
    assert logits.grad is not None and np.any(logits.grad != 0)
    draws = np.stack(
        [
            F.gumbel_softmax(
                Tensor(np.log([0.1, 0.2, 0.7])), hard=True, rng=np.random.default_rng(i)
            ).data
            for i in range(3000)
        ]
    )
    np.testing.assert_allclose(draws.mean(0), [0.1, 0.2, 0.7], atol=0.03)
    with pytest.raises(ValueError):
        F.gumbel_softmax(logits, tau=0.0)
