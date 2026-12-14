"""Fluxos normalizadores (RealNVP) e difusão (DDPM/DDIM)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from minitorch import datasets, optim
from minitorch.autograd import jacobian
from minitorch.diffusion import GaussianDiffusion, TimeMLP, make_beta_schedule, sinusoidal_embedding
from minitorch.flows import AffineCoupling, RealNVP
from minitorch.tensor import Tensor

_trapz = getattr(np, "trapezoid", None) or np.trapz  # NumPy 1.x não tem trapezoid


def _random_flow(seed: int = 0, dim: int = 2) -> RealNVP:
    flow = RealNVP(dim, n_layers=4, hidden=16, rng=np.random.default_rng(seed))
    rng = np.random.default_rng(seed + 1)
    for p in flow.parameters():  # sai da identidade para testar algo não trivial
        p.data = p.data + 0.3 * rng.normal(size=p.shape)
    return flow


# ----------------------------------------------------------------------- fluxos
def test_flow_is_invertible():
    flow = _random_flow()
    x = np.random.default_rng(2).normal(size=(10, 2))
    z, _ = flow(Tensor(x))
    np.testing.assert_allclose(flow.inverse(z).data, x, atol=1e-10)


def test_flow_log_det_equals_numerical_jacobian():
    flow = _random_flow(dim=3)
    for x in np.random.default_rng(3).normal(size=(3, 3)):
        J = jacobian(lambda t: flow(t.reshape(1, 3))[0].reshape(3), x)
        _, log_det = flow(Tensor(x[None, :]))
        assert log_det.item() == pytest.approx(math.log(abs(np.linalg.det(J))), abs=1e-6)


def test_flow_density_integrates_to_one():
    flow = _random_flow()
    g = np.linspace(-9, 9, 361)
    xx, yy = np.meshgrid(g, g)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    dens = np.exp(flow.log_prob(Tensor(pts)).data).reshape(xx.shape)
    total = _trapz(_trapz(dens, g, axis=1), g)
    assert total == pytest.approx(1.0, abs=0.01)


def test_flow_learns_moons():
    X, _ = datasets.make_moons(512, noise=0.05, seed=0)
    X = (X - X.mean(0)) / X.std(0)
    flow = RealNVP(2, n_layers=6, hidden=32, rng=np.random.default_rng(0))
    opt = optim.Adam(flow.parameters(), lr=5e-3)
    data = Tensor(X)
    start = -flow.log_prob(data).mean().item()
    for _ in range(150):
        opt.zero_grad()
        loss = -flow.log_prob(data).mean()
        loss.backward()
        opt.step()
    assert loss.item() < start - 0.5  # N(0, I) padrão começa em ~2.84 nats
    samples = flow.sample(256, rng=np.random.default_rng(1))
    assert samples.shape == (256, 2) and np.isfinite(samples).all()


def test_flow_validation():
    with pytest.raises(ValueError):
        RealNVP(1)
    with pytest.raises(ValueError):
        RealNVP(2, n_layers=0)
    with pytest.raises(ValueError):
        AffineCoupling(np.ones(3))
    with pytest.raises(ValueError):
        _random_flow()(Tensor(np.ones((2, 3))))


# --------------------------------------------------------------------- difusão
def test_beta_schedules():
    for kind in ("linear", "cosine"):
        b = make_beta_schedule(200, kind)
        assert b.shape == (200,) and np.all((b > 0) & (b < 1))
        assert np.cumprod(1 - b)[-1] < 0.01
    with pytest.raises(ValueError):
        make_beta_schedule(10, "xyz")
    with pytest.raises(ValueError):
        make_beta_schedule(0)


def test_sinusoidal_embedding():
    e = sinusoidal_embedding(np.array([0, 5, 9]), 8)
    assert e.shape == (3, 8)
    np.testing.assert_allclose(e[0], [0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_allclose((e**2).reshape(3, 2, 4).sum(1), 1.0)
    with pytest.raises(ValueError):
        sinusoidal_embedding(np.array([1]), 3)


def test_q_sample_statistics():
    diff = GaussianDiffusion(lambda x, t: x, timesteps=50, schedule="linear")
    x0 = Tensor(np.full((100_000, 1), 2.0))
    t = np.full(100_000, 30)
    xt = diff.q_sample(x0, t, rng=np.random.default_rng(0)).data
    ab = diff.alpha_bar[30]
    assert xt.mean() == pytest.approx(2.0 * math.sqrt(ab), abs=0.01)
    assert xt.var() == pytest.approx(1 - ab, rel=0.02)


def _oracle(diff: GaussianDiffusion, m: float, v: float):
    """ε ótimo (E[ε | x_t]) quando x_0 ~ N(m, v): o amostrador deve recuperar N(m, v)."""

    def eps(x: Tensor, t: np.ndarray) -> Tensor:
        a = np.sqrt(diff.alpha_bar[t])[:, None]
        b = np.sqrt(1 - diff.alpha_bar[t])[:, None]
        return Tensor(b * (x.data - a * m) / (a * a * v + b * b))

    return eps


@pytest.mark.parametrize("schedule", ["linear", "cosine"])
def test_ddpm_sampler_recovers_data_distribution_with_oracle(schedule):
    diff = GaussianDiffusion(None, timesteps=200, schedule=schedule)
    diff.model = _oracle(diff, m=1.5, v=0.25)
    s = diff.sample(40_000, shape=(1,), rng=np.random.default_rng(1))
    assert s.mean() == pytest.approx(1.5, abs=0.02)
    # T finito + variância da posterior (β̃) subestimam levemente a variância
    assert s.var() == pytest.approx(0.25, rel=0.07)


def test_ddim_sampler_with_oracle_and_trajectory():
    diff = GaussianDiffusion(None, timesteps=200, schedule="cosine")
    diff.model = _oracle(diff, m=-1.0, v=0.5)
    errors = []
    for steps in (10, 50, 200):  # erro de discretização da ODE cai com mais passos
        s = diff.ddim_sample(40_000, steps=steps, shape=(1,), rng=np.random.default_rng(2))
        assert s.mean() == pytest.approx(-1.0, abs=0.02)
        errors.append(abs(s.var() - 0.5))
    assert errors[0] > errors[1] > errors[2] and errors[2] < 0.01
    noisy = diff.ddim_sample(20_000, steps=25, eta=1.0, shape=(1,), rng=np.random.default_rng(3))
    assert noisy.mean() == pytest.approx(-1.0, abs=0.03)
    traj = diff.sample(10, shape=(1,), return_trajectory=True)
    assert len(traj) == 201
    with pytest.raises(ValueError):
        diff.ddim_sample(1, steps=0, shape=(1,))
    with pytest.raises(ValueError, match="shape"):
        diff.sample(1)


def test_ddim_clip_denoised_bounds_x0_prediction():
    diff = GaussianDiffusion(lambda x, t: Tensor(np.full(x.shape, 50.0)), timesteps=20)
    raw = diff.ddim_sample(50, steps=5, shape=(1,), rng=np.random.default_rng(0))
    clipped = diff.ddim_sample(
        50, steps=5, shape=(1,), rng=np.random.default_rng(0), clip_denoised=(-1.0, 1.0)
    )
    assert np.abs(raw).max() > 10  # ε absurdo explode sem recorte
    assert (
        clipped.min() >= -1.0 - 1e-9 and clipped.max() <= 1.0 + 1e-9
    )  # último passo devolve x0 recortado


def test_time_mlp_trains_on_moons():
    X, _ = datasets.make_moons(256, noise=0.05, seed=0)
    model = TimeMLP(2, hidden=64, time_dim=16, n_layers=2, rng=np.random.default_rng(0))
    diff = GaussianDiffusion(model, timesteps=50)
    opt = optim.Adam(model.parameters(), lr=2e-3)
    rng = np.random.default_rng(0)
    losses = []
    for _ in range(300):
        opt.zero_grad()
        loss = diff.loss(Tensor(X), rng=rng)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-30:]) < 0.75 * np.mean(losses[:30])
    s = diff.sample(64, rng=np.random.default_rng(1))
    assert s.shape == (64, 2) and np.isfinite(s).all()
    assert model.training  # a amostragem restaura o modo de treino


def test_diffusion_validation():
    with pytest.raises(ValueError):
        GaussianDiffusion(None, schedule=np.array([0.1, 1.0]))
