"""LBFGS, Rprop, SAM, Lookahead e swa_utils (AveragedModel, SWALR, update_bn)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from minitorch import data, datasets, nn, optim
from minitorch import functional as F
from minitorch.optim.lr_scheduler import CosineAnnealingLR
from minitorch.optim.swa_utils import SWALR, AveragedModel, get_ema_avg_fn, update_bn
from minitorch.tensor import Tensor


def _rosenbrock(p: Tensor) -> Tensor:
    x, y = p[0], p[1]
    return (1 - x) ** 2 + 100 * (y - x * x) ** 2


def _closure(opt, fn, p):
    def closure():
        opt.zero_grad()
        loss = fn(p)
        loss.backward()
        return loss

    return closure


# ------------------------------------------------------------------------ LBFGS
@pytest.mark.parametrize("line_search", [None, "armijo"])
def test_lbfgs_solves_rosenbrock(line_search):
    p = Tensor(np.array([-1.2, 1.0]), requires_grad=True)
    lr = 1.0 if line_search else 0.5
    opt = optim.LBFGS([p], lr=lr, max_iter=50, history_size=10, line_search_fn=line_search)
    closure = _closure(opt, _rosenbrock, p)
    for _ in range(40 if line_search else 120):
        opt.step(closure)
    np.testing.assert_allclose(p.data, [1.0, 1.0], atol=1e-4)
    assert opt.func_evals > 0


def test_lbfgs_solves_ill_conditioned_quadratic():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(8, 8))
    A = A @ A.T + 0.5 * np.eye(8)  # SPD mal condicionada
    b = rng.normal(size=8)
    x_star = np.linalg.solve(A, b)

    def f(x):
        return 0.5 * (x @ Tensor(A) @ x) - (x * Tensor(b)).sum()

    x = Tensor(np.zeros(8), requires_grad=True)
    opt = optim.LBFGS(
        [x], line_search_fn="armijo", max_iter=100, tolerance_grad=1e-10, tolerance_change=1e-16
    )
    opt.step(_closure(opt, f, x))
    assert opt.func_evals < 100  # quase-Newton: poucas avaliações para n = 8
    np.testing.assert_allclose(x.data, x_star, atol=1e-6)


def test_lbfgs_validation_and_early_exit():
    p = Tensor(np.zeros(2), requires_grad=True)
    with pytest.raises(ValueError):
        optim.LBFGS([p], line_search_fn="strong_wolfe")
    with pytest.raises(ValueError):
        optim.LBFGS([{"params": [p]}, {"params": [Tensor(np.zeros(1), requires_grad=True)]}])
    with pytest.raises(ValueError):
        optim.LBFGS([p], history_size=0)
    opt = optim.LBFGS([p])
    with pytest.raises(ValueError, match="closure"):
        opt.step()
    # gradiente já nulo: devolve sem iterar
    loss = opt.step(_closure(opt, lambda t: (t * t).sum(), p))
    assert loss == 0.0 and opt.func_evals == 1


# ------------------------------------------------------------------------ Rprop
def test_rprop_minimizes_and_adapts_steps():
    p = Tensor(np.array([3.0, -2.0]), requires_grad=True)
    opt = optim.Rprop([p], lr=0.1)
    for _ in range(60):
        opt.zero_grad()
        ((p - Tensor(np.array([1.0, 0.5]))) ** 2).sum().backward()
        opt.step()
    np.testing.assert_allclose(p.data, [1.0, 0.5], atol=1e-3)
    st = opt.state[0]
    assert st["step_size"].shape == (2,)
    with pytest.raises(ValueError):
        optim.Rprop([p], etas=(1.5, 1.2))
    with pytest.raises(ValueError):
        optim.Rprop([p], step_sizes=(1.0, 0.1))


def test_rprop_step_growth_rule():
    p = Tensor(np.array([10.0]), requires_grad=True)
    opt = optim.Rprop([p], lr=1.0, etas=(0.5, 2.0))
    for expected in (9.0, 7.0, 3.0):  # passos 1, 2, 4 enquanto o sinal se mantém
        opt.zero_grad()
        (p * 1.0).sum().backward()
        opt.step()
        assert p.data[0] == pytest.approx(expected)


# -------------------------------------------------------------------------- SAM
def _moons_problem(seed=0):
    X, y = datasets.make_moons(200, noise=0.15, seed=seed)
    model = nn.Sequential(
        nn.Linear(2, 16, rng=np.random.default_rng(seed)),
        nn.Tanh(),
        nn.Linear(16, 2, rng=np.random.default_rng(seed + 1)),
    )
    return Tensor(X), y, model


def test_sam_trains_and_restores_weights_between_steps():
    X, y, model = _moons_problem()
    opt = optim.SAM(model.parameters(), optim.SGD, rho=0.05, lr=0.5, momentum=0.9)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(model(X), y)
        loss.backward()
        return loss

    first = closure().item()
    for _ in range(80):
        loss = opt.step(closure)
    assert loss.item() < 0.5 * first
    assert opt.lr == 0.5 and opt.rho == 0.05
    sched = CosineAnnealingLR(opt, T_max=10)
    sched.step()
    assert opt.base_optimizer.lr == opt.lr < 0.5  # param_groups compartilhados
    sd = opt.state_dict()
    opt.load_state_dict(sd)
    with pytest.raises(ValueError):
        opt.step()
    with pytest.raises(ValueError):
        optim.SAM(model.parameters(), optim.SGD, rho=-1.0, lr=0.1)


def test_sam_first_step_moves_by_rho():
    p = Tensor(np.array([3.0, 4.0]), requires_grad=True)
    opt = optim.SAM([p], optim.SGD, rho=0.5, lr=0.1)
    (p * Tensor(np.array([3.0, 4.0]))).sum().backward()  # grad = (3, 4), norma 5
    opt.first_step()
    np.testing.assert_allclose(p.data, [3.3, 4.4])
    opt.second_step()
    np.testing.assert_allclose(p.data, [3.0 - 0.3, 4.0 - 0.4])  # passo SGD com o grad em w+ε
    asam = optim.SAM([Tensor(np.ones(2), requires_grad=True)], optim.SGD, adaptive=True, lr=0.1)
    asam.params[0].grad = np.ones(2)
    asam.first_step(zero_grad=True)
    assert asam.params[0].grad is None


# -------------------------------------------------------------------- Lookahead
def test_lookahead_sync_rule_and_state_dict():
    p = Tensor(np.array([0.0]), requires_grad=True)
    base = optim.SGD([p], lr=1.0)
    opt = optim.Lookahead(base, k=2, alpha=0.5)
    for _ in range(2):
        opt.zero_grad()
        (p * -1.0).sum().backward()  # grad -1: cada passo SGD soma +1
        opt.step()
    assert p.data[0] == pytest.approx(1.0)  # lento 0 + 0.5·(2 - 0)
    sd = opt.state_dict()
    opt2 = optim.Lookahead(optim.SGD([Tensor(np.array([0.0]), requires_grad=True)], lr=1.0), k=2)
    opt2.load_state_dict(sd)
    assert opt2._counter == 2 and opt2.state[0]["slow"][0] == pytest.approx(1.0)
    assert "Lookahead(k=2" in repr(opt)
    assert opt.step(lambda: 1.0) == 1.0
    with pytest.raises(TypeError):
        optim.Lookahead("sgd")
    with pytest.raises(ValueError):
        optim.Lookahead(base, k=0)
    with pytest.raises(ValueError):
        optim.Lookahead(base, alpha=0.0)


def test_lookahead_trains_moons():
    X, y, model = _moons_problem(1)
    opt = optim.Lookahead(optim.Adam(model.parameters(), lr=0.05), k=5, alpha=0.5)
    first = F.cross_entropy(model(X), y).item()
    for _ in range(100):
        opt.zero_grad()
        loss = F.cross_entropy(model(X), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


# -------------------------------------------------------------------- swa_utils
def test_averaged_model_swa_and_ema_formulas():
    model = nn.Linear(2, 1, rng=np.random.default_rng(0))
    swa = AveragedModel(model)
    ema = AveragedModel(model, decay=0.9)
    history = []
    for k in range(4):
        model.weight.data = np.full((1, 2), float(k))
        history.append(model.weight.data.copy())
        swa.update_parameters(model)
        ema.update_parameters(model)
    np.testing.assert_allclose(swa.module.weight.data, np.mean(history, axis=0))
    expected = history[0]
    for w in history[1:]:
        expected = 0.9 * expected + 0.1 * w
    np.testing.assert_allclose(ema.module.weight.data, expected)
    assert int(swa.n_averaged) == 4
    assert not swa.module.weight.requires_grad
    x = Tensor(np.ones((1, 2)))
    np.testing.assert_allclose(swa(x).data, swa.module(x).data)
    with pytest.raises(ValueError):
        AveragedModel(model, avg_fn=get_ema_avg_fn(), decay=0.5)
    with pytest.raises(ValueError):
        swa.update_parameters(nn.Linear(3, 3))
    with pytest.raises(ValueError):
        get_ema_avg_fn(1.5)


def test_averaged_model_buffers_and_update_bn():
    model = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))
    X = np.random.default_rng(0).normal(2.0, 3.0, size=(64, 3))
    swa = AveragedModel(model, use_buffers=True)
    model.train()
    model(Tensor(X))
    swa.update_parameters(model)
    np.testing.assert_allclose(swa.module[1].running_mean, model[1].running_mean)

    loader = data.DataLoader(data.TensorDataset(X), batch_size=16)
    update_bn(loader, swa)
    feats = X @ swa.module[0].weight.data.T + swa.module[0].bias.data
    np.testing.assert_allclose(swa.module[1].running_mean, feats.mean(0), rtol=1e-10)
    assert swa.module[1].momentum == 0.1  # restaurado
    update_bn(loader, nn.Linear(3, 1))  # sem BatchNorm: no-op


def test_swalr_anneals_to_constant():
    p = Tensor(np.zeros(1), requires_grad=True)
    opt = optim.SGD([p], lr=1.0)
    sched = SWALR(opt, swa_lr=0.1, anneal_epochs=4, anneal_strategy="cos")
    lrs = [opt.lr]
    for _ in range(6):
        sched.step()
        lrs.append(opt.lr)
    assert lrs[0] == pytest.approx(1.0)
    assert lrs[2] == pytest.approx(0.1 + 0.9 * (1 + math.cos(math.pi / 2)) / 2)
    assert lrs[4:] == pytest.approx([0.1, 0.1, 0.1])
    lin = SWALR(optim.SGD([p], lr=1.0), swa_lr=[0.2], anneal_epochs=2, anneal_strategy="linear")
    lin.step()
    assert lin.optimizer.lr == pytest.approx(0.6)
    with pytest.raises(ValueError):
        SWALR(opt, 0.1, anneal_strategy="exp")
    with pytest.raises(ValueError):
        SWALR(opt, [0.1, 0.2])
    with pytest.raises(ValueError):
        SWALR(opt, 0.1, anneal_epochs=-1)
    assert SWALR(optim.SGD([p], lr=1.0), 0.3, anneal_epochs=0).optimizer.lr == pytest.approx(0.3)


def test_lbfgs_armijo_keeps_point_when_no_step_decreases():
    """Se nenhum passo satisfaz Armijo (direção de subida), os parâmetros não podem mudar."""
    x = Tensor(np.array([1.0, -2.0]), requires_grad=True)

    def closure():
        x.grad = None
        loss = (x * x).sum()
        loss.backward()
        x.grad = -x.grad  # gradiente trocado de sinal: a direção do LBFGS sobe a função
        return loss

    before = x.data.copy()
    opt = optim.LBFGS([x], lr=1.0, line_search_fn="armijo", max_iter=1)
    opt.step(closure)
    assert np.array_equal(x.data, before)
