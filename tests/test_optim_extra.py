"""Grupos de parâmetros, otimizadores novos (Adamax, NAdam, RAdam, Adadelta, Lion) e
schedulers novos (Constant, Polynomial, warm restarts, Cyclic, OneCycle, Sequential)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from minitorch import nn, optim
from minitorch.optim import lr_scheduler as S


def param(values):
    return nn.Parameter(np.array(values, dtype=float))


def one_step(opt, p, g):
    p.grad = np.array(g, dtype=float)
    opt.step()
    return p.data.copy()


# ----------------------------------------------------------- param_groups
def test_param_groups_have_their_own_hyperparameters():
    a, b = param([1.0]), param([1.0])
    opt = optim.SGD([{"params": [a], "lr": 0.1}, {"params": [b], "weight_decay": 1.0}], lr=0.01)
    a.grad, b.grad = np.array([1.0]), np.array([1.0])
    opt.step()
    assert np.allclose(a.data, 0.9)  # lr próprio
    assert np.allclose(b.data, 1.0 - 0.01 * (1.0 + 1.0))  # lr padrão + weight decay próprio
    assert [g["lr"] for g in opt.param_groups] == [0.1, 0.01]
    opt.lr = 0.5  # atribuir opt.lr altera todos os grupos
    assert [g["lr"] for g in opt.param_groups] == [0.5, 0.5] and opt.lr == 0.5
    assert "grupo 1" in repr(opt)


def test_add_param_group_and_duplicates():
    a, b = param([1.0]), param([2.0])
    opt = optim.Adam([a], lr=0.1)
    opt.add_param_group({"params": b, "lr": 0.01})
    assert len(opt.param_groups) == 2 and len(opt.params) == 2 and opt.param_groups[1]["betas"]
    with pytest.raises(ValueError):
        opt.add_param_group({"params": [a]})  # já está noutro grupo
    with pytest.raises(TypeError):
        opt.add_param_group([b])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        optim.SGD([{"params": []}])
    with pytest.raises(ValueError):
        optim.SGD([{"params": [param([0.0])], "lr": -1.0}])
    with pytest.raises(AttributeError):
        _ = opt.nao_existe


def test_grouped_state_dict_roundtrip_and_validation():
    a, b = param([1.0, 2.0]), param([3.0])
    opt = optim.Adam([{"params": [a], "lr": 0.1}, {"params": [b], "lr": 0.01, "amsgrad": True}])
    a.grad, b.grad = np.array([0.5, -0.5]), np.array([1.0])
    opt.step()
    sd = opt.state_dict()
    assert sd["group.1.lr"] == 0.01 and list(sd["group.1.params"]) == [1]
    a2, b2 = param(a.data.copy()), param(b.data.copy())
    opt2 = optim.Adam([{"params": [a2]}, {"params": [b2]}])
    opt2.load_state_dict(sd)
    assert opt2.param_groups[0]["lr"] == 0.1 and opt2.param_groups[1]["amsgrad"] is True
    for o, ps in ((opt, (a, b)), (opt2, (a2, b2))):
        for p in ps:
            p.grad = np.ones_like(p.data)
        o.step()
    assert np.allclose(a.data, a2.data) and np.allclose(b.data, b2.data)
    with pytest.raises(ValueError):
        optim.Adam([param([0.0])]).load_state_dict(sd)  # 2 grupos → 1 grupo


def test_scheduler_acts_on_each_group():
    a, b = param([0.0]), param([0.0])
    opt = optim.SGD([{"params": [a], "lr": 1.0}, {"params": [b], "lr": 0.1}])
    sched = S.StepLR(opt, 1, gamma=0.5)
    sched.step()
    assert np.allclose(sched.get_last_lr(), [0.5, 0.05])
    lam = S.LambdaLR(optim.SGD([{"params": [a]}, {"params": [b]}], lr=1.0),
                     [lambda e: 1.0, lambda e: 0.5**e])  # fmt: skip
    lam.step()
    assert np.allclose(lam.get_last_lr(), [1.0, 0.5])
    with pytest.raises(ValueError):
        S.LambdaLR(opt, [lambda e: 1.0])


# ------------------------------------------------------- otimizadores novos
def test_new_optimizers_first_step_reference():
    assert np.allclose(one_step(optim.Adamax([p := param([1.0])], lr=0.1), p, [0.5]), 0.9)
    # RAdam: no 1º passo ρ₁ = 1 <= 5 → SGD com momento: θ -= lr·m̂ = lr·g
    assert np.allclose(one_step(optim.RAdam([p := param([1.0])], lr=0.1), p, [0.5]), 0.95)
    # Adadelta: v = 0.1·g², Δ = sqrt(0 + ε)/sqrt(v + ε)·g
    expected = 1.0 - math.sqrt(1e-6) / math.sqrt(0.025 + 1e-6) * 0.5
    assert np.allclose(one_step(optim.Adadelta([p := param([1.0])]), p, [0.5]), expected)
    # Lion: θ ← θ(1 - lr·λ) - lr·sign(...)
    assert np.allclose(one_step(optim.Lion([p := param([1.0])], lr=0.1), p, [0.5]), 0.9)
    lion = optim.Lion([p := param([1.0])], lr=0.1, weight_decay=0.5)
    assert np.allclose(one_step(lion, p, [-3.0]), 1.0 * (1 - 0.05) + 0.1)


def test_nadam_matches_pytorch_formula():
    lr, b1, b2, psi, g = 0.1, 0.9, 0.999, 4e-3, 0.5
    mu = b1 * (1 - 0.5 * 0.96 ** (1 * psi))
    mu_next = b1 * (1 - 0.5 * 0.96 ** (2 * psi))
    m, v = (1 - b1) * g, (1 - b2) * g * g
    denom = math.sqrt(v / (1 - b2)) + 1e-8
    expected = 1.0 - lr * (1 - mu) / (1 - mu) * g / denom
    expected -= lr * mu_next / (1 - mu * mu_next) * m / denom
    assert np.allclose(one_step(optim.NAdam([p := param([1.0])], lr=lr), p, [g]), expected)


@pytest.mark.parametrize(
    "make",
    [
        lambda ps: optim.Adamax(ps, lr=0.1),
        lambda ps: optim.NAdam(ps, lr=0.1),
        lambda ps: optim.RAdam(ps, lr=0.1),
        lambda ps: optim.Adadelta(ps, lr=5.0),  # com lr=1 o Adadelta aquece devagar (~1500 passos)
        lambda ps: optim.Lion(ps, lr=0.02),
        lambda ps: optim.SGD(ps, lr=0.05, momentum=0.9, nesterov=True),
        lambda ps: optim.AdamW(ps, lr=0.1, weight_decay=0.0, amsgrad=True),
    ],
)
def test_new_optimizers_minimize_a_quadratic(make):
    target = np.array([3.0, -2.0])
    p = param([0.0, 0.0])
    opt = make([p])
    for _ in range(600):
        opt.zero_grad()
        p.grad = 2 * (p.data - target)
        opt.step()
    assert np.allclose(p.data, target, atol=0.06), type(opt).__name__


@pytest.mark.parametrize(
    "factory",
    [
        lambda p: optim.Adamax([p], betas=(1.0, 0.9)),
        lambda p: optim.NAdam([p], momentum_decay=-1),
        lambda p: optim.RAdam([p], eps=-1),
        lambda p: optim.Adadelta([p], rho=2.0),
        lambda p: optim.Lion([p], betas=(0.9, 1.5)),
        lambda p: optim.Lion([p], weight_decay=-1),
    ],
)
def test_new_optimizers_validate(factory):
    with pytest.raises(ValueError):
        factory(param([0.0]))


# ------------------------------------------------------------ schedulers
def lrs(sched, n):
    out = [sched.get_last_lr()[0]]
    for _ in range(n):
        sched.step()
        out.append(sched.get_last_lr()[0])
    return out


def make_opt(lr=1.0):
    return optim.SGD([param([0.0])], lr=lr)


def test_constant_and_polynomial():
    assert np.allclose(lrs(S.ConstantLR(make_opt(), 0.5, total_iters=2), 3), [0.5, 0.5, 1, 1])
    assert np.allclose(
        lrs(S.PolynomialLR(make_opt(), 4, power=2.0), 5), [1, 0.5625, 0.25, 0.0625, 0, 0]
    )
    with pytest.raises(ValueError):
        S.ConstantLR(make_opt(), factor=0)
    with pytest.raises(ValueError):
        S.PolynomialLR(make_opt(), total_iters=0)


def test_cosine_warm_restarts():
    c = lambda t, n: (1 + math.cos(math.pi * t / n)) / 2  # noqa: E731
    vals = lrs(S.CosineAnnealingWarmRestarts(make_opt(), T_0=2, T_mult=2), 7)
    assert np.allclose(vals, [1, c(1, 2), 1, c(1, 4), c(2, 4), c(3, 4), 1, c(1, 8)])
    same = lrs(S.CosineAnnealingWarmRestarts(make_opt(), T_0=3), 6)
    assert np.allclose(same[:3], same[3:6])  # T_mult=1: ciclos iguais
    with pytest.raises(ValueError):
        S.CosineAnnealingWarmRestarts(make_opt(), T_0=0)


def test_cyclic_lr_modes():
    tri = lrs(S.CyclicLR(make_opt(), 0.1, 1.0, step_size_up=2), 6)
    assert np.allclose(tri, [0.1, 0.55, 1.0, 0.55, 0.1, 0.55, 1.0])
    tri2 = lrs(S.CyclicLR(make_opt(), 0.1, 1.0, step_size_up=2, mode="triangular2"), 6)
    assert np.allclose(tri2[4:], [0.1, 0.325, 0.55])  # 2º ciclo com metade da amplitude
    exp = lrs(S.CyclicLR(make_opt(), 0.1, 1.0, step_size_up=2, mode="exp_range", gamma=0.5), 2)
    assert np.allclose(exp, [0.1, 0.1 + 0.9 * 0.5 * 0.5, 0.1 + 0.9 * 1.0 * 0.25])
    with pytest.raises(ValueError):
        S.CyclicLR(make_opt(), 0.1, 1.0, mode="sine")


def test_one_cycle_lr():
    vals = lrs(S.OneCycleLR(make_opt(), max_lr=1.0, total_steps=10, anneal_strategy="linear"), 9)
    assert np.isclose(vals[0], 0.04) and np.isclose(vals[1], 0.52) and np.isclose(vals[2], 1.0)
    assert np.isclose(vals[-1], 0.04 / 1e4) and all(np.diff(vals[2:]) < 0)
    sched = S.OneCycleLR(make_opt(), max_lr=1.0, total_steps=3)
    sched.step()
    sched.step()
    with pytest.raises(ValueError):
        sched.step()  # além de total_steps
    three = lrs(S.OneCycleLR(make_opt(), 1.0, 20, three_phase=True), 19)
    assert np.isclose(max(three), 1.0) and np.isclose(three[-1], 0.04 / 1e4)
    with pytest.raises(ValueError):
        S.OneCycleLR(make_opt(), 1.0, total_steps=1)
    with pytest.raises(ValueError):
        S.OneCycleLR(make_opt(), 1.0, 10, anneal_strategy="exp")


def test_sequential_warmup_then_cosine():
    opt = make_opt()
    warm = S.LinearLR(opt, start_factor=0.1, total_iters=2)
    cos = S.CosineAnnealingLR(opt, T_max=4)
    seq = S.SequentialLR(opt, [warm, cos], milestones=[2])
    vals = [seq.get_last_lr()[0]]
    for _ in range(5):
        seq.step()
        vals.append(seq.get_last_lr()[0])
    c = lambda t: (1 + math.cos(math.pi * t / 4)) / 2  # noqa: E731
    assert np.allclose(vals, [0.1, 0.55, c(0), c(1), c(2), c(3)])
    with pytest.raises(ValueError):
        S.SequentialLR(opt, [warm, cos], milestones=[])
    with pytest.raises(ValueError):
        S.SequentialLR(opt, [warm, S.StepLR(make_opt(), 1)], milestones=[2])


def test_scheduler_state_dict_legacy_and_initial_lr():
    opt = make_opt(0.4)
    sched = S.ExponentialLR(opt, 0.5)
    sched.step()
    assert opt.param_groups[0]["initial_lr"] == 0.4
    sched.load_state_dict({"last_epoch": 2, "base_lr": 0.4})  # formato antigo
    assert np.isclose(opt.lr, 0.1) and sched.base_lr == 0.4


def test_adafactor_rejects_bool_fractional_and_nonfinite_hyperparameters():
    p = param(np.ones((3, 3)))
    for kwargs in ({"min_dim_size_to_factor": True}, {"min_dim_size_to_factor": 1.5},
                   {"clip_threshold": float("nan")}, {"beta1": True},
                   {"scale_parameter": 1}, {"eps": (1e-30, float("inf"))}):
        with pytest.raises((TypeError, ValueError)):
            optim.Adafactor([p], **kwargs)
