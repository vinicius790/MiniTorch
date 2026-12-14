"""Otimizadores (contra fórmulas de referência) e schedulers de learning rate."""

from __future__ import annotations

import math

import numpy as np
import pytest

import minitorch as mt
from minitorch import nn, optim
from minitorch.optim import lr_scheduler as S


def param(values):
    return nn.Parameter(np.array(values, dtype=float))


def run_steps(opt, p, grads):
    out = []
    for g in grads:
        p.grad = np.array(g, dtype=float)
        opt.step()
        out.append(p.data.copy())
    return out


# -------------------------------------------------------- fórmulas exatas
def test_sgd_plain_weight_decay_nesterov_dampening():
    p = param([1.0])
    run_steps(optim.SGD([p], lr=0.1, weight_decay=0.5), p, [[1.0]])
    assert np.allclose(p.data, 1.0 - 0.1 * (1.0 + 0.5))
    p = param([1.0])
    traj = run_steps(optim.SGD([p], lr=0.1, momentum=0.9, nesterov=True), p, [[1.0], [1.0]])
    # passo 1: b=1, d=1+0.9·1=1.9 ; passo 2: b=0.9+1=1.9, d=1+0.9·1.9=2.71
    assert np.allclose(traj, [[1.0 - 0.19], [1.0 - 0.19 - 0.271]])
    p = param([0.0])
    traj = run_steps(optim.SGD([p], lr=1.0, momentum=0.5, dampening=0.5), p, [[1.0], [1.0]])
    # passo 1: b=g=1 (sem dampening) ; passo 2: b=0.5·1 + 0.5·1 = 1
    assert np.allclose(traj, [[-1.0], [-2.0]])
    with pytest.raises(ValueError):
        optim.SGD([param([0.0])], nesterov=True)


def test_adam_matches_reference_and_amsgrad():
    g_seq = [[0.5], [-1.0], [0.25]]
    p = param([1.0])
    traj = run_steps(optim.Adam([p], lr=0.1), p, g_seq)
    m = v = 0.0
    theta = 1.0
    ref = []
    for t, (g,) in enumerate(g_seq, start=1):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        theta -= 0.1 * (m / (1 - 0.9**t)) / (math.sqrt(v / (1 - 0.999**t)) + 1e-8)
        ref.append(theta)
    assert np.allclose(np.ravel(traj), ref)
    p2 = param([1.0])
    opt = optim.Adam([p2], lr=0.1, amsgrad=True)
    run_steps(opt, p2, [[10.0], [0.1]])
    # v após o passo 1 = 0.001·10² = 0.1 e após o passo 2 ≈ 0.0999: o máximo fica em 0.1
    assert np.allclose(opt.state[0]["max_exp_avg_sq"], 0.1)
    assert opt.state[0]["exp_avg_sq"] < 0.1
    assert optim.Adam([param([0.0])]).beta1 == 0.9


def test_adamw_decouples_weight_decay():
    p = param([4.0])
    opt = optim.AdamW([p], lr=0.1, weight_decay=0.5)
    run_steps(opt, p, [[0.0]])  # gradiente zero: só o decaimento atua
    assert np.allclose(p.data, 4.0 * (1 - 0.1 * 0.5))  # 3.8
    q = param([4.0])
    run_steps(optim.Adam([q], lr=0.1, weight_decay=0.5), q, [[0.0]])
    # L2 acoplado vira gradiente (0.5·4 = 2) e é normalizado pelo Adam: passo ≈ lr
    assert np.allclose(q.data, 3.9)


def test_rmsprop_and_adagrad_reference():
    p = param([1.0])
    run_steps(optim.RMSprop([p], lr=0.1, alpha=0.9), p, [[2.0]])
    v = 0.1 * 4.0
    assert np.allclose(p.data, 1.0 - 0.1 * 2.0 / (math.sqrt(v) + 1e-8))
    p = param([1.0])
    run_steps(optim.RMSprop([p], lr=0.1, alpha=0.9, centered=True, momentum=0.5), p, [[2.0]])
    gavg = 0.1 * 2.0
    den = math.sqrt(v - gavg**2) + 1e-8
    assert np.allclose(p.data, 1.0 - 0.1 * (2.0 / den))
    p = param([1.0])
    run_steps(optim.Adagrad([p], lr=0.5, lr_decay=0.1), p, [[2.0], [2.0]])
    s1, s2 = 4.0, 8.0
    ref = 1.0 - 0.5 * 2.0 / math.sqrt(s1) - (0.5 / 1.1) * 2.0 / math.sqrt(s2)
    assert np.allclose(p.data, ref)


@pytest.mark.parametrize(
    "make",
    [
        lambda ps: optim.SGD(ps, lr=0.1, momentum=0.9),
        lambda ps: optim.Adam(ps, lr=0.1),
        lambda ps: optim.AdamW(ps, lr=0.1, weight_decay=0.0),
        lambda ps: optim.RMSprop(ps, lr=0.05),
        lambda ps: optim.Adagrad(ps, lr=0.5),
    ],
)
def test_all_optimizers_minimize_a_quadratic(make):
    target = np.array([3.0, -2.0])
    p = param([0.0, 0.0])
    opt = make([p])
    for _ in range(300):
        opt.zero_grad()
        p.grad = 2 * (p.data - target)  # ∇ ||p - alvo||²
        opt.step()
    assert np.allclose(p.data, target, atol=0.05), type(opt).__name__


def test_params_without_grad_are_skipped_and_duplicates_warn():
    a, b = param([1.0]), param([1.0])
    opt = optim.Adam([a, b], lr=0.1)
    a.grad = np.array([1.0])
    opt.step()
    assert b.data[0] == 1.0 and a.data[0] != 1.0
    with pytest.warns(UserWarning):
        optim.SGD([a, a], lr=0.1)
    with pytest.raises(TypeError):
        optim.SGD([np.zeros(2)], lr=0.1)
    with pytest.raises(ValueError):
        optim.Adam([a], betas=(1.0, 0.9))


def test_zero_grad_modes():
    p = param([1.0])
    opt = optim.SGD([p], lr=0.1)
    p.grad = np.array([5.0])
    opt.zero_grad(set_to_none=False)
    assert np.allclose(p.grad, 0.0)
    opt.zero_grad()
    assert p.grad is None


def test_optimizer_state_dict_roundtrip():
    p = param([1.0, 2.0])
    opt = optim.Adam([p], lr=0.01, betas=(0.8, 0.9), amsgrad=True)
    run_steps(opt, p, [[1.0, -1.0], [0.5, 0.5]])
    sd = opt.state_dict()
    q = param(p.data.copy())
    opt2 = optim.Adam([q], lr=0.5)
    opt2.load_state_dict(sd)
    assert opt2.lr == 0.01 and opt2.betas == (0.8, 0.9) and opt2.amsgrad is True
    assert opt2.state[0]["step"] == 2
    run_steps(opt, p, [[0.3, 0.3]])
    run_steps(opt2, q, [[0.3, 0.3]])
    assert np.allclose(p.data, q.data)  # continua exatamente de onde parou
    bad = dict(sd)
    bad["state.0.exp_avg"] = np.zeros(5)
    with pytest.raises(ValueError):
        opt2.load_state_dict(bad)
    assert "Adam(lr=0.01" in repr(opt2)


# ----------------------------------------------------------------- schedulers
def lrs(sched, n):
    """lr do primeiro grupo nos passos 0..n (get_last_lr devolve uma lista por grupo)."""
    out = [sched.get_last_lr()[0]]
    for _ in range(n):
        sched.step()
        out.append(sched.get_last_lr()[0])
    return out


def make_opt(lr=1.0):
    return optim.SGD([param([0.0])], lr=lr)


def test_step_multistep_exponential():
    assert np.allclose(lrs(S.StepLR(make_opt(), 2, gamma=0.5), 5), [1, 1, 0.5, 0.5, 0.25, 0.25])
    assert np.allclose(
        lrs(S.MultiStepLR(make_opt(), [1, 3], gamma=0.1), 4), [1, 0.1, 0.1, 0.01, 0.01]
    )
    assert np.allclose(lrs(S.ExponentialLR(make_opt(), 0.5), 3), [1, 0.5, 0.25, 0.125])


def test_cosine_linear_lambda():
    vals = lrs(S.CosineAnnealingLR(make_opt(), T_max=4, eta_min=0.0), 4)
    assert np.allclose(
        vals, [1.0, (1 + math.cos(math.pi / 4)) / 2, 0.5, (1 + math.cos(3 * math.pi / 4)) / 2, 0.0]
    )
    assert np.allclose(
        lrs(S.LinearLR(make_opt(), 0.25, 1.0, total_iters=3), 4), [0.25, 0.5, 0.75, 1.0, 1.0]
    )
    assert np.allclose(lrs(S.LambdaLR(make_opt(2.0), lambda e: 1 / (e + 1)), 2), [2.0, 1.0, 2 / 3])
    with pytest.raises(ValueError):
        S.StepLR(make_opt(), 0)
    with pytest.raises(TypeError):
        S.StepLR(object(), 1)  # type: ignore[arg-type]


def test_scheduler_changes_optimizer_and_state_dict():
    opt = make_opt(0.1)
    sched = S.StepLR(opt, 1, gamma=0.5)
    sched.step()
    assert np.isclose(opt.lr, 0.05)
    state = sched.state_dict()
    opt2 = make_opt(0.1)
    sched2 = S.StepLR(opt2, 1, gamma=0.5)
    sched2.load_state_dict(state)
    assert np.isclose(opt2.lr, 0.05) and "StepLR" in repr(sched2)


def test_reduce_on_plateau():
    opt = make_opt(1.0)
    sched = S.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1, cooldown=1, min_lr=0.2)
    for metric in [1.0, 0.9, 0.95, 0.96]:  # 2 épocas ruins (> patience=1) → reduz
        sched.step(metric)
    assert np.isclose(opt.lr, 0.5)
    for metric in [0.97, 0.98, 0.99, 1.0, 1.1, 1.2, 1.3, 1.4]:
        sched.step(metric)
    assert np.isclose(opt.lr, 0.2)  # nunca abaixo de min_lr
    st = sched.state_dict()
    sched2 = S.ReduceLROnPlateau(make_opt(), mode="max")
    sched2.load_state_dict(st)
    assert sched2.best == sched.best and sched.get_last_lr() == [opt.lr]
    with pytest.raises(ValueError):
        S.ReduceLROnPlateau(opt, factor=1.5)


def test_optimizer_state_restore_is_atomic_and_validates_parameter_index_map():
    p1, p2 = param([1.0]), param([2.0])
    opt = optim.Adam([p1, p2], lr=0.01)
    p1.grad = np.array([0.5])
    p2.grad = np.array([-0.25])
    opt.step()
    original = opt.state_dict()
    before_groups = [{key: value for key, value in group.items() if key != "params"}
                     for group in opt.param_groups]
    before_state = opt.state_dict()

    bad_order = dict(original)
    bad_order["group.0.params"] = np.array([99, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="ordem/identidade"):
        opt.load_state_dict(bad_order)

    bad_hyperparameter = dict(original)
    bad_hyperparameter["group.0.lr"] = np.asarray(np.nan)
    with pytest.raises(ValueError, match="finito"):
        opt.load_state_dict(bad_hyperparameter)

    bad_state = dict(original)
    bad_state["state.0.exp_avg"] = np.zeros(9)
    with pytest.raises(ValueError, match="shape"):
        opt.load_state_dict(bad_state)

    after_state = opt.state_dict()
    assert before_groups == [
        {key: value for key, value in group.items() if key != "params"}
        for group in opt.param_groups
    ]
    assert before_state.keys() == after_state.keys()
    for key in before_state:
        np.testing.assert_array_equal(before_state[key], after_state[key])


def test_optimizer_rejects_nonfinite_learning_rate_and_invalid_dampening():
    p = param([1.0])
    with pytest.raises(ValueError, match="finito"):
        optim.SGD([p], lr=float("nan"))
    with pytest.raises(ValueError, match="finito"):
        optim.Adam([p], betas=(0.9, float("inf")))
    with pytest.raises(ValueError, match="dampening"):
        optim.SGD([p], dampening=-0.1)
    with pytest.raises(ValueError, match="dampening"):
        optim.SGD([p], dampening=1.1)
    opt = optim.SGD([p], lr=0.1)
    with pytest.raises(ValueError, match="finito"):
        opt.lr = float("inf")


def test_adafactor_optimizer_state_is_json_npz_safe(tmp_path):
    p = param(np.ones((3, 4)))
    opt = optim.Adafactor([p], lr=0.01)
    p.grad = np.ones_like(p.data)
    opt.step()
    path = mt.save(opt.state_dict(), tmp_path / "adafactor-state.npz")
    loaded = mt.load(path)
    q = param(p.data.copy())
    restored = optim.Adafactor([q], lr=0.5, beta1=0.9)
    restored.load_state_dict(loaded)
    assert restored.beta1 is None
    np.testing.assert_allclose(restored.state[0]["exp_avg_sq_row"], opt.state[0]["exp_avg_sq_row"])


def test_lbfgs_rejects_infinite_tolerances_and_unknown_line_search_aliases():
    p = param([1.0])
    with pytest.raises(ValueError, match="tolerance_grad"):
        optim.LBFGS([p], tolerance_grad=float("nan"))
    with pytest.raises(ValueError, match="line_search_fn"):
        optim.LBFGS([p], line_search_fn="backtracking")
