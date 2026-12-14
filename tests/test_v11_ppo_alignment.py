"""Testes de PPO e perdas de alinhamento por preferência (DPO, IPO, SimPO, ORPO)."""

from __future__ import annotations

import numpy as np
import pytest

from minitorch import Tensor
from minitorch.alignment import dpo_loss, ipo_loss, orpo_loss, sequence_log_probs, simpo_loss
from minitorch.autograd import gradcheck
from minitorch.rl.envs import CartPole
from minitorch.rl.ppo import PPO


def test_alignment_losses_gradcheck():
    rng = np.random.default_rng(42)
    logits = Tensor(rng.standard_normal((2, 4, 5)), requires_grad=True)
    labels = np.array([[0, 1, 2, 3], [4, 2, 1, 0]], dtype=np.int64)
    mask = np.array([[0, 1, 1, 1], [0, 0, 1, 1]], dtype=np.float64)
    assert gradcheck(lambda l: sequence_log_probs(l, labels, mask, average_log_prob=True), [logits])

    pc = Tensor(np.array([-1.2, -0.8]), requires_grad=True)
    pr = Tensor(np.array([-1.5, -1.1]), requires_grad=True)
    rc = Tensor(np.array([-1.3, -0.9]))
    rr = Tensor(np.array([-1.4, -1.0]))
    assert gradcheck(lambda a, b: dpo_loss(a, b, rc, rr, beta=0.2, label_smoothing=0.05)[0], [pc, pr])
    assert gradcheck(lambda a, b: ipo_loss(a, b, rc, rr, tau=0.2), [pc, pr])
    assert gradcheck(lambda a, b: simpo_loss(a, b, beta=1.5, gamma=0.3), [pc, pr])
    sft = Tensor(np.array(0.9), requires_grad=True)
    assert gradcheck(lambda s, a, b: orpo_loss(s, a, b, lambd=0.2), [sft, pc, pr])


def test_dpo_margin_increases_after_step():
    pc = Tensor(np.array([-2.0, -1.8]), requires_grad=True)
    pr = Tensor(np.array([-1.5, -1.4]), requires_grad=True)
    rc = Tensor(np.array([-1.7, -1.7]))
    rr = Tensor(np.array([-1.7, -1.7]))
    loss0, r_c0, r_r0 = dpo_loss(pc, pr, rc, rr, beta=0.5)
    loss0.backward()
    pc_next = Tensor(pc.data - 0.5 * pc.grad)
    pr_next = Tensor(pr.data - 0.5 * pr.grad)
    _, r_c1, r_r1 = dpo_loss(pc_next, pr_next, rc, rr, beta=0.5)
    assert float((r_c1.data - r_r1.data).mean()) > float((r_c0.data - r_r0.data).mean())


def test_ppo_train_and_update():
    env = CartPole()
    agent = PPO(obs_dim=4, n_actions=2, hidden=16, lr=3e-3, update_epochs=2, minibatch_size=16, rng=np.random.default_rng(0))
    w_before = agent.actor[0].weight.data.copy()
    returns = agent.train(env, iterations=3, rollout_steps=32)
    assert len(returns) >= 1 and all(np.isfinite(r) for r in returns)
    assert not np.allclose(w_before, agent.actor[0].weight.data)


def test_ppo_and_alignment_validation():
    with pytest.raises(ValueError):
        PPO(obs_dim=4, n_actions=1)
    with pytest.raises(ValueError):
        dpo_loss(Tensor([-1.0]), Tensor([-1.0]), Tensor([-1.0]), Tensor([-1.0]), beta=0.0)
