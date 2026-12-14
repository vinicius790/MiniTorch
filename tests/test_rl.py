"""Aprendizado por reforço: ambientes, retornos/GAE, buffer e agentes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from minitorch import nn, rl


# -------------------------------------------------------------------- ambientes
def test_cartpole_dynamics_match_equations():
    env = rl.CartPole()
    s = np.array([0.1, -0.2, 0.05, 0.3])
    nxt = env.dynamics(s, 1)
    total = 1.1
    temp = (10.0 + 0.05 * 0.3**2 * math.sin(0.05)) / total
    th_acc = (9.8 * math.sin(0.05) - math.cos(0.05) * temp) / (
        0.5 * (4 / 3 - 0.1 * math.cos(0.05) ** 2 / total)
    )
    x_acc = temp - 0.05 * th_acc * math.cos(0.05) / total
    np.testing.assert_allclose(
        nxt, [0.1 - 0.004, -0.2 + 0.02 * x_acc, 0.05 + 0.006, 0.3 + 0.02 * th_acc]
    )


def test_cartpole_episode_semantics():
    env = rl.CartPole(max_steps=500)
    obs, _ = env.reset(seed=0)
    obs2, _ = rl.CartPole().reset(seed=0)
    np.testing.assert_array_equal(obs, obs2)
    assert np.all(np.abs(obs) <= 0.05) and env.observation_space.contains(obs)
    steps, done = 0, False
    while not done:  # sempre empurrar para a direita derruba o pêndulo
        obs, r, term, trunc, _ = env.step(1)
        steps += 1
        done = term or trunc
    assert term and not trunc and r == 1.0 and steps < 100
    with pytest.raises(RuntimeError):
        env.step(0)
    short = rl.CartPole(max_steps=3)
    short.reset(seed=1)
    for a in (0, 1, 0):
        *_, term, trunc, _ = short.step(a)
    assert trunc and not term
    with pytest.raises(ValueError):
        env.reset()
        env.step(2)


def test_gridworld_moves_rewards_and_shortest_path():
    env = rl.GridWorld(size=3, pits=[(1, 1)], step_reward=-0.1)
    s, _ = env.reset()
    assert s == 0
    s, r, term, *_ = env.step(0)  # bate na borda
    assert s == 0 and r == -0.1 and not term
    s, *_ = env.step(1)
    assert s == 1
    s, r, term, *_ = env.step(2)  # cai no buraco (1, 1)
    assert s == 4 and r == -1.0 and term
    env.reset()
    for a in (1, 1, 2):
        _, r, term, *_ = env.step(a)
    _, r, term, _, info = env.step(2)
    assert r == 1.0 and term and info["pos"] == (2, 2)
    assert env.shortest_path_length() == 4
    one = rl.GridWorld(size=3, obs_type="onehot")
    o, _ = one.reset()
    assert o.shape == (9,) and o[0] == 1.0
    blocked = rl.GridWorld(size=2, pits=[(0, 1), (1, 0)], goal=(1, 1))
    assert blocked.shortest_path_length() == -1


def test_gridworld_validation_and_slip():
    with pytest.raises(ValueError):
        rl.GridWorld(size=1)
    with pytest.raises(ValueError):
        rl.GridWorld(pits=[(0, 0)])
    with pytest.raises(ValueError):
        rl.GridWorld(goal=(9, 9))
    with pytest.raises(ValueError):
        rl.GridWorld(obs_type="pixels")
    with pytest.raises(ValueError):
        rl.GridWorld(slip=2.0)
    env = rl.GridWorld(size=5, slip=1.0)  # com slip total, toda ação é sorteada
    env.reset(seed=0)
    estados = []
    for _ in range(50):
        s, _, term, trunc, _ = env.step(1)
        estados.append(s)
        if term or trunc:  # episódio terminou (buraco/meta): reinicia, como manda o ambiente
            env.reset()
    assert all(0 <= s < 25 for s in estados)
    assert len(set(estados)) > 1  # se a ação fosse sempre 1, só haveria movimento para a direita


def test_spaces_and_vector_env():
    d = rl.Discrete(3)
    assert d.contains(2) and not d.contains(3) and repr(d) == "Discrete(3)"
    assert 0 <= d.sample(np.random.default_rng(0)) < 3
    b = rl.Box(-1.0, 1.0, (2,))
    assert b.contains(b.sample(np.random.default_rng(0))) and not b.contains(np.ones(3))
    assert "Box" in repr(b)
    with pytest.raises(ValueError):
        rl.Discrete(0)
    venv = rl.VectorEnv([lambda: rl.CartPole(max_steps=5) for _ in range(3)])
    obs = venv.reset(seed=0)
    assert obs.shape == (3, 4)
    for _ in range(5):
        obs, rews, terms, truncs, infos = venv.step([0, 1, 0])
    assert truncs.all() and all(i["episode_return"] == 5.0 for i in infos)
    assert all("final_obs" in i for i in infos)
    with pytest.raises(ValueError):
        rl.VectorEnv([])


# ------------------------------------------------------------- retornos e GAE
def test_discounted_returns():
    np.testing.assert_allclose(rl.discounted_returns([1, 1, 1], 0.5), [1.75, 1.5, 1.0])
    np.testing.assert_allclose(
        rl.discounted_returns([1, 1, 1], 0.5, dones=[0, 1, 0]), [1.5, 1.0, 1.0]
    )
    np.testing.assert_allclose(rl.discounted_returns([0, 0], 0.5, bootstrap=4.0), [1.0, 2.0])


def test_gae_matches_definition_and_reduces_to_returns():
    rng = np.random.default_rng(0)
    r, v = rng.normal(size=6), rng.normal(size=6)
    d = np.array([0, 0, 1, 0, 0, 0], dtype=float)
    last, g, lam = 0.7, 0.9, 0.8
    adv, ret = rl.compute_gae(r, v, d, last, g, lam)
    v_next = np.append(v[1:], last)
    delta = r + g * v_next * (1 - d) - v
    expected = np.zeros(6)
    for t in range(6):
        acc, w = 0.0, 1.0
        for k in range(t, 6):
            acc += w * delta[k]
            if d[k]:
                break
            w *= g * lam
        expected[t] = acc
    np.testing.assert_allclose(adv, expected)
    np.testing.assert_allclose(ret, adv + v)
    adv1, _ = rl.compute_gae(r, v, d, last, g, 1.0)  # λ = 1: retornos de Monte Carlo − V
    np.testing.assert_allclose(adv1 + v, rl.discounted_returns(r, g, d, bootstrap=last))
    batched, _ = rl.compute_gae(
        np.stack([r, r], 1),
        np.stack([v, v], 1),
        np.stack([d, d], 1),
        np.array([last, last]),
        g,
        lam,
    )
    np.testing.assert_allclose(batched[:, 1], adv)


def test_replay_buffer_is_circular():
    buf = rl.ReplayBuffer(3, (2,), rng=np.random.default_rng(0))
    with pytest.raises(RuntimeError):
        buf.sample(1)
    for i in range(5):
        buf.add(np.full(2, i), i % 2, float(i), np.full(2, i + 1), i == 4)
    assert len(buf) == 3 and set(buf.rewards.tolist()) == {2.0, 3.0, 4.0}
    batch = buf.sample(8)
    assert batch["obs"].shape == (8, 2) and batch["actions"].dtype == np.int64
    np.testing.assert_allclose(batch["next_obs"], batch["obs"] + 1)
    with pytest.raises(ValueError):
        rl.ReplayBuffer(0, (1,))


# ---------------------------------------------------------------------- agentes
def test_q_learning_finds_shortest_path():
    env = rl.GridWorld(size=4, pits=[(1, 1), (2, 2)])
    q, returns = rl.q_learning(env, episodes=300, epsilon=0.2, seed=0)
    steps = 0
    s, _ = env.reset()
    policy = rl.greedy_policy(q)
    done = False
    while not done:
        s, r, term, trunc, _ = env.step(policy(s))
        steps += 1
        done = term or trunc
    assert r == 1.0 and steps == env.shortest_path_length()
    mean, _ = rl.evaluate(env, policy, episodes=3)
    assert mean > 0.9


def _mlp(n_in, n_out, seed=0, hidden=32):
    rng = np.random.default_rng(seed)
    return nn.Sequential(
        nn.Linear(n_in, hidden, rng=rng), nn.Tanh(), nn.Linear(hidden, n_out, rng=rng)
    )


def test_reinforce_learns_gridworld():
    env = rl.GridWorld(size=4, obs_type="onehot", max_steps=30)
    # baseline aprendido V(s): robusto (padronizar o retorno de cada episódio é mais ruidoso)
    agent = rl.REINFORCE(
        _mlp(16, 4), baseline=_mlp(16, 1, seed=1), lr=0.02, gamma=0.95, rng=np.random.default_rng(0)
    )
    seen = []
    returns = agent.train(env, 250, seed=0, callback=lambda ep, ret: seen.append(ret))
    assert len(seen) == 250
    assert np.mean(returns[-30:]) > 0.85
    obs, _ = env.reset()
    assert agent.act(obs, greedy=True) in (1, 2)  # direita ou baixo a partir de (0, 0)


def test_reinforce_mean_baseline_with_entropy_and_validation():
    env = rl.GridWorld(size=4, obs_type="onehot", max_steps=50)
    agent = rl.REINFORCE(
        _mlp(16, 4), entropy_coef=0.02, lr=0.02, gamma=0.95, rng=np.random.default_rng(0)
    )
    returns = agent.train(env, 250, seed=0)
    assert np.mean(returns[-20:]) > 0.85
    none = rl.REINFORCE(_mlp(16, 4), baseline="none", rng=np.random.default_rng(1))
    none.train(env, 5, seed=0)
    with pytest.raises(ValueError):
        rl.REINFORCE(_mlp(9, 4), baseline="median")


@pytest.mark.parametrize("double", [True, False])
def test_dqn_solves_gridworld(double):
    env = rl.GridWorld(size=4, obs_type="onehot", max_steps=30, pits=[(1, 1)])
    agent = rl.DQN(
        _mlp(16, 4, hidden=32),
        n_actions=4,
        obs_shape=(16,),
        lr=3e-3,
        gamma=0.95,
        batch_size=32,
        learning_starts=100,
        target_update=100,
        epsilon=(1.0, 0.05, 1500),
        double=double,
        rng=np.random.default_rng(0),
    )
    agent.train(env, 2500, seed=0)
    assert agent.epsilon() == pytest.approx(0.05) and agent.losses
    mean, _ = rl.evaluate(env, lambda o: agent.act(o, epsilon=0.0), episodes=3)
    assert mean == pytest.approx(1.0 - 0.01 * (env.shortest_path_length() - 1))


def test_a2c_learns_gridworld_with_vector_env():
    venv = rl.VectorEnv(
        [lambda: rl.GridWorld(size=4, obs_type="onehot", max_steps=20) for _ in range(8)]
    )
    agent = rl.A2C(
        _mlp(16, 4), _mlp(16, 1, seed=1), lr=5e-3, n_steps=8, rng=np.random.default_rng(0)
    )
    finished = agent.train(venv, 150, seed=0)
    assert len(finished) > 50 and np.mean(finished[-20:]) > 0.85
    obs = venv.reset(seed=0)
    assert agent.act(obs, greedy=True).shape == (8,)


def test_bandit_strategies_have_sublinear_regret():
    bandit = rl.MultiArmedBandit(k=5, seed=3)
    with pytest.raises(ValueError):
        bandit.pull(9)
    regrets = {}
    for strat in ("epsilon", "ucb", "thompson"):
        out = rl.run_bandit(rl.MultiArmedBandit(k=5, seed=3), steps=3000, strategy=strat, seed=0)
        regrets[strat] = out["regret"][-1]
        assert out["counts"].argmax() == bandit.best_arm
    gap = np.sort(bandit.means)[-1] - bandit.means.mean()
    assert all(r < 0.2 * gap * 3000 for r in regrets.values())  # muito melhor que aleatório
    with pytest.raises(ValueError):
        rl.run_bandit(bandit, strategy="greedy")
    with pytest.raises(ValueError):
        rl.MultiArmedBandit(k=1)
