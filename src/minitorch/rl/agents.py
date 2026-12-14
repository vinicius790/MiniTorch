"""Agentes de RL: Q-learning tabular, REINFORCE, DQN (Double DQN) e A2C, além de
estratégias para bandits (ε-guloso, UCB1, Thompson).

Todos os agentes com redes usam ``minitorch.nn``/``optim``: a política e os
valores são ``Module`` comuns, treinados pelo autograd.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from minitorch import functional as F
from minitorch.distributions import Categorical
from minitorch.nn.module import Module
from minitorch.nn.utils import clip_grad_norm_
from minitorch.optim import Adam
from minitorch.optim.optimizer import Optimizer
from minitorch.rl.core import ReplayBuffer, compute_gae, discounted_returns
from minitorch.rl.envs import Env, MultiArmedBandit, VectorEnv
from minitorch.tensor import Tensor, no_grad

__all__ = [
    "q_learning",
    "greedy_policy",
    "evaluate",
    "REINFORCE",
    "DQN",
    "A2C",
    "run_bandit",
]


def _obs_array(obs: Any) -> np.ndarray:
    return np.atleast_1d(np.asarray(obs, dtype=np.float64))


# ===================================================================== tabular
def q_learning(
    env: Env,
    episodes: int = 500,
    alpha: float = 0.5,
    gamma: float = 0.99,
    epsilon: float = 0.1,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, List[float]]:
    """Q-learning tabular (Watkins, 1989) para observações discretas (índices).

    ``Q(s,a) ← Q(s,a) + α [r + γ·max_a' Q(s',a') − Q(s,a)]`` com exploração ε-gulosa.
    Devolve a tabela Q (estados × ações) e o retorno de cada episódio.
    """
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    rng = np.random.default_rng(seed)
    q = np.zeros((n_states, n_actions))
    returns: List[float] = []
    for ep in range(episodes):
        s, _ = env.reset(seed=None if seed is None else seed + ep)
        total, done = 0.0, False
        while not done:
            a = int(rng.integers(n_actions)) if rng.random() < epsilon else int(np.argmax(q[s]))
            s2, r, term, trunc, _ = env.step(a)
            target = r + (0.0 if term else gamma * q[s2].max())
            q[s, a] += alpha * (target - q[s, a])
            s, total, done = s2, total + r, term or trunc
        returns.append(total)
    return q, returns


def greedy_policy(q: np.ndarray) -> Callable[[Any], int]:
    """Política gulosa a partir de uma tabela Q."""
    return lambda s: int(np.argmax(q[int(s)]))


def evaluate(
    env: Env, policy: Callable[[Any], int], episodes: int = 10, seed: Optional[int] = None
) -> Tuple[float, float]:
    """Retorno médio e desvio de ``episodes`` episódios com a política dada."""
    totals = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=None if seed is None else seed + ep)
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, _ = env.step(policy(obs))
            total, done = total + r, term or trunc
        totals.append(total)
    return float(np.mean(totals)), float(np.std(totals))


# =================================================================== REINFORCE
class REINFORCE:
    """Gradiente de política de Monte Carlo (Williams, 1992).

    ``∇J ≈ Σ_t ∇log π(a_t|s_t) · (G_t − b)``. Com ``baseline="mean"`` os retornos
    do episódio são padronizados (reduz a variância sem introduzir viés); com um
    ``Module`` de valor, ``b = V(s_t)`` é aprendido por regressão.
    """

    def __init__(
        self,
        policy: Module,
        lr: float = 1e-2,
        gamma: float = 0.99,
        baseline: Union[str, Module] = "mean",
        entropy_coef: float = 0.0,
        optimizer: Optional[Optimizer] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        if isinstance(baseline, str) and baseline not in ("mean", "none"):
            raise ValueError("baseline deve ser 'mean', 'none' ou um Module de valor")
        self.policy, self.gamma, self.baseline = policy, gamma, baseline
        self.entropy_coef = entropy_coef
        params = list(policy.parameters())
        if isinstance(baseline, Module):
            params += list(baseline.parameters())
        self.optimizer = optimizer if optimizer is not None else Adam(params, lr=lr)
        self.rng = rng if rng is not None else np.random.default_rng()

    def act(self, obs: Any, greedy: bool = False) -> int:
        with no_grad():
            logits = self.policy(Tensor(_obs_array(obs)[None, :])).data[0]
        if greedy:
            return int(np.argmax(logits))
        return int(Categorical(logits=logits).sample(rng=self.rng).item())

    def update(self, observations: np.ndarray, actions: np.ndarray, rewards: np.ndarray) -> float:
        """Um passo de gradiente com um episódio completo; devolve a perda."""
        returns = discounted_returns(rewards, self.gamma)
        obs = Tensor(observations)
        dist = Categorical(logits=self.policy(obs))
        logp = dist.log_prob(actions)
        loss_value: Optional[Tensor] = None
        if isinstance(self.baseline, Module):
            values = self.baseline(obs).reshape(-1)
            adv = returns - values.data
            loss_value = F.mse_loss(values, Tensor(returns))
        elif self.baseline == "mean":
            adv = (returns - returns.mean()) / (returns.std() + 1e-8)
        else:
            adv = returns
        loss = -(logp * Tensor(adv)).mean()
        if self.entropy_coef:
            loss = loss - self.entropy_coef * dist.entropy().mean()
        if loss_value is not None:
            loss = loss + loss_value
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def train(
        self,
        env: Env,
        episodes: int,
        seed: Optional[int] = None,
        callback: Optional[Callable[[int, float], None]] = None,
    ) -> List[float]:
        returns: List[float] = []
        for ep in range(episodes):
            obs, _ = env.reset(seed=None if seed is None else seed + ep)
            o_list, a_list, r_list, done = [], [], [], False
            while not done:
                a = self.act(obs)
                nxt, r, term, trunc, _ = env.step(a)
                o_list.append(_obs_array(obs))
                a_list.append(a)
                r_list.append(r)
                obs, done = nxt, term or trunc
            self.update(np.stack(o_list), np.array(a_list), np.array(r_list))
            returns.append(float(sum(r_list)))
            if callback is not None:
                callback(ep, returns[-1])
        return returns


# ========================================================================= DQN
class DQN:
    """Deep Q-Network (Mnih et al., 2015) com replay, rede-alvo e Double DQN.

    Alvo: ``r + γ(1 − d)·Q_alvo(s', argmax_a Q(s', a))`` (Double, van Hasselt et
    al., 2016) ou ``max_a Q_alvo(s', a)``; perda de Huber; ε decai linearmente.
    """

    def __init__(
        self,
        q_net: Module,
        n_actions: int,
        obs_shape: Tuple[int, ...],
        lr: float = 1e-3,
        gamma: float = 0.99,
        buffer_size: int = 10_000,
        batch_size: int = 64,
        learning_starts: int = 200,
        train_freq: int = 1,
        target_update: int = 200,
        epsilon: Tuple[float, float, int] = (1.0, 0.05, 2000),
        double: bool = True,
        max_grad_norm: Optional[float] = 10.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.q_net = q_net
        self.target_net = copy.deepcopy(q_net)
        for p in self.target_net.parameters():
            p.requires_grad = False
        self.n_actions, self.gamma = n_actions, gamma
        self.batch_size, self.learning_starts = batch_size, learning_starts
        self.train_freq, self.target_update = train_freq, target_update
        self.eps_start, self.eps_end, self.eps_steps = epsilon
        self.double, self.max_grad_norm = double, max_grad_norm
        self.rng = rng if rng is not None else np.random.default_rng()
        self.buffer = ReplayBuffer(buffer_size, obs_shape, self.rng)
        self.optimizer = Adam(q_net.parameters(), lr=lr)
        self.steps = 0
        self.losses: List[float] = []

    def epsilon(self) -> float:
        frac = min(1.0, self.steps / max(1, self.eps_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, obs: Any, epsilon: Optional[float] = None) -> int:
        eps = self.epsilon() if epsilon is None else epsilon
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))
        with no_grad():
            return int(np.argmax(self.q_net(Tensor(_obs_array(obs)[None, :])).data[0]))

    def sync_target(self) -> None:
        self.target_net.load_state_dict(self.q_net.state_dict())

    def learn_step(self) -> float:
        batch = self.buffer.sample(self.batch_size)
        with no_grad():
            next_target = self.target_net(Tensor(batch["next_obs"])).data
            if self.double:
                best = np.argmax(self.q_net(Tensor(batch["next_obs"])).data, axis=1)
                next_q = next_target[np.arange(self.batch_size), best]
            else:
                next_q = next_target.max(axis=1)
        target = batch["rewards"] + self.gamma * (1.0 - batch["dones"]) * next_q
        q = self.q_net(Tensor(batch["obs"])).gather(1, batch["actions"][:, None]).reshape(-1)
        loss = F.huber_loss(q, Tensor(target))
        self.optimizer.zero_grad()
        loss.backward()
        if self.max_grad_norm is not None:
            clip_grad_norm_(self.q_net.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return loss.item()

    def train(self, env: Env, total_steps: int, seed: Optional[int] = None) -> List[float]:
        """Interage por ``total_steps`` passos; devolve o retorno de cada episódio completo."""
        returns: List[float] = []
        obs, _ = env.reset(seed=seed)
        total = 0.0
        for _ in range(total_steps):
            a = self.act(obs)
            nxt, r, term, trunc, _ = env.step(a)
            self.buffer.add(_obs_array(obs), a, r, _obs_array(nxt), term)
            total += r
            self.steps += 1
            obs = nxt
            if term or trunc:
                returns.append(total)
                total = 0.0
                obs, _ = env.reset()
            if self.steps >= self.learning_starts and self.steps % self.train_freq == 0:
                self.losses.append(self.learn_step())
            if self.steps % self.target_update == 0:
                self.sync_target()
        return returns


# ========================================================================= A2C
class A2C:
    """Advantage Actor-Critic síncrono com ambientes vetorizados e GAE.

    A cada ``n_steps`` passos em ``N`` ambientes: vantagens por GAE, perda
    ``−log π·A + c_v·(V − R)² − c_e·H(π)`` e um passo de gradiente.
    """

    def __init__(
        self,
        actor: Module,
        critic: Module,
        lr: float = 3e-3,
        gamma: float = 0.99,
        lam: float = 0.95,
        n_steps: int = 8,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: Optional[float] = 0.5,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.actor, self.critic = actor, critic
        self.gamma, self.lam, self.n_steps = gamma, lam, n_steps
        self.entropy_coef, self.value_coef, self.max_grad_norm = (
            entropy_coef,
            value_coef,
            max_grad_norm,
        )
        self.params = list(actor.parameters()) + list(critic.parameters())
        self.optimizer = Adam(self.params, lr=lr)
        self.rng = rng if rng is not None else np.random.default_rng()

    def act(self, obs: np.ndarray, greedy: bool = False) -> np.ndarray:
        with no_grad():
            logits = self.actor(Tensor(np.atleast_2d(obs))).data
        if greedy:
            return np.argmax(logits, axis=1)
        return Categorical(logits=logits).sample(rng=self.rng).data

    def train(self, env: VectorEnv, updates: int, seed: Optional[int] = None) -> List[float]:
        """Roda ``updates`` atualizações; devolve os retornos dos episódios concluídos."""
        finished: List[float] = []
        obs = env.reset(seed=seed)
        for _ in range(updates):
            buf_obs, buf_act, buf_rew, buf_done = [], [], [], []
            for _ in range(self.n_steps):
                actions = self.act(obs)
                nxt, rews, terms, truncs, infos = env.step(actions)
                rews = rews.astype(np.float64)
                for i, info in enumerate(infos):
                    if "episode_return" in info:
                        finished.append(info["episode_return"])
                    if truncs[i] and not terms[i]:  # corte por tempo: bootstrap com V(s_final)
                        with no_grad():
                            v_final = self.critic(Tensor(info["final_obs"][None, :])).data.item()
                        rews[i] += self.gamma * v_final
                buf_obs.append(obs)
                buf_act.append(actions)
                buf_rew.append(rews)
                buf_done.append(terms | truncs)
                obs = nxt
            obs_arr = np.stack(buf_obs)  # (T, N, ...)
            t_len, n_env = obs_arr.shape[:2]
            flat_obs = Tensor(obs_arr.reshape((t_len * n_env,) + obs_arr.shape[2:]))
            values = self.critic(flat_obs).reshape(t_len, n_env)
            with no_grad():
                last_v = self.critic(Tensor(obs)).data.reshape(-1)
            adv, ret = compute_gae(
                np.stack(buf_rew), values.data, np.stack(buf_done), last_v, self.gamma, self.lam
            )
            dist = Categorical(logits=self.actor(flat_obs))
            logp = dist.log_prob(np.stack(buf_act).reshape(-1))
            adv_flat = adv.reshape(-1)
            adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)
            policy_loss = -(logp * Tensor(adv_flat)).mean()
            value_loss = F.mse_loss(values.reshape(-1), Tensor(ret.reshape(-1)))
            loss = (
                policy_loss
                + self.value_coef * value_loss
                - self.entropy_coef * dist.entropy().mean()
            )
            self.optimizer.zero_grad()
            loss.backward()
            if self.max_grad_norm is not None:
                clip_grad_norm_(self.params, self.max_grad_norm)
            self.optimizer.step()
        return finished


# ===================================================================== bandits
def run_bandit(
    bandit: MultiArmedBandit,
    steps: int = 1000,
    strategy: str = "ucb",
    epsilon: float = 0.1,
    c: float = 2.0,
    seed: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Joga ``steps`` rodadas com ``"epsilon"`` (ε-guloso), ``"ucb"`` (UCB1,
    Auer et al., 2002) ou ``"thompson"`` (amostragem de Thompson gaussiana).

    Devolve recompensas, braços escolhidos e o **arrependimento** acumulado
    (``Σ μ* − μ_{a_t}``), que cresce O(log T) nas boas estratégias.
    """
    if strategy not in ("epsilon", "ucb", "thompson"):
        raise ValueError("strategy deve ser 'epsilon', 'ucb' ou 'thompson'")
    rng = np.random.default_rng(seed)
    k = bandit.k
    counts = np.zeros(k)
    sums = np.zeros(k)
    rewards = np.zeros(steps)
    arms = np.zeros(steps, dtype=np.int64)
    for t in range(steps):
        means = np.divide(sums, counts, out=np.zeros(k), where=counts > 0)
        if strategy == "epsilon":
            a = int(rng.integers(k)) if rng.random() < epsilon or t < k else int(np.argmax(means))
        elif strategy == "ucb":
            if t < k:
                a = t
            else:
                a = int(np.argmax(means + np.sqrt(c * math.log(t + 1) / counts)))
        else:  # posterior N(média, 1/(n+1)) com prior N(0, 1)
            post_mean = sums / (counts + 1.0)
            a = int(np.argmax(rng.normal(post_mean, 1.0 / np.sqrt(counts + 1.0))))
        r = bandit.pull(a)
        counts[a] += 1
        sums[a] += r
        rewards[t], arms[t] = r, a
    regret = np.cumsum(bandit.means.max() - bandit.means[arms])
    return {"rewards": rewards, "arms": arms, "regret": regret, "counts": counts}
