"""Agente PPO (Proximal Policy Optimization) para espaços de ações discretos."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from minitorch import functional as F
from minitorch.distributions import Categorical
from minitorch.nn.activation import Tanh
from minitorch.nn.container import Sequential
from minitorch.nn.linear import Linear
from minitorch.nn.utils import clip_grad_norm_
from minitorch.optim.adam import Adam
from minitorch.rl.core import compute_gae
from minitorch.tensor import Tensor, minimum, no_grad

__all__ = ["PPO"]


class PPO:
    """Proximal Policy Optimization (Schulman et al.) com surrogate recortado e GAE."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden: int = 64,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        update_epochs: int = 4,
        minibatch_size: int = 32,
        max_grad_norm: float = 0.5,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        if obs_dim < 1 or n_actions < 2 or hidden < 1:
            raise ValueError("obs_dim >= 1, n_actions >= 2 e hidden >= 1 são obrigatórios")
        if lr <= 0 or not math.isfinite(lr):
            raise ValueError("lr deve ser positivo e finito")
        if not (0.0 <= gamma <= 1.0) or not (0.0 <= gae_lambda <= 1.0):
            raise ValueError("gamma e gae_lambda devem estar em [0, 1]")
        if clip_eps <= 0 or update_epochs < 1 or minibatch_size < 1:
            raise ValueError("clip_eps > 0, update_epochs >= 1 e minibatch_size >= 1")
        self.rng = np.random.default_rng() if rng is None else rng
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.update_epochs = int(update_epochs)
        self.minibatch_size = int(minibatch_size)
        self.max_grad_norm = float(max_grad_norm)

        self.actor = Sequential(
            Linear(obs_dim, hidden, rng=self.rng),
            Tanh(),
            Linear(hidden, n_actions, rng=self.rng),
        )
        self.critic = Sequential(
            Linear(obs_dim, hidden, rng=self.rng),
            Tanh(),
            Linear(hidden, 1, rng=self.rng),
        )
        self.optimizer = Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)

    def act(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[int, float, float]:
        """Seleciona ação e retorna ``(acao, log_prob, valor_estimado)``."""
        x = Tensor(np.asarray(obs, dtype=np.float64).reshape(1, -1))
        with no_grad():
            logits = self.actor(x)
            value = float(self.critic(x).data.ravel()[0])
            dist = Categorical(logits=logits)
            if deterministic:
                action = int(np.argmax(logits.data[0]))
            else:
                probs = F.softmax(logits, axis=-1).data[0]
                probs = probs / probs.sum()
                action = int(self.rng.choice(len(probs), p=probs))
            logp = float(dist.log_prob(np.array([action], dtype=np.int64)).data.ravel()[0])
        return action, logp, value

    def update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        old_log_probs: np.ndarray,
        returns: np.ndarray,
        advantages: np.ndarray,
    ) -> Dict[str, float]:
        """Executa ``update_epochs`` épocas de mini-lotes com o objetivo PPO recortado."""
        obs_arr = np.asarray(obs, dtype=np.float64)
        act_arr = np.asarray(actions, dtype=np.int64)
        old_lp_arr = np.asarray(old_log_probs, dtype=np.float64)
        ret_arr = np.asarray(returns, dtype=np.float64)
        adv_arr = np.asarray(advantages, dtype=np.float64)
        n = obs_arr.shape[0]
        if n == 0:
            raise ValueError("lote vazio em PPO.update")
        adv_std = float(np.std(adv_arr))
        if adv_std > 1e-8:
            adv_arr = (adv_arr - float(np.mean(adv_arr))) / adv_std

        mb = min(self.minibatch_size, n)
        p_losses, v_losses, entropies, kls, clips = [], [], [], [], []
        for _ in range(self.update_epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                xb = Tensor(obs_arr[idx])
                ab = act_arr[idx]
                old_lp = Tensor(old_lp_arr[idx])
                ret_b = Tensor(ret_arr[idx])
                adv_b = Tensor(adv_arr[idx])

                self.optimizer.zero_grad()
                logits = self.actor(xb)
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(ab)
                entropy = dist.entropy().mean()

                log_ratio = new_lp - old_lp
                ratio = log_ratio.exp()
                surr1 = ratio * adv_b
                surr2 = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_b
                policy_loss = -minimum(surr1, surr2).mean()

                values = self.critic(xb).squeeze(-1)
                value_loss = F.mse_loss(values, ret_b)
                loss = policy_loss + value_loss * self.value_coef - entropy * self.entropy_coef
                loss.backward()
                clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.max_grad_norm,
                )
                self.optimizer.step()

                p_losses.append(float(policy_loss.item()))
                v_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                kls.append(float(np.mean((old_lp_arr[idx] - new_lp.data))))
                clips.append(float(np.mean(np.abs(ratio.data - 1.0) > self.clip_eps)))

        return {
            "policy_loss": float(np.mean(p_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(kls)),
            "clip_fraction": float(np.mean(clips)),
        }

    def train(
        self, env: Any, iterations: int = 10, rollout_steps: int = 64
    ) -> List[float]:
        """Coleta trajetórias no ambiente ``env`` e atualiza a política, retornando retornos."""
        if iterations < 1 or rollout_steps < 2:
            raise ValueError("iterations >= 1 e rollout_steps >= 2 são obrigatórios")
        obs, _ = env.reset(seed=int(self.rng.integers(0, 2**31 - 1)))
        ep_return = 0.0
        episode_returns: List[float] = []
        for _ in range(iterations):
            obs_buf, act_buf, lp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
            for _ in range(rollout_steps):
                action, lp, val = self.act(obs)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
                obs_buf.append(np.asarray(obs, dtype=np.float64))
                act_buf.append(action)
                lp_buf.append(lp)
                rew_buf.append(float(reward))
                val_buf.append(val)
                done_buf.append(float(done))
                ep_return += float(reward)
                if done:
                    episode_returns.append(ep_return)
                    ep_return = 0.0
                    obs, _ = env.reset()
                else:
                    obs = next_obs
            with no_grad():
                last_obs = Tensor(np.asarray(obs, dtype=np.float64).reshape(1, -1))
                last_val = float(self.critic(last_obs).data.ravel()[0])
            adv, ret = compute_gae(
                np.asarray(rew_buf),
                np.asarray(val_buf),
                np.asarray(done_buf),
                np.array(last_val),
                gamma=self.gamma,
                lam=self.gae_lambda,
            )
            self.update(
                np.asarray(obs_buf),
                np.asarray(act_buf),
                np.asarray(lp_buf),
                ret,
                adv,
            )
        if not episode_returns:
            episode_returns.append(ep_return)
        return episode_returns
