"""Peças comuns de RL: buffer de replay, retornos descontados e GAE."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

__all__ = ["ReplayBuffer", "discounted_returns", "compute_gae"]


class ReplayBuffer:
    """Memória circular de transições ``(obs, ação, recompensa, próxima obs, terminou)``.

    ``sample(n)`` sorteia transições uniformemente (quebra a correlação temporal
    que atrapalha o treino do DQN).
    """

    def __init__(
        self, capacity: int, obs_shape: Tuple[int, ...], rng: Optional[np.random.Generator] = None
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity deve ser >= 1")
        self.capacity = capacity
        self.obs = np.zeros((capacity,) + tuple(obs_shape))
        self.next_obs = np.zeros_like(self.obs)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity)
        self.dones = np.zeros(capacity)
        self.pos = 0
        self.size = 0
        self.rng = rng if rng is not None else np.random.default_rng()

    def add(
        self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, terminated: bool
    ) -> None:
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.dones[i] = next_obs, float(terminated)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        if self.size == 0:
            raise RuntimeError("buffer vazio")
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "dones": self.dones[idx],
        }

    def __len__(self) -> int:
        return self.size


def discounted_returns(
    rewards: np.ndarray, gamma: float, dones: Optional[np.ndarray] = None, bootstrap: float = 0.0
) -> np.ndarray:
    """``G_t = r_t + γ·G_{t+1}`` (de trás para frente), zerando após ``dones[t]``.

    ``bootstrap`` é o valor estimado do estado após o último passo (0 se terminou).
    """
    r = np.asarray(rewards, dtype=np.float64)
    d = np.zeros_like(r) if dones is None else np.asarray(dones, dtype=np.float64)
    out = np.zeros_like(r)
    running = float(bootstrap)
    for t in range(len(r) - 1, -1, -1):
        running = r[t] + gamma * running * (1.0 - d[t])
        out[t] = running
    return out


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: np.ndarray,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generalized Advantage Estimation (Schulman et al., 2016).

    ``δ_t = r_t + γ V(s_{t+1})(1 - d_t) - V(s_t)`` e ``A_t = Σ (γλ)^k δ_{t+k}``.
    Arrays com shape (T,) ou (T, N) (N ambientes). Devolve ``(vantagens, retornos)``
    com ``retornos = vantagens + valores`` (alvo do crítico).
    """
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    d = np.asarray(dones, dtype=np.float64)
    adv = np.zeros_like(r)
    last = np.zeros_like(r[0])
    next_v = np.asarray(last_value, dtype=np.float64)
    for t in range(len(r) - 1, -1, -1):
        delta = r[t] + gamma * next_v * (1.0 - d[t]) - v[t]
        last = delta + gamma * lam * (1.0 - d[t]) * last
        adv[t] = last
        next_v = v[t]
    return adv, adv + v
