"""Ambientes de aprendizado por reforço em NumPy puro (API no estilo Gymnasium).

``reset(seed=None) -> (obs, info)`` e
``step(acao) -> (obs, recompensa, terminated, truncated, info)``:
``terminated`` = fim natural do episódio (meta, queda); ``truncated`` = corte
por limite de passos (o valor do estado seguinte **não** é zero — importante no
bootstrap de DQN/A2C).

* :class:`CartPole` — equilibrar um pêndulo invertido sobre um carrinho
  (Barto, Sutton & Anderson, 1983), integrado por Euler.
* :class:`GridWorld` — labirinto em grade com meta, buracos e escorregão opcional.
* :class:`MultiArmedBandit` — k braços com recompensas gaussianas.
* :class:`VectorEnv` — N cópias em lote com reinício automático.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["Discrete", "Box", "Env", "CartPole", "GridWorld", "MultiArmedBandit", "VectorEnv"]

StepResult = Tuple[Any, float, bool, bool, Dict[str, Any]]


class Discrete:
    """Espaço {0, …, n-1}."""

    def __init__(self, n: int) -> None:
        if n < 1:
            raise ValueError("n deve ser >= 1")
        self.n = n
        self.shape: Tuple[int, ...] = ()

    def sample(self, rng: np.random.Generator) -> int:
        return int(rng.integers(self.n))

    def contains(self, x: Any) -> bool:
        return isinstance(x, (int, np.integer)) and 0 <= int(x) < self.n

    def __repr__(self) -> str:
        return f"Discrete({self.n})"


class Box:
    """Caixa contínua ``[low, high]`` de shape ``shape``."""

    def __init__(self, low: Any, high: Any, shape: Sequence[int]) -> None:
        self.shape = tuple(shape)
        self.low = np.broadcast_to(np.asarray(low, dtype=np.float64), self.shape)
        self.high = np.broadcast_to(np.asarray(high, dtype=np.float64), self.shape)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        lo = np.where(np.isfinite(self.low), self.low, -1.0)
        hi = np.where(np.isfinite(self.high), self.high, 1.0)
        return rng.uniform(lo, hi)

    def contains(self, x: Any) -> bool:
        a = np.asarray(x)
        return a.shape == self.shape and bool(np.all(a >= self.low) and np.all(a <= self.high))

    def __repr__(self) -> str:
        return f"Box(shape={self.shape})"


class Env:
    """Base dos ambientes."""

    observation_space: Any
    action_space: Discrete

    def __init__(self) -> None:
        self.rng = np.random.default_rng()

    def reset(self, seed: Optional[int] = None) -> Tuple[Any, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        return self._reset()

    def _reset(self) -> Tuple[Any, Dict[str, Any]]:
        raise NotImplementedError

    def step(self, action: int) -> StepResult:
        raise NotImplementedError

    def _check_action(self, action: Any) -> int:
        if not self.action_space.contains(action):
            raise ValueError(f"ação inválida {action!r} para {self.action_space}")
        return int(action)


class CartPole(Env):
    """Pêndulo invertido sobre carrinho; ações 0 (empurra à esquerda) e 1 (direita).

    Observação ``[x, ẋ, θ, θ̇]``; recompensa +1 por passo em pé. Termina se
    ``|θ| > 12°`` ou ``|x| > 2.4``; trunca em ``max_steps``.
    """

    gravity, masscart, masspole, length, force_mag, tau = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
    theta_threshold = 12 * 2 * math.pi / 360
    x_threshold = 2.4

    def __init__(self, max_steps: int = 500) -> None:
        super().__init__()
        self.max_steps = max_steps
        self.total_mass = self.masscart + self.masspole
        self.polemass_length = self.masspole * self.length
        high = np.array([self.x_threshold * 2, np.inf, self.theta_threshold * 2, np.inf])
        self.observation_space = Box(-high, high, (4,))
        self.action_space = Discrete(2)
        self.state = np.zeros(4)
        self.steps = 0
        self._done = True

    def _reset(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.state = self.rng.uniform(-0.05, 0.05, size=4)
        self.steps = 0
        self._done = False
        return self.state.copy(), {}

    def dynamics(self, state: np.ndarray, action: int) -> np.ndarray:
        """Um passo de Euler das equações do movimento (sem atrito)."""
        x, x_dot, theta, theta_dot = state
        force = self.force_mag if action == 1 else -self.force_mag
        cos, sin = math.cos(theta), math.sin(theta)
        temp = (force + self.polemass_length * theta_dot**2 * sin) / self.total_mass
        theta_acc = (self.gravity * sin - cos * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * cos**2 / self.total_mass)
        )
        x_acc = temp - self.polemass_length * theta_acc * cos / self.total_mass
        return np.array(
            [
                x + self.tau * x_dot,
                x_dot + self.tau * x_acc,
                theta + self.tau * theta_dot,
                theta_dot + self.tau * theta_acc,
            ]
        )

    def step(self, action: int) -> StepResult:
        if self._done:
            raise RuntimeError("episódio terminado: chame reset()")
        a = self._check_action(action)
        self.state = self.dynamics(self.state, a)
        self.steps += 1
        x, _, theta, _ = self.state
        terminated = bool(abs(x) > self.x_threshold or abs(theta) > self.theta_threshold)
        truncated = bool(not terminated and self.steps >= self.max_steps)
        self._done = terminated or truncated
        return self.state.copy(), 1.0, terminated, truncated, {}


class GridWorld(Env):
    """Grade ``size × size``: parte de ``start`` até ``goal`` evitando ``pits``.

    Ações: 0 cima, 1 direita, 2 baixo, 3 esquerda (bater na borda = ficar parado).
    Recompensas: ``step_reward`` por passo, +1 na meta, -1 num buraco (ambos
    terminam). Com ``slip`` > 0 a ação sai aleatória com essa probabilidade.
    ``obs_type="index"`` devolve o índice da célula; ``"onehot"`` um vetor (size²,).
    """

    MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))

    def __init__(
        self,
        size: int = 4,
        start: Tuple[int, int] = (0, 0),
        goal: Optional[Tuple[int, int]] = None,
        pits: Sequence[Tuple[int, int]] = (),
        slip: float = 0.0,
        step_reward: float = -0.01,
        max_steps: int = 100,
        obs_type: str = "index",
    ) -> None:
        super().__init__()
        if size < 2:
            raise ValueError("size deve ser >= 2")
        if obs_type not in ("index", "onehot"):
            raise ValueError("obs_type deve ser 'index' ou 'onehot'")
        if not 0.0 <= slip <= 1.0:
            raise ValueError("slip deve estar em [0, 1]")
        self.size = size
        self.start = tuple(start)
        self.goal = tuple(goal) if goal is not None else (size - 1, size - 1)
        self.pits = {tuple(p) for p in pits}
        for cell in [self.start, self.goal, *self.pits]:
            if not (0 <= cell[0] < size and 0 <= cell[1] < size):
                raise ValueError(f"célula {cell} fora da grade")
        if self.start in self.pits or self.goal in self.pits or self.start == self.goal:
            raise ValueError("start, goal e pits devem ser distintos")
        self.slip, self.step_reward, self.max_steps, self.obs_type = (
            slip,
            step_reward,
            max_steps,
            obs_type,
        )
        self.n_states = size * size
        self.action_space = Discrete(4)
        self.observation_space = (
            Discrete(self.n_states) if obs_type == "index" else Box(0, 1, (self.n_states,))
        )
        self.pos = self.start
        self.steps = 0
        self._done = True

    def _obs(self) -> Any:
        idx = self.pos[0] * self.size + self.pos[1]
        if self.obs_type == "index":
            return idx
        v = np.zeros(self.n_states)
        v[idx] = 1.0
        return v

    def _reset(self) -> Tuple[Any, Dict[str, Any]]:
        self.pos, self.steps, self._done = self.start, 0, False
        return self._obs(), {}

    def step(self, action: int) -> StepResult:
        if self._done:
            raise RuntimeError("episódio terminado: chame reset()")
        a = self._check_action(action)
        if self.slip and self.rng.random() < self.slip:
            a = int(self.rng.integers(4))
        dr, dc = self.MOVES[a]
        r = min(max(self.pos[0] + dr, 0), self.size - 1)
        c = min(max(self.pos[1] + dc, 0), self.size - 1)
        self.pos = (r, c)
        self.steps += 1
        reward, terminated = self.step_reward, False
        if self.pos == self.goal:
            reward, terminated = 1.0, True
        elif self.pos in self.pits:
            reward, terminated = -1.0, True
        truncated = bool(not terminated and self.steps >= self.max_steps)
        self._done = terminated or truncated
        return self._obs(), reward, terminated, truncated, {"pos": self.pos}

    def shortest_path_length(self) -> int:
        """Menor número de passos de ``start`` até ``goal`` desviando dos buracos (BFS)."""
        frontier, seen, dist = [self.start], {self.start}, 0
        while frontier:
            if self.goal in frontier:
                return dist
            nxt = []
            for r, c in frontier:
                for dr, dc in self.MOVES:
                    cell = (min(max(r + dr, 0), self.size - 1), min(max(c + dc, 0), self.size - 1))
                    if cell not in seen and cell not in self.pits:
                        seen.add(cell)
                        nxt.append(cell)
            frontier, dist = nxt, dist + 1
        return -1


class MultiArmedBandit:
    """k braços; puxar o braço ``a`` rende N(μ_a, 1) com μ ~ N(0, 1)."""

    def __init__(self, k: int = 10, seed: Optional[int] = None) -> None:
        if k < 2:
            raise ValueError("k deve ser >= 2")
        self.k = k
        self.rng = np.random.default_rng(seed)
        self.means = self.rng.normal(size=k)

    @property
    def best_arm(self) -> int:
        return int(np.argmax(self.means))

    def pull(self, arm: int) -> float:
        if not 0 <= arm < self.k:
            raise ValueError(f"braço inválido {arm}")
        return float(self.rng.normal(self.means[arm], 1.0))


class VectorEnv:
    """N ambientes em lote; ao terminar/truncar, o ambiente é reiniciado sozinho e
    a observação devolvida já é a do novo episódio (a final vai em
    ``info["final_obs"]``)."""

    def __init__(self, env_fns: Sequence[Callable[[], Env]]) -> None:
        if not env_fns:
            raise ValueError("VectorEnv precisa de ao menos um ambiente")
        self.envs: List[Env] = [fn() for fn in env_fns]
        self.num_envs = len(self.envs)
        self.action_space = self.envs[0].action_space
        self.observation_space = self.envs[0].observation_space
        self._returns = np.zeros(self.num_envs)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        obs = [env.reset(None if seed is None else seed + i)[0] for i, env in enumerate(self.envs)]
        self._returns[:] = 0.0
        return np.stack([np.asarray(o, dtype=np.float64) for o in obs])

    def step(
        self, actions: Sequence[int]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        obs, rews, terms, truncs, infos = [], [], [], [], []
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            o, r, term, trunc, info = env.step(int(a))
            self._returns[i] += r
            if term or trunc:
                info = dict(info, final_obs=o, episode_return=float(self._returns[i]))
                self._returns[i] = 0.0
                o, _ = env.reset()
            obs.append(np.asarray(o, dtype=np.float64))
            rews.append(r)
            terms.append(term)
            truncs.append(trunc)
            infos.append(info)
        return np.stack(obs), np.array(rews), np.array(terms), np.array(truncs), infos
