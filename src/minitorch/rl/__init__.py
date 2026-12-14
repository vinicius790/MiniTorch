"""Aprendizado por reforço: ambientes em NumPy, buffers, GAE e agentes
(Q-learning, REINFORCE, DQN, A2C) construídos sobre ``minitorch.nn``."""

from minitorch.rl.agents import A2C, DQN, REINFORCE, evaluate, greedy_policy, q_learning, run_bandit
from minitorch.rl.core import ReplayBuffer, compute_gae, discounted_returns
from minitorch.rl.envs import Box, CartPole, Discrete, Env, GridWorld, MultiArmedBandit, VectorEnv
from minitorch.rl.gymnasium_adapter import GymnasiumAdapter, adapt_gymnasium
from minitorch.rl.ppo import PPO

__all__ = [
    "Env",
    "Discrete",
    "Box",
    "CartPole",
    "GridWorld",
    "MultiArmedBandit",
    "VectorEnv",
    "GymnasiumAdapter",
    "adapt_gymnasium",
    "ReplayBuffer",
    "discounted_returns",
    "compute_gae",
    "q_learning",
    "greedy_policy",
    "evaluate",
    "REINFORCE",
    "DQN",
    "A2C",
    "PPO",
    "run_bandit",
]
