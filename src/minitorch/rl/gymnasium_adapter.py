"""Adaptador estrutural para ambientes Gymnasium com API moderna de 5 retornos.

Gymnasium é opcional e não é importado pelo módulo. Qualquer ambiente que siga o
contrato moderno ``reset``/``step`` pode ser adaptado; espaços Discrete e Box são
convertidos para os espaços nativos do MiniTorch.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from minitorch.rl.envs import Box, Discrete, StepResult

__all__ = ["GymnasiumAdapter", "adapt_gymnasium"]


def _convert_space(space: Any, name: str) -> Any:
    if hasattr(space, "n") and not hasattr(space, "low"):
        n = space.n
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
            raise TypeError(f"{name}: espaço Discrete com `n` inválido")
        return Discrete(int(n))
    if all(hasattr(space, attr) for attr in ("low", "high", "shape")):
        shape = tuple(space.shape)
        if any(
            isinstance(dim, bool)
            or not isinstance(dim, (int, np.integer))
            or dim < 0 for dim in shape
        ):
            raise TypeError(f"{name}: shape do espaço Box inválido")
        return Box(space.low, space.high, shape)
    raise TypeError(
        f"{name}: espaço não suportado; GymnasiumAdapter aceita Discrete e Box, "
        "não Dict/Tuple/Text/MultiDiscrete"
    )


class GymnasiumAdapter:
    """Adapta um ambiente Gymnasium sem importá-lo como dependência obrigatória.

    ``terminated`` e ``truncated`` permanecem separados para que agentes possam
    aplicar a regra correta de bootstrap ao atingir um limite de passos.
    """

    def __init__(self, env: Any) -> None:
        if not callable(getattr(env, "reset", None)) or not callable(getattr(env, "step", None)):
            raise TypeError("env precisa implementar reset() e step()")
        if not hasattr(env, "action_space") or not hasattr(env, "observation_space"):
            raise TypeError("env precisa declarar action_space e observation_space")
        self.env = env
        self.action_space = _convert_space(env.action_space, "action_space")
        self.observation_space = _convert_space(env.observation_space, "observation_space")

    def reset(self, seed: Optional[int] = None) -> tuple[Any, dict[str, Any]]:
        result = self.env.reset(seed=seed) if seed is not None else self.env.reset()
        if not isinstance(result, tuple) or len(result) != 2:
            raise TypeError("reset() deve seguir Gymnasium: (observation, info)")
        observation, info = result
        if not isinstance(info, dict):
            raise TypeError("reset() deve devolver info como dict")
        return observation, dict(info)

    def step(self, action: Any) -> StepResult:
        if not self.action_space.contains(action):
            raise ValueError(f"ação inválida {action!r}; esperado {self.action_space}")
        result = self.env.step(action)
        if not isinstance(result, tuple) or len(result) != 5:
            raise TypeError(
                "step() deve devolver (observation, reward, terminated, truncated, info)"
            )
        observation, reward, terminated, truncated, info = result
        if not isinstance(info, dict):
            raise TypeError("step() deve devolver info como dict")
        if (
            not isinstance(terminated, (bool, np.bool_))
            or not isinstance(truncated, (bool, np.bool_))
        ):
            raise TypeError("terminated e truncated devem ser booleanos")
        reward_value = float(reward)
        if not np.isfinite(reward_value):
            raise ValueError("reward deve ser finito")
        return observation, reward_value, bool(terminated), bool(truncated), dict(info)

    def render(self, *args: Any, **kwargs: Any) -> Any:
        render = getattr(self.env, "render", None)
        if not callable(render):
            raise NotImplementedError("o ambiente não implementa render()")
        return render(*args, **kwargs)

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()

    def __repr__(self) -> str:
        return (
            f"GymnasiumAdapter(env={type(self.env).__name__}, "
            f"action_space={self.action_space!r}, observation_space={self.observation_space!r})"
        )


def adapt_gymnasium(env: Any) -> GymnasiumAdapter:
    """Atalho para construir :class:`GymnasiumAdapter`."""
    return GymnasiumAdapter(env)
