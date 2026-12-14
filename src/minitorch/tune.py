"""Busca de hiperparâmetros: grade, aleatória e *successive halving*.

O objetivo é uma função ``objective(config) -> float`` (ou
``objective(config, budget) -> float`` para successive halving) que treina e
devolve uma métrica. O espaço de busca é um dict de nomes para listas (grade)
ou distribuições::

    space = {"lr": LogUniform(1e-4, 1e-1), "hidden": Choice([16, 32, 64]),
             "dropout": Uniform(0.0, 0.5), "layers": IntUniform(1, 3)}
    resultado = random_search(objetivo, space, n_trials=20, seed=0, mode="max")
    print(resultado.best_config, resultado.best_score)
    print(resultado.table(5))

Falhas no objetivo viram ``score = nan`` (e ficam no relatório com a mensagem),
a menos que ``raise_errors=True``.
"""

from __future__ import annotations

import csv
import itertools
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

__all__ = [
    "Choice",
    "Uniform",
    "LogUniform",
    "IntUniform",
    "Trial",
    "TuneResult",
    "grid_search",
    "random_search",
    "successive_halving",
]


class _Dist:
    def sample(self, rng: np.random.Generator) -> Any:
        raise NotImplementedError


class Choice(_Dist):
    """Escolha uniforme entre opções (também usada na grade)."""

    def __init__(self, options: Sequence[Any]) -> None:
        if not options:
            raise ValueError("Choice precisa de ao menos uma opção")
        self.options = list(options)

    def sample(self, rng: np.random.Generator) -> Any:
        return self.options[int(rng.integers(len(self.options)))]

    def __repr__(self) -> str:
        return f"Choice({self.options!r})"


class Uniform(_Dist):
    """Uniforme contínua em [low, high)."""

    def __init__(self, low: float, high: float) -> None:
        if not high > low:
            raise ValueError("Uniform exige high > low")
        self.low, self.high = float(low), float(high)

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.low, self.high))

    def __repr__(self) -> str:
        return f"Uniform({self.low}, {self.high})"


class LogUniform(_Dist):
    """Uniforme na escala log (ideal para lr, weight decay...)."""

    def __init__(self, low: float, high: float) -> None:
        if not (0 < low < high):
            raise ValueError("LogUniform exige 0 < low < high")
        self.low, self.high = float(low), float(high)

    def sample(self, rng: np.random.Generator) -> float:
        return float(math.exp(rng.uniform(math.log(self.low), math.log(self.high))))

    def __repr__(self) -> str:
        return f"LogUniform({self.low}, {self.high})"


class IntUniform(_Dist):
    """Inteiro uniforme em [low, high] (inclusive)."""

    def __init__(self, low: int, high: int) -> None:
        if high < low:
            raise ValueError("IntUniform exige high >= low")
        self.low, self.high = int(low), int(high)

    def sample(self, rng: np.random.Generator) -> int:
        return int(rng.integers(self.low, self.high + 1))

    def __repr__(self) -> str:
        return f"IntUniform({self.low}, {self.high})"


@dataclass
class Trial:
    """Uma avaliação: configuração, score, orçamento e tempo (s)."""

    config: Dict[str, Any]
    score: float
    budget: Optional[float] = None
    seconds: float = 0.0
    error: str = ""


@dataclass
class TuneResult:
    trials: List[Trial]
    mode: str = "min"
    extra: Dict[str, Any] = field(default_factory=dict)

    def _valid(self) -> List[Trial]:
        return [t for t in self.trials if math.isfinite(t.score)]

    def ranked(self) -> List[Trial]:
        """Tentativas válidas, da melhor para a pior."""
        return sorted(self._valid(), key=lambda t: t.score, reverse=self.mode == "max")

    @property
    def best_trial(self) -> Trial:
        ranked = self.ranked()
        if not ranked:
            raise RuntimeError("nenhuma tentativa terminou com score finito")
        return ranked[0]

    @property
    def best_config(self) -> Dict[str, Any]:
        return dict(self.best_trial.config)

    @property
    def best_score(self) -> float:
        return self.best_trial.score

    def table(self, top: Optional[int] = None) -> str:
        """Tabela de texto com as melhores tentativas (e as que falharam no fim)."""
        rows = self.ranked()[:top] if top else self.ranked()
        failed = [t for t in self.trials if not math.isfinite(t.score)]
        keys = sorted({k for t in self.trials for k in t.config})
        header = (
            ["#", "score"]
            + keys
            + (["budget"] if any(t.budget is not None for t in self.trials) else [])
        )
        lines = [" | ".join(header)]
        for i, t in enumerate(rows + (failed if not top else []), 1):
            vals = [str(i), f"{t.score:.5g}"] + [_short(t.config.get(k)) for k in keys]
            if len(header) > len(keys) + 2:
                vals.append("" if t.budget is None else f"{t.budget:g}")
            lines.append(" | ".join(vals) + (f"  (erro: {t.error})" if t.error else ""))
        return "\n".join(lines)

    def to_csv(self, path: Union[str, os.PathLike]) -> Path:
        keys = sorted({k for t in self.trials for k in t.config})
        out = Path(path)
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(keys + ["score", "budget", "seconds", "error"])
            for t in self.trials:
                w.writerow(
                    [t.config.get(k) for k in keys]
                    + [t.score, t.budget, round(t.seconds, 6), t.error]
                )
        return out


def _short(v: Any) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def _check_mode(mode: str) -> None:
    if mode not in ("min", "max"):
        raise ValueError("mode deve ser 'min' ou 'max'")


def _run(
    objective: Callable[..., float], config: Dict[str, Any], raise_errors: bool, *args: Any
) -> Trial:
    start = time.perf_counter()
    try:
        score = float(objective(dict(config), *args))
        err = ""
    except Exception as exc:  # noqa: BLE001 - registramos e seguimos
        if raise_errors:
            raise
        score, err = math.nan, f"{type(exc).__name__}: {exc}"
    return Trial(dict(config), score, args[0] if args else None, time.perf_counter() - start, err)


def grid_search(
    objective: Callable[[Dict[str, Any]], float],
    space: Mapping[str, Union[Sequence[Any], Choice]],
    mode: str = "min",
    raise_errors: bool = False,
) -> TuneResult:
    """Avalia todas as combinações (produto cartesiano) das listas do espaço."""
    _check_mode(mode)
    names = list(space)
    values = []
    for name in names:
        v = space[name]
        opts = v.options if isinstance(v, Choice) else v
        if (
            isinstance(opts, _Dist)
            or isinstance(opts, (str, bytes))
            or not isinstance(opts, Sequence)
        ):
            raise TypeError(f"grid_search: {name!r} deve ser uma lista ou Choice")
        values.append(list(opts))
    trials = [
        _run(objective, dict(zip(names, combo)), raise_errors)
        for combo in itertools.product(*values)
    ]
    return TuneResult(trials, mode)


def _sample(space: Mapping[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
    cfg = {}
    for name, v in space.items():
        if isinstance(v, _Dist):
            cfg[name] = v.sample(rng)
        elif isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
            cfg[name] = Choice(v).sample(rng)
        else:
            cfg[name] = v  # constante
    return cfg


def random_search(
    objective: Callable[[Dict[str, Any]], float],
    space: Mapping[str, Any],
    n_trials: int = 20,
    seed: Optional[int] = None,
    mode: str = "min",
    raise_errors: bool = False,
) -> TuneResult:
    """Amostra ``n_trials`` configurações (Bergstra & Bengio, 2012: em geral mais
    eficiente que a grade quando poucos hiperparâmetros importam)."""
    _check_mode(mode)
    if n_trials < 1:
        raise ValueError("n_trials deve ser >= 1")
    rng = np.random.default_rng(seed)
    trials = [_run(objective, _sample(space, rng), raise_errors) for _ in range(n_trials)]
    return TuneResult(trials, mode)


def successive_halving(
    objective: Callable[[Dict[str, Any], float], float],
    space: Mapping[str, Any],
    n_configs: int = 27,
    min_budget: float = 1.0,
    max_budget: float = 27.0,
    eta: int = 3,
    seed: Optional[int] = None,
    mode: str = "min",
    raise_errors: bool = False,
) -> TuneResult:
    """Successive halving (Jamieson & Talwalkar, 2016; base do Hyperband).

    Avalia ``n_configs`` configurações com orçamento ``min_budget`` (ex.: épocas),
    mantém a melhor fração ``1/eta`` e multiplica o orçamento por ``eta`` até
    ``max_budget``. ``result.extra["rungs"]`` lista os sobreviventes por rodada.
    """
    _check_mode(mode)
    if eta < 2 or n_configs < 1 or not 0 < min_budget <= max_budget:
        raise ValueError("exige eta >= 2, n_configs >= 1 e 0 < min_budget <= max_budget")
    rng = np.random.default_rng(seed)
    configs = [_sample(space, rng) for _ in range(n_configs)]
    budget = float(min_budget)
    trials: List[Trial] = []
    rungs: List[int] = []
    while True:
        results = [_run(objective, cfg, raise_errors, budget) for cfg in configs]
        trials += results
        rungs.append(len(configs))
        if budget >= max_budget or len(configs) == 1:
            break
        keep = max(1, len(configs) // eta)
        valid = [t for t in results if math.isfinite(t.score)]
        valid.sort(key=lambda t: t.score, reverse=mode == "max")
        configs = [t.config for t in valid[:keep]]
        if not configs:
            break
        budget = min(budget * eta, float(max_budget))
    final = [t for t in trials if t.budget == budget]
    return TuneResult(trials, mode, {"rungs": rungs, "final_budget": budget, "final_trials": final})
