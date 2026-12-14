"""Agendadores de taxa de aprendizado (estilo ``torch.optim.lr_scheduler``).

Uso típico (um ``step()`` por época; ``OneCycleLR``/``CyclicLR`` por lote)::

    sched = CosineAnnealingLR(opt, T_max=epochs)
    for epoch in range(epochs):
        train_one_epoch(...)
        sched.step()

Todos atuam em **cada grupo de parâmetros** a partir do lr inicial do grupo
(``group["initial_lr"]``, gravado pelo primeiro scheduler — assim vários
schedulers encadeados num ``SequentialLR`` partem da mesma base). As fórmulas são
fechadas (dependem só do passo), então ``state_dict`` guarda só o passo e as bases.
"""

from __future__ import annotations

import bisect
import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Union

from minitorch.optim.optimizer import Optimizer

__all__ = [
    "LRScheduler",
    "StepLR",
    "MultiStepLR",
    "ExponentialLR",
    "ConstantLR",
    "LinearLR",
    "PolynomialLR",
    "CosineAnnealingLR",
    "CosineAnnealingWarmRestarts",
    "CyclicLR",
    "OneCycleLR",
    "LambdaLR",
    "SequentialLR",
    "ReduceLROnPlateau",
]

FloatOrList = Union[float, Sequence[float]]


def _per_group(value: FloatOrList, n: int, name: str) -> List[float]:
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise ValueError(f"{name}: esperado {n} valores (um por grupo); recebeu {len(value)}")
        return [float(v) for v in value]
    return [float(value)] * n


class LRScheduler:
    """Base: ``_lr_at(grupo, passo)`` calcula o lr de um grupo num passo."""

    def __init__(self, optimizer: Optimizer) -> None:
        if not isinstance(optimizer, Optimizer):
            raise TypeError(f"esperado um Optimizer; recebeu {type(optimizer).__name__}")
        self.optimizer = optimizer
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        if not hasattr(self, "base_lrs"):
            self.base_lrs = [g["initial_lr"] for g in optimizer.param_groups]
        self.last_epoch = -1
        self._last_lr = [g["lr"] for g in optimizer.param_groups]
        self.step()  # aplica o lr do passo 0

    @property
    def base_lr(self) -> float:
        """lr base do primeiro grupo (compatibilidade)."""
        return self.base_lrs[0]

    def _lr_at(self, group: int, epoch: int) -> float:
        raise NotImplementedError

    def get_lr(self) -> List[float]:
        return [self._lr_at(i, self.last_epoch) for i in range(len(self.base_lrs))]

    def step(self) -> None:
        self.last_epoch += 1
        lrs = [float(lr) for lr in self.get_lr()]
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr
        self._last_lr = lrs

    def get_last_lr(self) -> List[float]:
        """lr atual de cada grupo (lista, como no PyTorch)."""
        return list(self._last_lr)

    def state_dict(self) -> Dict[str, Any]:
        return {"last_epoch": self.last_epoch, "base_lrs": list(self.base_lrs)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.last_epoch = int(state["last_epoch"])
        if "base_lrs" in state:
            self.base_lrs = [float(v) for v in state["base_lrs"]]
        else:  # formato antigo
            self.base_lrs = [float(state["base_lr"])] * len(self.optimizer.param_groups)
        lrs = [float(lr) for lr in self.get_lr()]
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr
        self._last_lr = lrs

    def __repr__(self) -> str:
        return f"{type(self).__name__}(epoch={self.last_epoch}, lr={self._last_lr[0]:.6g})"


class StepLR(LRScheduler):
    """lr = base · γ^⌊passo / step_size⌋."""

    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1) -> None:
        if step_size < 1:
            raise ValueError(f"step_size deve ser >= 1; recebeu {step_size}")
        self.step_size = step_size
        self.gamma = gamma
        super().__init__(optimizer)

    def _lr_at(self, group: int, epoch: int) -> float:
        return self.base_lrs[group] * self.gamma ** (epoch // self.step_size)


class MultiStepLR(LRScheduler):
    """lr = base · γ^(nº de marcos já atingidos)."""

    def __init__(self, optimizer: Optimizer, milestones: Iterable[int], gamma: float = 0.1) -> None:
        self.milestones = sorted(int(m) for m in milestones)
        self.gamma = gamma
        super().__init__(optimizer)

    def _lr_at(self, group: int, epoch: int) -> float:
        return self.base_lrs[group] * self.gamma ** bisect.bisect_right(self.milestones, epoch)


class ExponentialLR(LRScheduler):
    """lr = base · γ^passo."""

    def __init__(self, optimizer: Optimizer, gamma: float) -> None:
        self.gamma = gamma
        super().__init__(optimizer)

    def _lr_at(self, group: int, epoch: int) -> float:
        return self.base_lrs[group] * self.gamma**epoch


class ConstantLR(LRScheduler):
    """lr = base · factor durante ``total_iters`` passos, depois base."""

    def __init__(self, optimizer: Optimizer, factor: float = 1.0 / 3, total_iters: int = 5) -> None:
        if not 0.0 < factor <= 1.0:
            raise ValueError(f"factor deve estar em (0, 1]; recebeu {factor}")
        self.factor = factor
        self.total_iters = total_iters
        super().__init__(optimizer)

    def _lr_at(self, group: int, epoch: int) -> float:
        base = self.base_lrs[group]
        return base * self.factor if epoch < self.total_iters else base


class LinearLR(LRScheduler):
    """Fator que vai de ``start_factor`` a ``end_factor`` em ``total_iters`` passos (warmup)."""

    def __init__(
        self,
        optimizer: Optimizer,
        start_factor: float = 1.0 / 3,
        end_factor: float = 1.0,
        total_iters: int = 5,
    ) -> None:
        if not 0 < start_factor <= 1 or not 0 <= end_factor <= 1:
            raise ValueError("start_factor deve estar em (0, 1] e end_factor em [0, 1]")
        if total_iters < 1:
            raise ValueError(f"total_iters deve ser >= 1; recebeu {total_iters}")
        self.start_factor = start_factor
        self.end_factor = end_factor
        self.total_iters = total_iters
        super().__init__(optimizer)

    def _lr_at(self, group: int, epoch: int) -> float:
        frac = min(epoch, self.total_iters) / self.total_iters
        return self.base_lrs[group] * (
            self.start_factor + (self.end_factor - self.start_factor) * frac
        )


class PolynomialLR(LRScheduler):
    """lr = base · (1 - min(passo, total)/total)^power."""

    def __init__(self, optimizer: Optimizer, total_iters: int = 5, power: float = 1.0) -> None:
        if total_iters < 1:
            raise ValueError(f"total_iters deve ser >= 1; recebeu {total_iters}")
        self.total_iters = total_iters
        self.power = power
        super().__init__(optimizer)

    def _lr_at(self, group: int, epoch: int) -> float:
        frac = min(epoch, self.total_iters) / self.total_iters
        return self.base_lrs[group] * (1.0 - frac) ** self.power


class CosineAnnealingLR(LRScheduler):
    """lr = η_min + (base - η_min)·(1 + cos(π·passo/T_max))/2 (Loshchilov & Hutter, 2017)."""

    def __init__(self, optimizer: Optimizer, T_max: int, eta_min: float = 0.0) -> None:
        if T_max < 1:
            raise ValueError(f"T_max deve ser >= 1; recebeu {T_max}")
        self.T_max = T_max
        self.eta_min = eta_min
        super().__init__(optimizer)

    def _lr_at(self, group: int, epoch: int) -> float:
        cos = math.cos(math.pi * epoch / self.T_max)
        return self.eta_min + (self.base_lrs[group] - self.eta_min) * (1 + cos) / 2


class CosineAnnealingWarmRestarts(LRScheduler):
    """Cosseno com reinícios (SGDR): ciclos de ``T_0``, ``T_0·T_mult``, ``T_0·T_mult²``..."""

    def __init__(
        self, optimizer: Optimizer, T_0: int, T_mult: int = 1, eta_min: float = 0.0
    ) -> None:
        if T_0 < 1 or T_mult < 1:
            raise ValueError("T_0 e T_mult devem ser >= 1")
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        super().__init__(optimizer)

    def _cycle(self, epoch: int) -> tuple:
        if self.T_mult == 1:
            return epoch % self.T_0, self.T_0
        n = int(math.log(epoch / self.T_0 * (self.T_mult - 1) + 1, self.T_mult))
        start = self.T_0 * (self.T_mult**n - 1) // (self.T_mult - 1)
        length = self.T_0 * self.T_mult**n
        if epoch - start >= length:  # proteção contra arredondamento do log
            start, length = start + length, length * self.T_mult
        return epoch - start, length

    def _lr_at(self, group: int, epoch: int) -> float:
        t_cur, t_i = self._cycle(epoch)
        cos = math.cos(math.pi * t_cur / t_i)
        return self.eta_min + (self.base_lrs[group] - self.eta_min) * (1 + cos) / 2


class CyclicLR(LRScheduler):
    """Taxa cíclica (Smith, 2017) entre ``base_lr`` e ``max_lr``; chame ``step()`` por lote.

    Modos: ``triangular`` (amplitude constante), ``triangular2`` (amplitude cai à
    metade a cada ciclo) e ``exp_range`` (amplitude · γ^passo).
    """

    def __init__(
        self,
        optimizer: Optimizer,
        base_lr: FloatOrList,
        max_lr: FloatOrList,
        step_size_up: int = 2000,
        step_size_down: int | None = None,
        mode: str = "triangular",
        gamma: float = 1.0,
    ) -> None:
        if mode not in ("triangular", "triangular2", "exp_range"):
            raise ValueError(f"mode inválido: {mode!r}")
        n = len(optimizer.param_groups)
        self.base_lrs = _per_group(base_lr, n, "base_lr")
        self.max_lrs = _per_group(max_lr, n, "max_lr")
        up = float(step_size_up)
        down = float(step_size_down) if step_size_down is not None else up
        if up < 1 or down < 1:
            raise ValueError("step_size_up/down devem ser >= 1")
        self.total_size = up + down
        self.step_ratio = up / self.total_size
        self.mode = mode
        self.gamma = gamma
        super().__init__(optimizer)

    def _lr_at(self, group: int, epoch: int) -> float:
        cycle = math.floor(1 + epoch / self.total_size)
        x = 1.0 + epoch / self.total_size - cycle
        scale = x / self.step_ratio if x <= self.step_ratio else (x - 1) / (self.step_ratio - 1)
        if self.mode == "triangular":
            factor = 1.0
        elif self.mode == "triangular2":
            factor = 1.0 / (2.0 ** (cycle - 1))
        else:
            factor = self.gamma**epoch
        base, top = self.base_lrs[group], self.max_lrs[group]
        return base + (top - base) * scale * factor


class OneCycleLR(LRScheduler):
    """Política 1cycle (Smith & Topin, 2018): sobe de ``max_lr/div_factor`` até ``max_lr``
    e desce até ``max_lr/(div_factor·final_div_factor)``; chame ``step()`` por lote.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        max_lr: FloatOrList,
        total_steps: int,
        pct_start: float = 0.3,
        anneal_strategy: str = "cos",
        div_factor: float = 25.0,
        final_div_factor: float = 1e4,
        three_phase: bool = False,
    ) -> None:
        if total_steps < 2:
            raise ValueError(f"total_steps deve ser >= 2; recebeu {total_steps}")
        if not 0.0 < pct_start < 1.0:
            raise ValueError(f"pct_start deve estar em (0, 1); recebeu {pct_start}")
        if anneal_strategy not in ("cos", "linear"):
            raise ValueError(
                f"anneal_strategy deve ser 'cos' ou 'linear'; recebeu {anneal_strategy!r}"
            )
        n = len(optimizer.param_groups)
        self.max_lrs = _per_group(max_lr, n, "max_lr")
        self.base_lrs = [m / div_factor for m in self.max_lrs]
        self.min_lrs = [b / final_div_factor for b in self.base_lrs]
        self.total_steps = total_steps
        self.anneal_strategy = anneal_strategy
        up_end = float(pct_start * total_steps) - 1
        if three_phase:
            self._phases = [
                (up_end, "initial", "max"),
                (2 * float(pct_start * total_steps) - 2, "max", "initial"),
                (total_steps - 1.0, "initial", "min"),
            ]
        else:
            self._phases = [(up_end, "initial", "max"), (total_steps - 1.0, "max", "min")]
        super().__init__(optimizer)

    def _anneal(self, start: float, end: float, pct: float) -> float:
        if self.anneal_strategy == "cos":
            return end + (start - end) / 2.0 * (math.cos(math.pi * pct) + 1)
        return (end - start) * pct + start

    def _lr_at(self, group: int, epoch: int) -> float:
        if epoch >= self.total_steps:
            raise ValueError(f"OneCycleLR: passo {epoch} além de total_steps={self.total_steps}")
        values = {
            "initial": self.base_lrs[group],
            "max": self.max_lrs[group],
            "min": self.min_lrs[group],
        }
        start_step = 0.0
        for i, (end_step, a, b) in enumerate(self._phases):
            if epoch <= end_step or i == len(self._phases) - 1:
                span = max(end_step - start_step, 1e-12)
                return self._anneal(values[a], values[b], (epoch - start_step) / span)
            start_step = end_step
        raise AssertionError("inalcançável")  # pragma: no cover


class LambdaLR(LRScheduler):
    """lr = base · lr_lambda(passo); aceita uma função ou uma por grupo."""

    def __init__(
        self,
        optimizer: Optimizer,
        lr_lambda: Union[Callable[[int], float], Sequence[Callable[[int], float]]],
    ) -> None:
        n = len(optimizer.param_groups)
        if callable(lr_lambda):
            self.lr_lambdas = [lr_lambda] * n
        else:
            self.lr_lambdas = list(lr_lambda)
            if len(self.lr_lambdas) != n:
                raise ValueError(f"esperadas {n} funções (uma por grupo)")
        super().__init__(optimizer)

    def _lr_at(self, group: int, epoch: int) -> float:
        return self.base_lrs[group] * float(self.lr_lambdas[group](epoch))


class SequentialLR(LRScheduler):
    """Usa ``schedulers[i]`` entre os marcos ``milestones[i-1]`` e ``milestones[i]``
    (cada um contando passos a partir do próprio início), ex.: warmup + cosseno::

        SequentialLR(opt, [LinearLR(opt, 0.1, total_iters=5),
                           CosineAnnealingLR(opt, T_max=45)], milestones=[5])
    """

    def __init__(
        self, optimizer: Optimizer, schedulers: Sequence[LRScheduler], milestones: Sequence[int]
    ) -> None:
        if len(schedulers) < 1 or len(milestones) != len(schedulers) - 1:
            raise ValueError("SequentialLR: len(milestones) deve ser len(schedulers) - 1")
        if any(s.optimizer is not optimizer for s in schedulers):
            raise ValueError("SequentialLR: todos os schedulers devem usar o mesmo otimizador")
        if list(milestones) != sorted(milestones):
            raise ValueError("SequentialLR: milestones devem ser crescentes")
        self.schedulers = list(schedulers)
        self.milestones = [int(m) for m in milestones]
        super().__init__(optimizer)

    def _lr_at(self, group: int, epoch: int) -> float:
        i = bisect.bisect_right(self.milestones, epoch)
        local = epoch - (self.milestones[i - 1] if i > 0 else 0)
        return self.schedulers[i]._lr_at(group, local)


class ReduceLROnPlateau:
    """Reduz o lr por ``factor`` quando a métrica para de melhorar por ``patience`` épocas.

    ``step(metric)`` deve ser chamado com a métrica de validação a cada época.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        mode: str = "min",
        factor: float = 0.1,
        patience: int = 10,
        threshold: float = 1e-4,
        cooldown: int = 0,
        min_lr: FloatOrList = 0.0,
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"mode deve ser 'min' ou 'max'; recebeu {mode!r}")
        if not 0.0 < factor < 1.0:
            raise ValueError(f"factor deve estar em (0, 1); recebeu {factor}")
        if patience < 0 or cooldown < 0:
            raise ValueError("patience e cooldown devem ser >= 0")
        self.optimizer = optimizer
        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.threshold = threshold
        self.cooldown = cooldown
        self.min_lrs = _per_group(min_lr, len(optimizer.param_groups), "min_lr")
        self.best = math.inf if mode == "min" else -math.inf
        self.num_bad_epochs = 0
        self.cooldown_counter = 0

    def _is_better(self, value: float) -> bool:
        if self.mode == "min":
            return value < self.best * (1.0 - self.threshold)
        return value > self.best * (1.0 + self.threshold)

    def step(self, metric: float) -> None:
        current = float(metric)
        if self._is_better(current):
            self.best = current
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.num_bad_epochs = 0
        if self.num_bad_epochs > self.patience:
            for group, min_lr in zip(self.optimizer.param_groups, self.min_lrs):
                new_lr = max(group["lr"] * self.factor, min_lr)
                if group["lr"] - new_lr > 1e-12:
                    group["lr"] = new_lr
            self.cooldown_counter = self.cooldown
            self.num_bad_epochs = 0

    def get_last_lr(self) -> List[float]:
        return [g["lr"] for g in self.optimizer.param_groups]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "best": self.best,
            "num_bad_epochs": self.num_bad_epochs,
            "cooldown_counter": self.cooldown_counter,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.best = float(state["best"])
        self.num_bad_epochs = int(state["num_bad_epochs"])
        self.cooldown_counter = int(state["cooldown_counter"])
