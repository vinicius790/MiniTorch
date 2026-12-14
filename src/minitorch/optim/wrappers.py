"""Otimizadores que envolvem outro otimizador: ``SAM`` e ``Lookahead``.

Ambos **compartilham** ``param_groups`` com o otimizador interno, então
agendadores de lr (``lr_scheduler``) funcionam normalmente sobre o wrapper.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Type

import numpy as np

from minitorch.optim.optimizer import Optimizer, ParamsLike
from minitorch.tensor import enable_grad

__all__ = ["SAM", "Lookahead"]

Closure = Callable[[], Any]


class SAM(Optimizer):
    """Sharpness-Aware Minimization (Foret et al., 2021).

    Procura mínimos **planos**: primeiro sobe até o pior ponto da vizinhança
    ``ε = ρ·∇L/‖∇L‖`` (``first_step``), calcula o gradiente lá e aplica-o aos
    pesos originais com o otimizador base (``second_step``). Cada passo custa
    dois forward/backward. ``adaptive=True`` usa a variante ASAM (escala por |w|).

    Uso::

        opt = SAM(model.parameters(), optim.SGD, rho=0.05, lr=0.1, momentum=0.9)

        def closure():
            opt.zero_grad()
            loss = criterio(model(x), y)
            loss.backward()
            return loss

        loss = opt.step(closure)
    """

    def __init__(
        self,
        params: ParamsLike,
        base_optimizer: Type[Optimizer],
        rho: float = 0.05,
        adaptive: bool = False,
        **kwargs: Any,
    ) -> None:
        if rho < 0:
            raise ValueError(f"rho deve ser >= 0; recebeu {rho}")
        super().__init__(params, dict(rho=rho, adaptive=adaptive, **kwargs))
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups  # compartilhados
        self.defaults = {**self.base_optimizer.defaults, "rho": rho, "adaptive": adaptive}

    def _validate(self, group: Dict[str, Any]) -> None:
        if group["rho"] < 0:
            raise ValueError(f"rho deve ser >= 0; recebeu {group['rho']}")

    def _grad_norm(self) -> float:
        total = 0.0
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = np.abs(p.data) * p.grad if group["adaptive"] else p.grad
                total += float((g * g).sum())
        return float(np.sqrt(total))

    def first_step(self, zero_grad: bool = False) -> None:
        """Move os pesos para ``w + ε`` (guarda ε para desfazer)."""
        norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (norm + 1e-12)
            for p in group["params"]:
                st = self.state[self._index[id(p)]]
                if p.grad is None:
                    st.pop("e_w", None)
                    continue
                e_w = (p.data * p.data if group["adaptive"] else 1.0) * p.grad * scale
                p.data = p.data + e_w
                st["e_w"] = e_w
        if zero_grad:
            self.zero_grad()

    def second_step(self, zero_grad: bool = False) -> None:
        """Volta a ``w`` e aplica o passo do otimizador base com o gradiente em ``w + ε``."""
        for p in self.params:
            e_w = self.state[self._index[id(p)]].pop("e_w", None)
            if e_w is not None:
                p.data = p.data - e_w
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def step(self, closure: Optional[Closure] = None) -> Any:  # type: ignore[override]
        if closure is None:
            raise ValueError("SAM.step exige uma closure (dois forward/backward por passo)")
        with enable_grad():
            loss = closure()
        self.first_step(zero_grad=True)
        with enable_grad():
            closure()
        self.second_step()
        return loss

    def state_dict(self) -> Dict[str, np.ndarray]:
        return self.base_optimizer.state_dict()

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        self.base_optimizer.load_state_dict(state_dict)


class Lookahead(Optimizer):
    """Lookahead (Zhang et al., 2019): "k passos para frente, 1 para trás".

    O otimizador interno atualiza os pesos **rápidos** por ``k`` passos; então os
    pesos **lentos** andam uma fração ``alpha`` em direção a eles e os rápidos são
    reiniciados nos lentos. Reduz a variância e torna o treino menos sensível ao lr.
    """

    def __init__(self, base_optimizer: Optimizer, k: int = 5, alpha: float = 0.5) -> None:
        if not isinstance(base_optimizer, Optimizer):
            raise TypeError("Lookahead envolve uma instância de Optimizer")
        if k < 1:
            raise ValueError(f"k deve ser >= 1; recebeu {k}")
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha deve estar em (0, 1]; recebeu {alpha}")
        self.base_optimizer = base_optimizer
        self.k, self.alpha = k, alpha
        self.defaults = base_optimizer.defaults
        self.param_groups = base_optimizer.param_groups
        self.params = base_optimizer.params
        self._index = base_optimizer._index
        self.state = [{"slow": p.data.copy()} for p in self.params]
        self._counter = 0

    def step(self, closure: Optional[Closure] = None) -> Any:  # type: ignore[override]
        loss = None
        if closure is not None:
            with enable_grad():
                loss = closure()
        self.base_optimizer.step()
        self._counter += 1
        if self._counter % self.k == 0:
            for p, st in zip(self.params, self.state):
                slow = st["slow"] + self.alpha * (p.data - st["slow"])
                st["slow"] = slow
                p.data = slow.copy()
        return loss

    def state_dict(self) -> Dict[str, np.ndarray]:
        out = {f"base.{k}": v for k, v in self.base_optimizer.state_dict().items()}
        out["lookahead.counter"] = np.array(self._counter)
        for i, st in enumerate(self.state):
            out[f"lookahead.slow.{i}"] = st["slow"].copy()
        return out

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        base = {k[5:]: v for k, v in state_dict.items() if k.startswith("base.")}
        self.base_optimizer.load_state_dict(base)
        self._counter = int(np.asarray(state_dict["lookahead.counter"]))
        for i, st in enumerate(self.state):
            st["slow"] = np.array(state_dict[f"lookahead.slow.{i}"], copy=True)

    def __repr__(self) -> str:
        return f"Lookahead(k={self.k}, alpha={self.alpha}, base={self.base_optimizer!r})"
