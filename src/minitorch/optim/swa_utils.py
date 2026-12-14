"""Médias de pesos: SWA (Izmailov et al., 2018) e EMA.

* ``AveragedModel(model)`` mantém uma cópia cuja média é atualizada com
  ``update_parameters(model)``: média aritmética (SWA) por padrão ou média
  móvel exponencial com ``decay`` (EMA, comum em difusão e GANs).
* ``SWALR`` leva o lr suavemente até um valor constante ``swa_lr``.
* ``update_bn(loader, model)`` recalcula as estatísticas de BatchNorm do modelo
  médio (os pesos médios mudam a distribuição das ativações).

Uso típico::

    swa = AveragedModel(model)
    sched = SWALR(opt, swa_lr=0.05)
    for epoch in range(epocas):
        treinar_uma_epoca(model, opt)
        if epoch >= inicio_swa:
            swa.update_parameters(model)
            sched.step()
    update_bn(loader, swa)
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Iterable, List, Optional

import numpy as np

from minitorch.nn.module import Module
from minitorch.nn.normalization import _BatchNorm
from minitorch.optim.lr_scheduler import LRScheduler
from minitorch.optim.optimizer import Optimizer
from minitorch.tensor import Tensor, no_grad

__all__ = ["AveragedModel", "SWALR", "update_bn", "get_ema_avg_fn", "get_swa_avg_fn"]

AvgFn = Callable[[np.ndarray, np.ndarray, int], np.ndarray]


def get_swa_avg_fn() -> AvgFn:
    """Média aritmética incremental: ``avg + (novo - avg)/(n + 1)``."""

    def swa(avg: np.ndarray, new: np.ndarray, n: int) -> np.ndarray:
        return avg + (new - avg) / (n + 1)

    return swa


def get_ema_avg_fn(decay: float = 0.999) -> AvgFn:
    """Média móvel exponencial: ``decay·avg + (1 - decay)·novo``."""
    if not 0.0 <= decay <= 1.0:
        raise ValueError(f"decay deve estar em [0, 1]; recebeu {decay}")

    def ema(avg: np.ndarray, new: np.ndarray, n: int) -> np.ndarray:
        return decay * avg + (1.0 - decay) * new

    return ema


class AveragedModel(Module):
    """Cópia do modelo com pesos médios.

    Args:
        model: modelo a acompanhar (é copiado; o original segue treinando).
        avg_fn: ``fn(media, novo, n_medias) -> nova_media``; padrão SWA.
        decay: atalho para EMA (``get_ema_avg_fn(decay)``).
        use_buffers: também calcula a média dos buffers de ponto flutuante
            (ex.: estatísticas de BatchNorm) em vez de deixá-los para ``update_bn``.
    """

    def __init__(
        self,
        model: Module,
        avg_fn: Optional[AvgFn] = None,
        decay: Optional[float] = None,
        use_buffers: bool = False,
    ) -> None:
        super().__init__()
        if avg_fn is not None and decay is not None:
            raise ValueError("informe avg_fn ou decay, não os dois")
        self.module = copy.deepcopy(model)
        for p in self.module.parameters():
            p.requires_grad = False
            p.grad = None
        self.avg_fn = avg_fn or (get_ema_avg_fn(decay) if decay is not None else get_swa_avg_fn())
        self.use_buffers = use_buffers
        self.register_buffer("n_averaged", np.array(0, dtype=np.int64))

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.module(*args, **kwargs)

    def update_parameters(self, model: Module) -> None:
        """Incorpora os pesos atuais de ``model`` na média."""
        own = list(self.module.parameters())
        new = list(model.parameters())
        if len(own) != len(new):
            raise ValueError("o modelo tem uma estrutura diferente da do AveragedModel")
        n = int(self.n_averaged)
        pairs = list(zip(own, new))
        if self.use_buffers:
            pairs += [
                (a, b)
                for a, b in zip(self.module.buffers(), model.buffers())
                if a is not None and np.asarray(a).dtype.kind == "f"
            ]
        for avg, cur in pairs:
            cur_data = cur.data if isinstance(cur, Tensor) else np.asarray(cur)
            if isinstance(avg, Tensor):
                avg.data = (
                    cur_data.copy()
                    if n == 0
                    else self.avg_fn(avg.data, cur_data, n).astype(avg.data.dtype)
                )
            else:
                avg[...] = cur_data if n == 0 else self.avg_fn(avg, cur_data, n)
        self.n_averaged[...] = n + 1


class SWALR(LRScheduler):
    """Anela o lr de cada grupo até ``swa_lr`` em ``anneal_epochs`` passos
    (``"cos"`` ou ``"linear"``) e o mantém constante depois."""

    def __init__(
        self,
        optimizer: Optimizer,
        swa_lr: Any,
        anneal_epochs: int = 10,
        anneal_strategy: str = "cos",
    ) -> None:
        if anneal_strategy not in ("cos", "linear"):
            raise ValueError("anneal_strategy deve ser 'cos' ou 'linear'")
        if anneal_epochs < 0:
            raise ValueError("anneal_epochs deve ser >= 0")
        n = len(optimizer.param_groups)
        lrs = list(swa_lr) if isinstance(swa_lr, (list, tuple)) else [swa_lr] * n
        if len(lrs) != n:
            raise ValueError(f"swa_lr: esperado {n} valores (um por grupo)")
        self.swa_lrs: List[float] = [float(v) for v in lrs]
        self.start_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self.anneal_epochs, self.anneal_strategy = anneal_epochs, anneal_strategy
        super().__init__(optimizer)

    def _lr_at(self, group: int, epoch: int) -> float:
        t = 1.0 if self.anneal_epochs == 0 else min(1.0, epoch / self.anneal_epochs)
        factor = (1.0 - math.cos(math.pi * t)) / 2.0 if self.anneal_strategy == "cos" else t
        return self.swa_lrs[group] * factor + self.start_lrs[group] * (1.0 - factor)


def update_bn(loader: Iterable[Any], model: Module) -> None:
    """Recalcula as estatísticas de todos os BatchNorm com uma passada pelos dados.

    Usa a **média exata** das estatísticas dos lotes (momentum = 1/k no k-ésimo lote).
    O primeiro elemento de cada lote (tupla/lista) é tomado como entrada.
    """
    bns = [m for m in model.modules() if isinstance(m, _BatchNorm) and m.track_running_stats]
    if not bns:
        return
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
    was_training = model.training
    model.train()
    try:
        with no_grad():
            for k, batch in enumerate(loader, start=1):
                for m in bns:
                    m.momentum = 1.0 / k
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                model(x if isinstance(x, Tensor) else Tensor(x))
    finally:
        for m, mom in zip(bns, saved):
            m.momentum = mom
        model.train(was_training)
