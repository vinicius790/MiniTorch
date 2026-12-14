"""Poda (pruning) de pesos no estilo ``torch.nn.utils.prune``.

Podar ``module.weight`` transforma o parâmetro em ``weight_orig`` (o mesmo objeto,
então otimizadores já criados continuam válidos), registra o buffer
``weight_mask`` (0 = podado) e recalcula ``module.weight = weight_orig · mask``
antes de cada forward. O gradiente das posições podadas é zero. ``remove()``
torna a poda permanente. Podas sucessivas atuam só sobre os pesos ainda vivos.
"""

from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Tuple, Union

import numpy as np

from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.tensor import Tensor, get_rng

__all__ = [
    "l1_unstructured",
    "random_unstructured",
    "global_unstructured",
    "remove",
    "is_pruned",
    "sparsity",
]

Amount = Union[int, float]
KeepFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _apply_mask(module: Module, name: str) -> None:
    orig = getattr(module, name + "_orig")
    mask = getattr(module, name + "_mask")
    setattr(module, name, orig * Tensor(mask, dtype=orig.dtype))


def _num_to_prune(amount: Amount, alive: int) -> int:
    if isinstance(amount, bool) or not isinstance(amount, (int, float, np.integer, np.floating)):
        raise TypeError(f"amount deve ser int ou float; recebeu {amount!r}")
    if isinstance(amount, (int, np.integer)):
        k = int(amount)
        if not 0 <= k <= alive:
            raise ValueError(f"amount={k} fora de [0, {alive}] (pesos ainda vivos)")
        return k
    if not 0.0 <= amount <= 1.0:
        raise ValueError(f"amount fracionário deve estar em [0, 1]; recebeu {amount}")
    return int(round(float(amount) * alive))


def _prune(module: Module, name: str, keep: KeepFn) -> Module:
    if is_pruned(module, name):
        orig = getattr(module, name + "_orig")
        mask = getattr(module, name + "_mask")
    else:
        param = getattr(module, name, None)
        if not isinstance(param, Parameter):
            raise TypeError(f"{type(module).__name__}.{name} não é um Parameter")
        delattr(module, name)
        module.register_parameter(name + "_orig", param)
        mask = np.ones(param.shape, dtype=param.data.dtype)
        module.register_buffer(name + "_mask", mask)
        handle = module.register_forward_pre_hook(lambda mod, inputs: _apply_mask(mod, name))
        hooks = module.__dict__.setdefault("_prune_hooks", {})
        hooks[name] = handle
        orig = param
    setattr(module, name + "_mask", mask * keep(orig.data, mask))
    _apply_mask(module, name)
    return module


def _prune_smallest(scores: np.ndarray, alive: np.ndarray, k: int) -> np.ndarray:
    """Máscara que zera os ``k`` menores scores entre os pesos vivos."""
    new = np.ones(scores.shape)
    if k:
        ranked = np.where(alive, scores, np.inf).reshape(-1)
        np.put(new, np.argsort(ranked, kind="stable")[:k], 0.0)
    return new


def l1_unstructured(module: Module, name: str = "weight", amount: Amount = 0.5) -> Module:
    """Poda os pesos de menor |valor| (``amount``: fração ou quantidade dos vivos)."""

    def keep(w: np.ndarray, mask: np.ndarray) -> np.ndarray:
        alive = mask.astype(bool)
        return _prune_smallest(np.abs(w), alive, _num_to_prune(amount, int(alive.sum())))

    return _prune(module, name, keep)


def random_unstructured(
    module: Module,
    name: str = "weight",
    amount: Amount = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> Module:
    """Poda pesos vivos escolhidos ao acaso."""
    g = rng if rng is not None else get_rng()

    def keep(w: np.ndarray, mask: np.ndarray) -> np.ndarray:
        alive = mask.astype(bool)
        return _prune_smallest(g.random(w.shape), alive, _num_to_prune(amount, int(alive.sum())))

    return _prune(module, name, keep)


def global_unstructured(parameters: Iterable[Tuple[Module, str]], amount: Amount) -> None:
    """Poda por magnitude considerando **todos** os tensores juntos (limiar global):
    camadas com pesos menores perdem proporcionalmente mais."""
    targets = list(parameters)
    if not targets:
        raise ValueError("global_unstructured exige ao menos um (módulo, nome)")
    weights, masks = [], []
    for module, name in targets:
        if is_pruned(module, name):
            weights.append(getattr(module, name + "_orig").data)
            masks.append(getattr(module, name + "_mask"))
        else:
            w = getattr(module, name)
            if not isinstance(w, Parameter):
                raise TypeError(f"{type(module).__name__}.{name} não é um Parameter")
            weights.append(w.data)
            masks.append(np.ones(w.shape))
    flat_w = np.concatenate([np.abs(w).reshape(-1) for w in weights])
    flat_alive = np.concatenate([m.astype(bool).reshape(-1) for m in masks])
    new_flat = _prune_smallest(flat_w, flat_alive, _num_to_prune(amount, int(flat_alive.sum())))
    offset = 0
    for (module, name), w in zip(targets, weights):
        part = new_flat[offset : offset + w.size].reshape(w.shape)
        offset += w.size
        _prune(module, name, lambda _w, _m, part=part: part)


def remove(module: Module, name: str = "weight") -> Module:
    """Torna a poda permanente: ``weight`` volta a ser um Parameter (o mesmo objeto
    de ``weight_orig``) com os zeros gravados; máscara e hook são removidos."""
    if not is_pruned(module, name):
        raise ValueError(f"{type(module).__name__}.{name} não está podado")
    orig = getattr(module, name + "_orig")
    mask = getattr(module, name + "_mask")
    module.__dict__["_prune_hooks"].pop(name).remove()
    orig.data = orig.data * mask
    delattr(module, name)
    delattr(module, name + "_orig")
    delattr(module, name + "_mask")
    module.register_parameter(name, orig)
    return module


def is_pruned(module: Module, name: Optional[str] = None) -> bool:
    """Se ``module.name`` (ou, sem ``name``, algum submódulo) está podado."""
    if name is not None:
        return name + "_mask" in module._buffers and name + "_orig" in module._parameters
    return any(key.endswith("_mask") for m in module.modules() for key in m._buffers)


def sparsity(obj: Union[Module, Tensor, np.ndarray]) -> float:
    """Fração de zeros: num tensor/array, ou nos pesos efetivos de um módulo podado
    (considera ``weight`` = orig·máscara)."""
    if isinstance(obj, Module):
        arrays: List[np.ndarray] = []
        for m in obj.modules():
            for key, p in m._parameters.items():
                if p is None:
                    continue
                if key.endswith("_orig"):
                    arrays.append(p.data * m._buffers[key[: -len("_orig")] + "_mask"])
                else:
                    arrays.append(p.data)
        total = sum(a.size for a in arrays)
        return float(sum(int((a == 0).sum()) for a in arrays) / total) if total else 0.0
    arr = obj.data if isinstance(obj, Tensor) else np.asarray(obj)
    return float((arr == 0).mean()) if arr.size else 0.0
