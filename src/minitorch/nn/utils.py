"""Utilitários: clipping de gradiente, parâmetros ↔ vetor, ``summary`` e poda (``prune``)."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np

from minitorch.nn import prune
from minitorch.tensor import Tensor, no_grad

__all__ = [
    "clip_grad_norm_",
    "clip_grad_value_",
    "parameters_to_vector",
    "vector_to_parameters",
    "summary",
    "prune",
]

Params = Union[Tensor, Iterable[Tensor]]


def _as_list(parameters: Params) -> List[Tensor]:
    """Materializa uma vez os parâmetros e valida o contrato de entrada."""
    params = [parameters] if isinstance(parameters, Tensor) else list(parameters)
    if any(not isinstance(parameter, Tensor) for parameter in params):
        raise TypeError("parameters deve conter apenas Tensor/Parameter")
    return params


def _real_number(name: str, value: Real, *, allow_infinity: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} deve ser um número real; recebeu {value!r}")
    result = float(value)
    if math.isnan(result) or (not allow_infinity and not math.isfinite(result)):
        raise ValueError(f"{name} deve ser finito; recebeu {value!r}")
    return result


def clip_grad_norm_(
    parameters: Params,
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
) -> float:
    """Limita a norma global dos gradientes sem consumir iteradores duas vezes.

    A norma é calculada antes do clipping e devolvida para monitoramento. A
    acumulação é escalada pelo maior elemento para reduzir overflow em potências
    intermediárias. ``norm_type`` aceita qualquer p > 0 e ``math.inf``.

    Se a norma não for finita, ``error_if_nonfinite=True`` lança ``RuntimeError``;
    caso contrário, os gradientes são preservados para que a origem do valor não
    finito continue observável, em vez de multiplicá-los por zero e gerar NaNs.
    """
    limit = _real_number("max_norm", max_norm, allow_infinity=True)
    if limit < 0:
        raise ValueError(f"max_norm deve ser >= 0; recebeu {max_norm}")
    p_norm = _real_number("norm_type", norm_type, allow_infinity=True)
    if p_norm <= 0:
        raise ValueError(f"norm_type deve ser > 0 ou math.inf; recebeu {norm_type}")
    if not isinstance(error_if_nonfinite, bool):
        raise TypeError("error_if_nonfinite deve ser bool")

    params = _as_list(parameters)
    grads = [parameter.grad for parameter in params if parameter.grad is not None]
    if not grads:
        return 0.0

    max_abs = max((float(np.max(np.abs(grad))) if grad.size else 0.0) for grad in grads)
    if math.isinf(max_abs) or math.isnan(max_abs):
        total = max_abs
    elif max_abs == 0.0:
        total = 0.0
    elif p_norm == math.inf:
        total = max_abs
    else:
        scaled_sum = sum(float(np.sum((np.abs(grad) / max_abs) ** p_norm)) for grad in grads)
        total = max_abs * scaled_sum ** (1.0 / p_norm)

    if not math.isfinite(total):
        if error_if_nonfinite:
            raise RuntimeError(f"norma total do gradiente não é finita: {total}")
        return total

    if total > limit and total > 0.0:
        scale = limit / total
        for parameter in params:
            if parameter.grad is not None:
                parameter.grad = parameter.grad * scale
    return total


def clip_grad_value_(parameters: Params, clip_value: float) -> None:
    """Satura cada componente de ``.grad`` em ``[-clip_value, clip_value]``."""
    limit = _real_number("clip_value", clip_value)
    if limit < 0:
        raise ValueError(f"clip_value deve ser >= 0; recebeu {clip_value}")
    for parameter in _as_list(parameters):
        if parameter.grad is not None:
            parameter.grad = np.clip(parameter.grad, -limit, limit)


def parameters_to_vector(parameters: Params) -> np.ndarray:
    """Concatena os dados de todos os parâmetros num vetor 1-D."""
    return np.concatenate([p.data.ravel() for p in _as_list(parameters)])


def vector_to_parameters(vec: np.ndarray, parameters: Params) -> None:
    """Copia um vetor 1-D de volta para os parâmetros (inverso de parameters_to_vector)."""
    vec = np.asarray(vec)
    params = _as_list(parameters)
    total = sum(p.data.size for p in params)
    if vec.ndim != 1 or vec.size != total:
        raise ValueError(f"vetor com {vec.size} elementos; esperado {total}")
    offset = 0
    for p in params:
        n = p.data.size
        p.data[...] = vec[offset : offset + n].reshape(p.data.shape)
        offset += n


def _shape_of(out: Any) -> str:
    if isinstance(out, Tensor):
        return str(tuple(out.shape))
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], Tensor):
        return str(tuple(out[0].shape)) + (" ..." if len(out) > 1 else "")
    return "-"


def summary(model: Any, *inputs: Any, max_depth: Optional[int] = None) -> str:
    """Tabela com cada submódulo, o shape da sua saída e a contagem de parâmetros.

    Executa um forward (em ``eval`` e sem fita) com ``inputs``; arrays NumPy viram
    Tensors. ``max_depth`` limita a profundidade de submódulos listados.
    """
    rows: Dict[str, Dict[str, Any]] = {}
    handles = []
    for name, mod in model.named_modules():
        if not name or (max_depth is not None and name.count(".") + 1 > max_depth):
            continue

        def pre(m: Any, inp: Any, name: str = name) -> None:
            rows.setdefault(name, {"type": type(m).__name__, "out": "-"})

        def post(m: Any, inp: Any, out: Any, name: str = name) -> None:
            rows[name]["out"] = _shape_of(out)
            rows[name]["params"] = sum(int(p.data.size) for p in m.parameters(recurse=False))

        handles.append(mod.register_forward_pre_hook(pre))
        handles.append(mod.register_forward_hook(post))
    training_states = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with no_grad():
            out = model(*[x if isinstance(x, Tensor) else Tensor(x) for x in inputs])
    finally:
        for handle in handles:
            handle.remove()
        # ``model.train(mode)`` propaga o mesmo modo para toda a árvore. Restaurar
        # cada flag diretamente preserva submódulos deliberadamente em eval().
        for module, was_training in training_states:
            object.__setattr__(module, "training", was_training)

    header = ("Camada", "Tipo", "Saída", "Parâmetros")
    table = [(n, r["type"], r["out"], f"{r.get('params', 0):,}") for n, r in rows.items()]
    widths = [max(len(str(c)) for c in col) for col in zip(header, *table)]
    line = "  ".join(f"{{:<{w}}}" for w in widths)
    sep = "-" * (sum(widths) + 2 * (len(widths) - 1))
    total = model.num_parameters()
    trainable = model.num_parameters(trainable_only=True)
    size_mb = sum(p.data.nbytes for p in model.parameters()) / 2**20
    lines = [sep, line.format(*header), sep]
    lines += [line.format(*row) for row in table]
    lines += [
        sep,
        f"Entrada: {', '.join(str(tuple(np.shape(x))) for x in inputs)} -> saída: {_shape_of(out)}",
        f"Parâmetros: {total:,} ({trainable:,} treináveis, {total - trainable:,} congelados)",
        f"Memória dos parâmetros: {size_mb:.3f} MB",
        sep,
    ]
    return "\n".join(lines)
