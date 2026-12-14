"""Diagnósticos de treino: fluxo de gradientes e estatísticas de ativações."""

from __future__ import annotations

import numpy as np

from minitorch.tensor import Tensor, no_grad

__all__ = ["gradient_flow_report", "activation_stats"]


def _arr(x) -> np.ndarray:
    """Converte Tensor/ndarray em ``ndarray`` float64."""
    if isinstance(x, Tensor):
        x = x.data
    return np.asarray(x, dtype=np.float64)


def gradient_flow_report(model, lr=1e-3, vanishing_threshold=1e-7, exploding_threshold=1e2):
    """Relatório por parâmetro: normas, razão atualização/peso e status.

    Status: ``no_grad``, ``non_finite``, ``vanishing``, ``exploding`` ou ``ok``.
    """
    report = []
    for name, p in model.named_parameters():
        pn = float(np.linalg.norm(_arr(p)))
        g = getattr(p, "grad", None)
        entry = {
            "name": name,
            "shape": tuple(np.shape(_arr(p))),
            "grad_norm": None,
            "param_norm": pn,
            "update_to_weight_ratio": None,
            "status": "no_grad",
        }
        if g is not None:
            gn = float(np.linalg.norm(_arr(g)))
            entry["grad_norm"] = gn
            entry["update_to_weight_ratio"] = lr * gn / (pn + 1e-12)
            if not np.isfinite(gn):
                entry["status"] = "non_finite"
            elif gn < vanishing_threshold:
                entry["status"] = "vanishing"
            elif gn > exploding_threshold:
                entry["status"] = "exploding"
            else:
                entry["status"] = "ok"
        report.append(entry)
    return report


def activation_stats(model, *inputs):
    """Executa o forward com hooks temporários e coleta estatísticas das folhas.

    Roda sob ``no_grad``; restaura o ``training`` de cada submódulo e remove
    os hooks mesmo se o forward lançar exceção.
    """
    stats = []
    handles = []
    modes = [(m, m.training) for m in model.modules()]

    def make_hook(name):
        def hook(module, inp, out):
            a = _arr(out)
            stats.append(
                {
                    "name": name,
                    "type": type(module).__name__,
                    "shape": tuple(a.shape),
                    "mean": float(a.mean()) if a.size else 0.0,
                    "std": float(a.std()) if a.size else 0.0,
                    "zero_fraction": float(np.mean(a == 0)) if a.size else 0.0,
                    "is_finite": bool(np.all(np.isfinite(a))),
                }
            )

        return hook

    try:
        for name, m in model.named_modules():
            if next(iter(m.children()), None) is None:
                handles.append(m.register_forward_hook(make_hook(name)))
        with no_grad():
            model(*inputs)
    finally:
        for h in handles:
            h.remove()
        for m, t in modes:
            m.training = t
    return stats
