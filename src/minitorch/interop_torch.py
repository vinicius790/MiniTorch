"""Interoperabilidade opcional com PyTorch: ponte de tensores, pesos e paridade.

O PyTorch nunca é importado no carregamento do pacote ``minitorch``: todas as
funções carregam ``torch`` sob demanda (extra ``minitorch[torch]``), mantendo
o núcleo 100% NumPy e permitindo validação numérica contra o PyTorch ou export
de pesos para inferência/GPU em produção.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from minitorch.nn.module import Module
from minitorch.tensor import Tensor

__all__ = [
    "to_torch_tensor",
    "from_torch_tensor",
    "export_state_dict_to_torch",
    "load_torch_state_dict",
    "verify_forward_backward_parity",
    "save_torch_checkpoint",
    "load_torch_checkpoint",
]


def _require_torch(backend: Any = None) -> Any:
    if backend is not None:
        return backend
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "O adaptador PyTorch requer 'torch' instalado "
            "(ex.: pip install \"minitorch[torch]\")."
        ) from exc


def to_torch_tensor(
    t: Union[Tensor, np.ndarray],
    *,
    device: Optional[str] = None,
    requires_grad: Optional[bool] = None,
    torch_module: Any = None,
) -> Any:
    """Converte ``minitorch.Tensor`` (ou ``ndarray``) em ``torch.Tensor`` preservando dtype."""
    torch = _require_torch(torch_module)
    arr = np.array(t.data if isinstance(t, Tensor) else t, copy=True)
    req = (
        t.requires_grad
        if (requires_grad is None and isinstance(t, Tensor))
        else bool(requires_grad)
    )
    out = torch.as_tensor(arr)
    if device is not None:
        out = out.to(device)
    if req and out.is_floating_point():
        out = out.detach().requires_grad_(True)
    return out


def from_torch_tensor(
    t: Any, *, requires_grad: Optional[bool] = None
) -> Tensor:
    """Converte um ``torch.Tensor`` (CPU ou GPU) em ``minitorch.Tensor``."""
    arr = t.detach().cpu().numpy()
    req = bool(getattr(t, "requires_grad", False)) if requires_grad is None else bool(requires_grad)
    return Tensor(np.array(arr, copy=True), requires_grad=req, dtype=arr.dtype)


def export_state_dict_to_torch(
    module: Module,
    *,
    device: Optional[str] = None,
    torch_module: Any = None,
) -> Dict[str, Any]:
    """Exporta ``module.state_dict()`` do MiniTorch para um dicionário de ``torch.Tensor``."""
    torch = _require_torch(torch_module)
    exported: Dict[str, Any] = {}
    for name, arr in module.state_dict().items():
        tensor = torch.as_tensor(np.array(arr, copy=True))
        if device is not None:
            tensor = tensor.to(device)
        exported[name] = tensor
    return exported


def load_torch_state_dict(
    module: Module,
    torch_state: Mapping[str, Any],
    *,
    strict: bool = True,
) -> Any:
    """Importa um ``state_dict`` do PyTorch diretamente em um ``minitorch.nn.Module``."""
    converted: Dict[str, np.ndarray] = {}
    for name, val in torch_state.items():
        arr = val.detach().cpu().numpy() if hasattr(val, "detach") else np.asarray(val)
        converted[str(name)] = np.array(arr, copy=True)
    return module.load_state_dict(converted, strict=strict)


def verify_forward_backward_parity(
    mt_fn: Callable[..., Tensor],
    torch_fn: Callable[..., Any],
    inputs: Sequence[np.ndarray],
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    torch_module: Any = None,
) -> Dict[str, Any]:
    """Compara saída forward e gradientes backward entre MiniTorch e PyTorch como oráculo."""
    torch = _require_torch(torch_module)
    if not inputs:
        raise ValueError("inputs deve conter ao menos um array")
    arrays = [np.asarray(x, dtype=np.float64) for x in inputs]

    mt_ins = [Tensor(a.copy(), requires_grad=True) for a in arrays]
    mt_out = mt_fn(*mt_ins)
    mt_out_arr = np.asarray(mt_out.data, dtype=np.float64)
    grad_out = np.ones_like(mt_out_arr, dtype=np.float64)
    mt_out.backward(grad_out)

    th_ins = [torch.as_tensor(a.copy()).detach().requires_grad_(True) for a in arrays]
    th_out = torch_fn(*th_ins)
    th_out_arr = np.asarray(th_out.detach().cpu().numpy(), dtype=np.float64)
    th_out.backward(torch.as_tensor(grad_out.copy()))

    out_diff = float(np.max(np.abs(mt_out_arr - th_out_arr))) if mt_out_arr.size else 0.0
    out_ok = bool(np.allclose(mt_out_arr, th_out_arr, atol=atol, rtol=rtol))

    grad_diffs: List[float] = []
    grads_ok = True
    for mt_t, th_t in zip(mt_ins, th_ins):
        mg = (
            np.zeros_like(mt_t.data)
            if mt_t.grad is None
            else np.asarray(mt_t.grad, dtype=np.float64)
        )
        tg = (
            np.zeros_like(mt_t.data)
            if getattr(th_t, "grad", None) is None
            else np.asarray(th_t.grad.detach().cpu().numpy(), dtype=np.float64)
        )
        diff = float(np.max(np.abs(mg - tg))) if mg.size else 0.0
        grad_diffs.append(diff)
        if not np.allclose(mg, tg, atol=atol, rtol=rtol):
            grads_ok = False

    return {
        "passed": bool(out_ok and grads_ok),
        "max_output_diff": out_diff,
        "max_grad_diffs": grad_diffs,
    }


def save_torch_checkpoint(
    module: Module,
    path: Union[str, Path],
    *,
    torch_module: Any = None,
) -> Path:
    """Salva o ``state_dict`` do MiniTorch em formato ``.pt`` compatível com PyTorch."""
    torch = _require_torch(torch_module)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(export_state_dict_to_torch(module, torch_module=torch), str(dest))
    return dest


def load_torch_checkpoint(
    module: Module,
    path: Union[str, Path],
    *,
    strict: bool = True,
    torch_module: Any = None,
) -> Any:
    """Carrega um checkpoint ``.pt`` do PyTorch com ``weights_only=True`` por segurança."""
    torch = _require_torch(torch_module)
    state = torch.load(str(Path(path)), map_location="cpu", weights_only=True)
    return load_torch_state_dict(module, state, strict=strict)
