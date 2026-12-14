"""Interoperabilidade avançada com PyTorch: tensores, tradutor de arquiteturas e paridade.

O PyTorch nunca é importado no carregamento do pacote ``minitorch``: todas as
funções carregam ``torch`` sob demanda (extra ``minitorch[torch]``), mantendo
o núcleo 100% NumPy e permitindo tradução bidirecional de módulos ``nn.Module``,
fusão automática de adaptadores PEFT (LoRA e IA³), validação numérica de
forward/backward/otimizadores, exportação TorchScript/ONNX e benchmarks.
"""

from __future__ import annotations

import contextlib
import importlib
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from minitorch.nn.activation import (
    ELU,
    GELU,
    SELU,
    Hardsigmoid,
    Hardswish,
    Hardtanh,
    LeakyReLU,
    LogSigmoid,
    LogSoftmax,
    Mish,
    ReLU,
    ReLU6,
    Sigmoid,
    SiLU,
    Softmax,
    Softplus,
    Tanh,
)
from minitorch.nn.container import ModuleDict, ModuleList, Sequential
from minitorch.nn.conv import (
    AdaptiveAvgPool2d,
    AdaptiveMaxPool2d,
    AvgPool1d,
    AvgPool2d,
    Conv1d,
    Conv2d,
    ConvTranspose2d,
    MaxPool1d,
    MaxPool2d,
    PixelShuffle,
    PixelUnshuffle,
)
from minitorch.nn.dropout import Dropout
from minitorch.nn.linear import Bilinear, Flatten, Identity, Linear
from minitorch.nn.lora import LoRALinear
from minitorch.nn.module import Module
from minitorch.nn.normalization import (
    BatchNorm1d,
    BatchNorm2d,
    GroupNorm,
    InstanceNorm2d,
    LayerNorm,
)
from minitorch.nn.parameter import Parameter
from minitorch.nn.peft import IA3Linear
from minitorch.nn.sparse import Embedding
from minitorch.tensor import Tensor, no_grad

__all__ = [
    "to_torch_tensor",
    "from_torch_tensor",
    "export_state_dict_to_torch",
    "load_torch_state_dict",
    "convert_module_to_torch",
    "convert_module_from_torch",
    "verify_forward_backward_parity",
    "verify_module_parity",
    "verify_optimizer_step_parity",
    "save_torch_checkpoint",
    "load_torch_checkpoint",
    "export_torchscript",
    "export_onnx_via_torch",
    "benchmark_vs_pytorch",
]

_TORCH_DTYPE_TO_NUMPY: Dict[str, np.dtype] = {
    "float16": np.dtype(np.float16),
    "half": np.dtype(np.float16),
    "float32": np.dtype(np.float32),
    "float": np.dtype(np.float32),
    "float64": np.dtype(np.float64),
    "double": np.dtype(np.float64),
    "int8": np.dtype(np.int8),
    "int16": np.dtype(np.int16),
    "int32": np.dtype(np.int32),
    "int": np.dtype(np.int32),
    "int64": np.dtype(np.int64),
    "long": np.dtype(np.int64),
    "uint8": np.dtype(np.uint8),
    "bool": np.dtype(np.bool_),
}


# ============================================================ utilitários internos


def _require_torch(backend: Any = None) -> Any:
    if backend is not None:
        return backend
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "O adaptador PyTorch requer 'torch' instalado "
            '(ex.: pip install "minitorch[torch]").'
        ) from exc


def _resolve_numpy_dtype(dtype: Any) -> Optional[np.dtype]:
    if dtype is None:
        return None
    if isinstance(dtype, np.dtype):
        return dtype
    if isinstance(dtype, str):
        key = dtype.removeprefix("torch.").strip().lower()
        if key in _TORCH_DTYPE_TO_NUMPY:
            return _TORCH_DTYPE_TO_NUMPY[key]
        return np.dtype(dtype)
    if isinstance(dtype, type) and issubclass(dtype, (np.generic, bool, int, float)):
        return np.dtype(dtype)
    name = str(dtype)
    if name.startswith("torch."):
        key = name.removeprefix("torch.")
        if key in _TORCH_DTYPE_TO_NUMPY:
            return _TORCH_DTYPE_TO_NUMPY[key]
        return None
    return np.dtype(dtype)


def _torch_tensor_to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy())
    return np.asarray(value)


def _is_floating_input(x: Any) -> bool:
    arr = x.data if isinstance(x, Tensor) else np.asarray(x)
    return arr.dtype.kind == "f"


def _assign_torch_param(
    th_mod: Any,
    attr: str,
    arr: np.ndarray,
    torch: Any,
    *,
    device: Optional[str] = None,
    requires_grad: bool = True,
) -> None:
    tensor = to_torch_tensor(
        arr, device=device, requires_grad=False, torch_module=torch
    )
    param_cls = getattr(getattr(torch, "nn", None), "Parameter", None)
    if param_cls is not None:
        setattr(th_mod, attr, param_cls(tensor, requires_grad=bool(requires_grad)))
    else:
        if requires_grad and _is_torch_floating(tensor):
            tensor = tensor.detach().requires_grad_(True)
        setattr(th_mod, attr, tensor)


def _assign_torch_buffer(
    th_mod: Any,
    name: str,
    arr: Optional[np.ndarray],
    torch: Any,
    *,
    device: Optional[str] = None,
) -> None:
    if arr is None:
        if hasattr(th_mod, "register_buffer"):
            th_mod.register_buffer(name, None)
        else:
            setattr(th_mod, name, None)
        return
    tensor = to_torch_tensor(
        arr, device=device, requires_grad=False, torch_module=torch
    )
    if hasattr(th_mod, "register_buffer"):
        th_mod.register_buffer(name, tensor)
    else:
        setattr(th_mod, name, tensor)


def _is_torch_floating(tensor: Any) -> bool:
    if hasattr(tensor, "is_floating_point"):
        return bool(tensor.is_floating_point())
    return _torch_tensor_to_numpy(tensor).dtype.kind == "f"


def _copy_param_from_torch(mt_param: Parameter, th_param: Any) -> None:
    mt_param.data = np.array(_torch_tensor_to_numpy(th_param), copy=True)
    mt_param.requires_grad = bool(getattr(th_param, "requires_grad", True))


def _copy_buffer_from_torch(mt_mod: Module, name: str, th_buf: Any) -> None:
    if th_buf is None:
        mt_mod.register_buffer(name, None)
        return
    arr = np.array(_torch_tensor_to_numpy(th_buf), copy=True)
    mt_mod._buffers[name] = arr
    object.__setattr__(mt_mod, name, arr)


def _unwrap_1d(value: Any) -> Any:
    if isinstance(value, (tuple, list)) and len(value) == 1:
        return value[0]
    return value


def _normalize_padding_from_torch(value: Any, *, is_1d: bool = False) -> Any:
    if isinstance(value, str):
        return 0 if value.lower() == "valid" else value
    return _unwrap_1d(value) if is_1d else value


def _iter_torch_named_children(th_mod: Any) -> Iterator[Tuple[str, Any]]:
    if hasattr(th_mod, "named_children"):
        yield from th_mod.named_children()
        return
    mods = getattr(th_mod, "_modules", None)
    if isinstance(mods, Mapping):
        for name, child in mods.items():
            if child is not None:
                yield str(name), child
        return
    for idx, child in enumerate(th_mod):
        yield str(idx), child


def _infer_mt_floating_dtype(module: Module) -> Optional[np.dtype]:
    for param in module.parameters():
        if param.data.dtype.kind == "f":
            return param.data.dtype
    for buf in module.buffers():
        if buf is not None and buf.dtype.kind == "f":
            return buf.dtype
    return None


def _infer_torch_floating_dtype(th_mod: Any) -> Optional[np.dtype]:
    if hasattr(th_mod, "parameters"):
        for param in th_mod.parameters():
            arr = _torch_tensor_to_numpy(param)
            if arr.dtype.kind == "f":
                return arr.dtype
    if hasattr(th_mod, "buffers"):
        for buf in th_mod.buffers():
            if buf is not None:
                arr = _torch_tensor_to_numpy(buf)
                if arr.dtype.kind == "f":
                    return arr.dtype
    return None


def _infer_torch_device(th_mod: Any) -> Optional[Any]:
    if hasattr(th_mod, "parameters"):
        for param in th_mod.parameters():
            dev = getattr(param, "device", None)
            if dev is not None and str(dev) != "cpu":
                return dev
    if hasattr(th_mod, "buffers"):
        for buf in th_mod.buffers():
            if buf is not None:
                dev = getattr(buf, "device", None)
                if dev is not None and str(dev) != "cpu":
                    return dev
    return None


def _normalize_input_sequence(inputs: Any) -> List[np.ndarray]:
    if isinstance(inputs, (np.ndarray, Tensor)):
        raw_list: Sequence[Any] = [inputs]
    elif isinstance(inputs, Sequence):
        raw_list = inputs
    else:
        raw_list = [inputs]
    if not raw_list:
        raise ValueError("inputs deve conter ao menos um tensor ou array")
    arrays: List[np.ndarray] = []
    for item in raw_list:
        arr = np.array(item.data, copy=True) if isinstance(item, Tensor) else np.asarray(item)
        if arr.dtype.kind not in "fiub":
            arr = arr.astype(np.float64)
        arrays.append(np.array(arr, copy=True))
    return arrays


def _prepare_example_inputs(
    example_input: Any,
    *,
    device: Optional[str] = None,
    dtype: Any = None,
    torch: Any,
) -> Any:
    if isinstance(example_input, tuple):
        return tuple(
            to_torch_tensor(
                item,
                device=device,
                dtype=dtype if _is_floating_input(item) else None,
                requires_grad=False,
                torch_module=torch,
            )
            for item in example_input
        )
    return to_torch_tensor(
        example_input,
        device=device,
        dtype=dtype if _is_floating_input(example_input) else None,
        requires_grad=False,
        torch_module=torch,
    )


def _sync_device(torch: Any, device: str) -> None:
    if device.startswith("cuda"):
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and hasattr(cuda, "synchronize"):
            cuda.synchronize()
    elif device.startswith("mps"):
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "synchronize"):
            mps.synchronize()


# =================================================== ponte de tensores e state_dict


def to_torch_tensor(
    t: Union[Tensor, np.ndarray, Any],
    *,
    device: Optional[str] = None,
    dtype: Any = None,
    requires_grad: Optional[bool] = None,
    torch_module: Any = None,
) -> Any:
    """Converte ``minitorch.Tensor`` (ou ``ndarray``) em ``torch.Tensor``.

    Preserva o ``dtype`` original (``float32``, ``float64``, ``int64``, ``bool``)
    quando ``dtype=None`` e suporta ``device`` (``"cpu"``, ``"cuda"``, ``"mps"``)
    e ``requires_grad`` opcionais.
    """
    torch = _require_torch(torch_module)
    arr = np.array(t.data if isinstance(t, Tensor) else t, copy=True)
    target_np_dtype = _resolve_numpy_dtype(dtype)
    if target_np_dtype is not None and arr.dtype != target_np_dtype:
        arr = arr.astype(target_np_dtype)
    req = (
        t.requires_grad
        if (requires_grad is None and isinstance(t, Tensor))
        else bool(requires_grad)
    )
    out = torch.as_tensor(arr)
    if dtype is not None and target_np_dtype is None:
        out = out.to(dtype=dtype)
    if device is not None:
        out = out.to(device)
    if req and _is_torch_floating(out):
        out = out.detach().requires_grad_(True)
    return out


def from_torch_tensor(
    t: Any,
    *,
    requires_grad: Optional[bool] = None,
) -> Tensor:
    """Converte um ``torch.Tensor`` (CPU, CUDA ou MPS) em ``minitorch.Tensor``."""
    arr = _torch_tensor_to_numpy(t)
    req = (
        bool(getattr(t, "requires_grad", False))
        if requires_grad is None
        else bool(requires_grad)
    )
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
        arr = _torch_tensor_to_numpy(val)
        converted[str(name)] = np.array(arr, copy=True)
    return module.load_state_dict(converted, strict=strict)


# ============================================== tradutores recursivos de arquitetura


def _convert_peft_to_torch(
    module: Union[LoRALinear, IA3Linear],
    *,
    device: Optional[str],
    merge_peft: bool,
    torch: Any,
) -> Any:
    cls_name = type(module).__name__
    if not merge_peft:
        raise NotImplementedError(
            f"Conversão de '{cls_name}' para PyTorch requer merge_peft=True "
            "para fundir o adaptador em torch.nn.Linear."
        )
    base = module.base
    w_base = base.weight.data
    has_bias = base.bias is not None
    req_grad = any(p.requires_grad for p in module.parameters())

    if isinstance(module, LoRALinear):
        if module.merged:
            w_eff = np.array(w_base, copy=True)
        else:
            w_eff = (w_base + module.delta_weight()).astype(w_base.dtype, copy=False)
        b_eff = np.array(base.bias.data, copy=True) if has_bias else None
    else:
        if module.merged:
            w_eff = np.array(w_base, copy=True)
        else:
            scale = np.asarray(module.ia3_l.data)
            if module.is_feedforward:
                w_eff = (w_base * scale[None, :]).astype(w_base.dtype, copy=False)
            else:
                w_eff = (w_base * scale[:, None]).astype(w_base.dtype, copy=False)
        b_eff = np.array(base.bias.data, copy=True) if has_bias else None

    th_lin = torch.nn.Linear(base.in_features, base.out_features, bias=has_bias)
    _assign_torch_param(
        th_lin, "weight", w_eff, torch, device=device, requires_grad=req_grad
    )
    if b_eff is not None:
        _assign_torch_param(
            th_lin, "bias", b_eff, torch, device=device, requires_grad=req_grad
        )
    return th_lin


def _convert_norm_to_torch(
    module: Module,
    *,
    device: Optional[str],
    torch: Any,
) -> Any:
    cls = type(module)
    if cls in (BatchNorm1d, BatchNorm2d):
        th_cls = torch.nn.BatchNorm1d if cls is BatchNorm1d else torch.nn.BatchNorm2d
        th_mod = th_cls(
            module.num_features,
            eps=module.eps,
            momentum=module.momentum,
            affine=module.affine,
            track_running_stats=module.track_running_stats,
        )
        if module.affine:
            _assign_torch_param(
                th_mod,
                "weight",
                module.weight.data,
                torch,
                device=device,
                requires_grad=module.weight.requires_grad,
            )
            _assign_torch_param(
                th_mod,
                "bias",
                module.bias.data,
                torch,
                device=device,
                requires_grad=module.bias.requires_grad,
            )
        if module.track_running_stats:
            _assign_torch_buffer(
                th_mod, "running_mean", module.running_mean, torch, device=device
            )
            _assign_torch_buffer(
                th_mod, "running_var", module.running_var, torch, device=device
            )
            _assign_torch_buffer(
                th_mod,
                "num_batches_tracked",
                module.num_batches_tracked,
                torch,
                device=device,
            )
        return th_mod

    if cls is LayerNorm:
        th_mod = torch.nn.LayerNorm(
            module.normalized_shape,
            eps=module.eps,
            elementwise_affine=module.elementwise_affine,
        )
        if module.elementwise_affine:
            if module.weight is not None:
                _assign_torch_param(
                    th_mod,
                    "weight",
                    module.weight.data,
                    torch,
                    device=device,
                    requires_grad=module.weight.requires_grad,
                )
            if module.bias is not None:
                _assign_torch_param(
                    th_mod,
                    "bias",
                    module.bias.data,
                    torch,
                    device=device,
                    requires_grad=module.bias.requires_grad,
                )
        return th_mod

    if cls is GroupNorm:
        th_mod = torch.nn.GroupNorm(
            module.num_groups,
            module.num_channels,
            eps=module.eps,
            affine=module.affine,
        )
        if module.affine:
            _assign_torch_param(
                th_mod,
                "weight",
                module.weight.data,
                torch,
                device=device,
                requires_grad=module.weight.requires_grad,
            )
            _assign_torch_param(
                th_mod,
                "bias",
                module.bias.data,
                torch,
                device=device,
                requires_grad=module.bias.requires_grad,
            )
        return th_mod

    if cls is InstanceNorm2d:
        th_mod = torch.nn.InstanceNorm2d(
            module.num_features, eps=module.eps, affine=module.affine
        )
        if module.affine:
            _assign_torch_param(
                th_mod,
                "weight",
                module.weight.data,
                torch,
                device=device,
                requires_grad=module.weight.requires_grad,
            )
            _assign_torch_param(
                th_mod,
                "bias",
                module.bias.data,
                torch,
                device=device,
                requires_grad=module.bias.requires_grad,
            )
        return th_mod

    return None


def _convert_conv_pool_to_torch(
    module: Module,
    *,
    device: Optional[str],
    torch: Any,
) -> Any:
    cls = type(module)
    if cls in (Conv1d, Conv2d):
        th_cls = torch.nn.Conv1d if cls is Conv1d else torch.nn.Conv2d
        th_mod = th_cls(
            module.in_channels,
            module.out_channels,
            module.kernel_size,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
            bias=module.bias is not None,
        )
        _assign_torch_param(
            th_mod,
            "weight",
            module.weight.data,
            torch,
            device=device,
            requires_grad=module.weight.requires_grad,
        )
        if module.bias is not None:
            _assign_torch_param(
                th_mod,
                "bias",
                module.bias.data,
                torch,
                device=device,
                requires_grad=module.bias.requires_grad,
            )
        return th_mod

    if cls is ConvTranspose2d:
        th_mod = torch.nn.ConvTranspose2d(
            module.in_channels,
            module.out_channels,
            module.kernel_size,
            stride=module.stride,
            padding=module.padding,
            output_padding=module.output_padding,
            bias=module.bias is not None,
        )
        _assign_torch_param(
            th_mod,
            "weight",
            module.weight.data,
            torch,
            device=device,
            requires_grad=module.weight.requires_grad,
        )
        if module.bias is not None:
            _assign_torch_param(
                th_mod,
                "bias",
                module.bias.data,
                torch,
                device=device,
                requires_grad=module.bias.requires_grad,
            )
        return th_mod

    if cls is MaxPool1d:
        return torch.nn.MaxPool1d(
            module.kernel_size, stride=module.stride, padding=module.padding
        )
    if cls is MaxPool2d:
        return torch.nn.MaxPool2d(
            module.kernel_size, stride=module.stride, padding=module.padding
        )
    if cls is AvgPool1d:
        return torch.nn.AvgPool1d(
            module.kernel_size, stride=module.stride, padding=module.padding
        )
    if cls is AvgPool2d:
        return torch.nn.AvgPool2d(
            module.kernel_size, stride=module.stride, padding=module.padding
        )
    if cls is AdaptiveAvgPool2d:
        return torch.nn.AdaptiveAvgPool2d(module.output_size)
    if cls is AdaptiveMaxPool2d:
        return torch.nn.AdaptiveMaxPool2d(module.output_size)
    if cls is PixelShuffle:
        return torch.nn.PixelShuffle(module.upscale_factor)
    if cls is PixelUnshuffle:
        return torch.nn.PixelUnshuffle(module.downscale_factor)
    return None


def _convert_activation_to_torch(module: Module, *, torch: Any) -> Any:
    cls = type(module)
    if cls is ReLU:
        return torch.nn.ReLU()
    if cls is ReLU6:
        return torch.nn.ReLU6()
    if cls is LeakyReLU:
        return torch.nn.LeakyReLU(negative_slope=module.negative_slope)
    if cls is ELU:
        return torch.nn.ELU(alpha=module.alpha)
    if cls is SELU:
        return torch.nn.SELU()
    if cls is GELU:
        return torch.nn.GELU(approximate=module.approximate)
    if cls is SiLU:
        return torch.nn.SiLU()
    if cls is Mish:
        return torch.nn.Mish()
    if cls is Sigmoid:
        return torch.nn.Sigmoid()
    if cls is Hardsigmoid:
        return torch.nn.Hardsigmoid()
    if cls is Hardswish:
        return torch.nn.Hardswish()
    if cls is Hardtanh:
        return torch.nn.Hardtanh(min_val=module.min_val, max_val=module.max_val)
    if cls is Tanh:
        return torch.nn.Tanh()
    if cls is Softplus:
        return torch.nn.Softplus(beta=module.beta)
    if cls is LogSigmoid:
        return torch.nn.LogSigmoid()
    if cls is Softmax:
        return torch.nn.Softmax(dim=module.axis)
    if cls is LogSoftmax:
        return torch.nn.LogSoftmax(dim=module.axis)
    return None


def convert_module_to_torch(
    module: Module,
    *,
    device: Optional[str] = None,
    merge_peft: bool = True,
    torch_module: Any = None,
) -> Any:
    """Converte recursivamente um ``minitorch.nn.Module`` em ``torch.nn.Module``.

    Copia exatamente pesos, buffers (como médias móveis de ``BatchNorm``) e o
    modo ``.training`` de cada submódulo. Quando ``merge_peft=True``, funde
    ``LoRALinear`` (``W + (alpha/r) * B @ A``) e ``IA3Linear`` em
    ``torch.nn.Linear`` limpos sem mutar o módulo MiniTorch original.
    """
    if not isinstance(module, Module):
        raise TypeError(
            "convert_module_to_torch espera um minitorch.nn.Module; "
            f"recebeu {type(module).__name__}"
        )
    torch = _require_torch(torch_module)
    cls = type(module)

    # Contêineres recursivos (preservam o modo .training individual de cada filho)
    if cls is Sequential:
        items = list(module._modules.items())
        converted = [
            (
                name,
                convert_module_to_torch(
                    child, device=device, merge_peft=merge_peft, torch_module=torch
                ),
            )
            for name, child in items
            if child is not None
        ]
        names = [name for name, _ in converted]
        sequential_keys = [str(i) for i in range(len(converted))]
        if names == sequential_keys:
            th_seq = torch.nn.Sequential(*[child for _, child in converted])
        else:
            th_seq = torch.nn.Sequential(OrderedDict(converted))
        th_seq.training = bool(module.training)
        return th_seq

    if cls is ModuleList:
        th_list = torch.nn.ModuleList(
            [
                convert_module_to_torch(
                    child, device=device, merge_peft=merge_peft, torch_module=torch
                )
                for child in module
            ]
        )
        th_list.training = bool(module.training)
        return th_list

    if cls is ModuleDict:
        th_dict = torch.nn.ModuleDict(
            {
                key: convert_module_to_torch(
                    child, device=device, merge_peft=merge_peft, torch_module=torch
                )
                for key, child in module.items()
            }
        )
        th_dict.training = bool(module.training)
        return th_dict

    # Camadas lineares, forma e esparsas
    th_mod: Any = None
    if cls is Linear:
        th_mod = torch.nn.Linear(
            module.in_features, module.out_features, bias=module.bias is not None
        )
        _assign_torch_param(
            th_mod,
            "weight",
            module.weight.data,
            torch,
            device=device,
            requires_grad=module.weight.requires_grad,
        )
        if module.bias is not None:
            _assign_torch_param(
                th_mod,
                "bias",
                module.bias.data,
                torch,
                device=device,
                requires_grad=module.bias.requires_grad,
            )
    elif cls is Bilinear:
        th_mod = torch.nn.Bilinear(
            module.in1_features,
            module.in2_features,
            module.out_features,
            bias=module.bias is not None,
        )
        _assign_torch_param(
            th_mod,
            "weight",
            module.weight.data,
            torch,
            device=device,
            requires_grad=module.weight.requires_grad,
        )
        if module.bias is not None:
            _assign_torch_param(
                th_mod,
                "bias",
                module.bias.data,
                torch,
                device=device,
                requires_grad=module.bias.requires_grad,
            )
    elif cls is Flatten:
        th_mod = torch.nn.Flatten(start_dim=module.start_dim, end_dim=module.end_dim)
    elif cls is Identity:
        th_mod = torch.nn.Identity()
    elif cls is Dropout:
        th_mod = torch.nn.Dropout(p=module.p)
    elif cls is Embedding:
        th_mod = torch.nn.Embedding(
            module.num_embeddings,
            module.embedding_dim,
            padding_idx=module.padding_idx,
        )
        _assign_torch_param(
            th_mod,
            "weight",
            module.weight.data,
            torch,
            device=device,
            requires_grad=module.weight.requires_grad,
        )
    elif cls in (LoRALinear, IA3Linear):
        th_mod = _convert_peft_to_torch(
            module, device=device, merge_peft=merge_peft, torch=torch
        )

    if th_mod is None:
        th_mod = _convert_conv_pool_to_torch(module, device=device, torch=torch)
    if th_mod is None:
        th_mod = _convert_norm_to_torch(module, device=device, torch=torch)
    if th_mod is None:
        th_mod = _convert_activation_to_torch(module, torch=torch)
    if th_mod is None:
        raise NotImplementedError(
            f"Conversão MiniTorch -> PyTorch não suportada para o módulo '{cls.__name__}'."
        )

    if hasattr(th_mod, "train"):
        th_mod.train(bool(module.training))
    else:
        th_mod.training = bool(module.training)
    return th_mod


def _convert_norm_from_torch(cls_name: str, th_mod: Any) -> Optional[Module]:
    if cls_name in ("BatchNorm1d", "BatchNorm2d"):
        momentum = getattr(th_mod, "momentum", 0.1)
        if momentum is None:
            raise NotImplementedError(
                f"{cls_name} com momentum=None (média cumulativa) não é suportado no MiniTorch."
            )
        mt_cls = BatchNorm1d if cls_name == "BatchNorm1d" else BatchNorm2d
        affine = bool(getattr(th_mod, "affine", True))
        track = bool(getattr(th_mod, "track_running_stats", True))
        mt_mod = mt_cls(
            int(th_mod.num_features),
            eps=float(getattr(th_mod, "eps", 1e-5)),
            momentum=float(momentum),
            affine=affine,
            track_running_stats=track,
        )
        if affine:
            if getattr(th_mod, "weight", None) is not None:
                _copy_param_from_torch(mt_mod.weight, th_mod.weight)
            if getattr(th_mod, "bias", None) is not None:
                _copy_param_from_torch(mt_mod.bias, th_mod.bias)
        if track:
            for buf_name in ("running_mean", "running_var", "num_batches_tracked"):
                buf = getattr(th_mod, buf_name, None)
                if buf is not None:
                    _copy_buffer_from_torch(mt_mod, buf_name, buf)
        return mt_mod

    if cls_name == "LayerNorm":
        elem_affine = bool(getattr(th_mod, "elementwise_affine", True))
        ns_raw = th_mod.normalized_shape
        ns = (
            (int(ns_raw),)
            if isinstance(ns_raw, (int, np.integer))
            else tuple(int(s) for s in ns_raw)
        )
        mt_mod = LayerNorm(
            ns,
            eps=float(getattr(th_mod, "eps", 1e-5)),
            elementwise_affine=elem_affine,
        )
        if elem_affine:
            if getattr(th_mod, "weight", None) is not None:
                _copy_param_from_torch(mt_mod.weight, th_mod.weight)
            if getattr(th_mod, "bias", None) is not None:
                _copy_param_from_torch(mt_mod.bias, th_mod.bias)
            else:
                mt_mod.bias = None  # type: ignore[assignment]
        return mt_mod

    if cls_name == "GroupNorm":
        affine = bool(getattr(th_mod, "affine", True))
        mt_mod = GroupNorm(
            int(th_mod.num_groups),
            int(th_mod.num_channels),
            eps=float(getattr(th_mod, "eps", 1e-5)),
            affine=affine,
        )
        if affine:
            if getattr(th_mod, "weight", None) is not None:
                _copy_param_from_torch(mt_mod.weight, th_mod.weight)
            if getattr(th_mod, "bias", None) is not None:
                _copy_param_from_torch(mt_mod.bias, th_mod.bias)
        return mt_mod

    if cls_name == "InstanceNorm2d":
        affine = bool(getattr(th_mod, "affine", False))
        mt_mod = InstanceNorm2d(
            int(th_mod.num_features),
            eps=float(getattr(th_mod, "eps", 1e-5)),
            affine=affine,
        )
        if affine:
            if getattr(th_mod, "weight", None) is not None:
                _copy_param_from_torch(mt_mod.weight, th_mod.weight)
            if getattr(th_mod, "bias", None) is not None:
                _copy_param_from_torch(mt_mod.bias, th_mod.bias)
        return mt_mod

    return None


def _convert_conv_pool_from_torch(cls_name: str, th_mod: Any) -> Optional[Module]:
    if cls_name == "Conv1d":
        has_bias = getattr(th_mod, "bias", None) is not None
        mt_mod = Conv1d(
            int(th_mod.in_channels),
            int(th_mod.out_channels),
            int(_unwrap_1d(th_mod.kernel_size)),
            stride=int(_unwrap_1d(getattr(th_mod, "stride", 1))),
            padding=_normalize_padding_from_torch(
                getattr(th_mod, "padding", 0), is_1d=True
            ),
            dilation=int(_unwrap_1d(getattr(th_mod, "dilation", 1))),
            groups=int(getattr(th_mod, "groups", 1)),
            bias=has_bias,
        )
        _copy_param_from_torch(mt_mod.weight, th_mod.weight)
        if has_bias:
            _copy_param_from_torch(mt_mod.bias, th_mod.bias)
        return mt_mod

    if cls_name == "Conv2d":
        has_bias = getattr(th_mod, "bias", None) is not None
        mt_mod = Conv2d(
            int(th_mod.in_channels),
            int(th_mod.out_channels),
            th_mod.kernel_size,
            stride=getattr(th_mod, "stride", 1),
            padding=_normalize_padding_from_torch(getattr(th_mod, "padding", 0)),
            dilation=getattr(th_mod, "dilation", 1),
            groups=int(getattr(th_mod, "groups", 1)),
            bias=has_bias,
        )
        _copy_param_from_torch(mt_mod.weight, th_mod.weight)
        if has_bias:
            _copy_param_from_torch(mt_mod.bias, th_mod.bias)
        return mt_mod

    if cls_name == "ConvTranspose2d":
        has_bias = getattr(th_mod, "bias", None) is not None
        mt_mod = ConvTranspose2d(
            int(th_mod.in_channels),
            int(th_mod.out_channels),
            th_mod.kernel_size,
            stride=getattr(th_mod, "stride", 1),
            padding=getattr(th_mod, "padding", 0),
            output_padding=getattr(th_mod, "output_padding", 0),
            bias=has_bias,
        )
        _copy_param_from_torch(mt_mod.weight, th_mod.weight)
        if has_bias:
            _copy_param_from_torch(mt_mod.bias, th_mod.bias)
        return mt_mod

    if cls_name == "MaxPool1d":
        return MaxPool1d(
            _unwrap_1d(th_mod.kernel_size),
            stride=_unwrap_1d(getattr(th_mod, "stride", th_mod.kernel_size)),
            padding=_unwrap_1d(getattr(th_mod, "padding", 0)),
        )
    if cls_name == "MaxPool2d":
        return MaxPool2d(
            th_mod.kernel_size,
            stride=getattr(th_mod, "stride", th_mod.kernel_size),
            padding=getattr(th_mod, "padding", 0),
        )
    if cls_name == "AvgPool1d":
        return AvgPool1d(
            _unwrap_1d(th_mod.kernel_size),
            stride=_unwrap_1d(getattr(th_mod, "stride", th_mod.kernel_size)),
            padding=_unwrap_1d(getattr(th_mod, "padding", 0)),
        )
    if cls_name == "AvgPool2d":
        return AvgPool2d(
            th_mod.kernel_size,
            stride=getattr(th_mod, "stride", th_mod.kernel_size),
            padding=getattr(th_mod, "padding", 0),
        )
    if cls_name == "AdaptiveAvgPool2d":
        return AdaptiveAvgPool2d(th_mod.output_size)
    if cls_name == "AdaptiveMaxPool2d":
        return AdaptiveMaxPool2d(th_mod.output_size)
    if cls_name == "PixelShuffle":
        return PixelShuffle(int(th_mod.upscale_factor))
    if cls_name == "PixelUnshuffle":
        return PixelUnshuffle(int(th_mod.downscale_factor))
    return None


def _convert_activation_from_torch(cls_name: str, th_mod: Any) -> Optional[Module]:
    if cls_name == "ReLU":
        return ReLU()
    if cls_name == "ReLU6":
        return ReLU6()
    if cls_name == "LeakyReLU":
        return LeakyReLU(negative_slope=float(getattr(th_mod, "negative_slope", 0.01)))
    if cls_name == "ELU":
        return ELU(alpha=float(getattr(th_mod, "alpha", 1.0)))
    if cls_name == "SELU":
        return SELU()
    if cls_name == "GELU":
        return GELU(approximate=str(getattr(th_mod, "approximate", "none")))
    if cls_name == "SiLU":
        return SiLU()
    if cls_name == "Mish":
        return Mish()
    if cls_name == "Sigmoid":
        return Sigmoid()
    if cls_name == "Hardsigmoid":
        return Hardsigmoid()
    if cls_name == "Hardswish":
        return Hardswish()
    if cls_name == "Hardtanh":
        return Hardtanh(
            min_val=float(getattr(th_mod, "min_val", -1.0)),
            max_val=float(getattr(th_mod, "max_val", 1.0)),
        )
    if cls_name == "Tanh":
        return Tanh()
    if cls_name == "Softplus":
        return Softplus(beta=float(getattr(th_mod, "beta", 1.0)))
    if cls_name == "LogSigmoid":
        return LogSigmoid()
    if cls_name == "Softmax":
        dim = getattr(th_mod, "dim", -1)
        return Softmax(axis=-1 if dim is None else int(dim))
    if cls_name == "LogSoftmax":
        dim = getattr(th_mod, "dim", -1)
        return LogSoftmax(axis=-1 if dim is None else int(dim))
    return None


def convert_module_from_torch(torch_module: Any) -> Module:
    """Converte recursivamente um ``torch.nn.Module`` em ``minitorch.nn.Module``.

    Suporta contêineres (``Sequential``, ``ModuleList``, ``ModuleDict``),
    camadas padrão (``Linear``, ``Conv1d``, ``Conv2d``, ``BatchNorm1d``,
    ``BatchNorm2d``, ``LayerNorm``, ``Dropout``, ``Embedding``, ``Flatten``,
    ``Identity`` e demais camadas simétricas) e ativações padrão, copiando
    exatamente pesos, buffers e o modo ``train()``/``eval()``.
    """
    if isinstance(torch_module, Module):
        raise TypeError(
            "convert_module_from_torch espera um módulo PyTorch, não um minitorch.nn.Module."
        )
    cls_name = type(torch_module).__name__
    training_flag = bool(getattr(torch_module, "training", True))

    if cls_name == "Sequential":
        ordered = OrderedDict(
            (name, convert_module_from_torch(child))
            for name, child in _iter_torch_named_children(torch_module)
        )
        mt_seq = Sequential(ordered)
        object.__setattr__(mt_seq, "training", training_flag)
        return mt_seq

    if cls_name == "ModuleList":
        mt_list = ModuleList([convert_module_from_torch(child) for child in torch_module])
        object.__setattr__(mt_list, "training", training_flag)
        return mt_list

    if cls_name == "ModuleDict":
        mt_dict = ModuleDict(
            {str(k): convert_module_from_torch(v) for k, v in torch_module.items()}
        )
        object.__setattr__(mt_dict, "training", training_flag)
        return mt_dict

    mt_mod: Optional[Module] = None
    if cls_name == "Linear":
        has_bias = getattr(torch_module, "bias", None) is not None
        mt_mod = Linear(
            int(torch_module.in_features),
            int(torch_module.out_features),
            bias=has_bias,
        )
        _copy_param_from_torch(mt_mod.weight, torch_module.weight)
        if has_bias:
            _copy_param_from_torch(mt_mod.bias, torch_module.bias)
    elif cls_name == "Bilinear":
        has_bias = getattr(torch_module, "bias", None) is not None
        mt_mod = Bilinear(
            int(torch_module.in1_features),
            int(torch_module.in2_features),
            int(torch_module.out_features),
            bias=has_bias,
        )
        _copy_param_from_torch(mt_mod.weight, torch_module.weight)
        if has_bias:
            _copy_param_from_torch(mt_mod.bias, torch_module.bias)
    elif cls_name == "Dropout":
        mt_mod = Dropout(p=float(getattr(torch_module, "p", 0.5)))
    elif cls_name == "Embedding":
        mt_mod = Embedding(
            int(torch_module.num_embeddings),
            int(torch_module.embedding_dim),
            padding_idx=getattr(torch_module, "padding_idx", None),
        )
        _copy_param_from_torch(mt_mod.weight, torch_module.weight)
    elif cls_name == "Flatten":
        mt_mod = Flatten(
            start_dim=int(getattr(torch_module, "start_dim", 1)),
            end_dim=int(getattr(torch_module, "end_dim", -1)),
        )
    elif cls_name == "Identity":
        mt_mod = Identity()

    if mt_mod is None:
        mt_mod = _convert_conv_pool_from_torch(cls_name, torch_module)
    if mt_mod is None:
        mt_mod = _convert_norm_from_torch(cls_name, torch_module)
    if mt_mod is None:
        mt_mod = _convert_activation_from_torch(cls_name, torch_module)
    if mt_mod is None:
        raise NotImplementedError(
            f"Conversão PyTorch -> MiniTorch não suportada para o módulo '{cls_name}'."
        )

    mt_mod.train(training_flag)
    return mt_mod


# =========================================== oráculo matemático e suíte de paridade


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
    arrays: List[np.ndarray] = []
    req_flags: List[bool] = []
    for item in inputs:
        arr = np.asarray(item)
        if arr.dtype.kind in "iub":
            arrays.append(arr.copy())
            req_flags.append(False)
        else:
            arrays.append(np.asarray(arr, dtype=np.float64).copy())
            req_flags.append(True)

    mt_ins = [
        Tensor(a.copy(), requires_grad=req, dtype=a.dtype)
        for a, req in zip(arrays, req_flags)
    ]
    mt_out = mt_fn(*mt_ins)
    mt_out_arr = np.asarray(mt_out.data, dtype=np.float64)
    grad_out = np.ones_like(mt_out_arr, dtype=np.float64)
    mt_out.backward(grad_out)

    th_ins = [
        to_torch_tensor(a.copy(), requires_grad=req, torch_module=torch)
        for a, req in zip(arrays, req_flags)
    ]
    th_out = torch_fn(*th_ins)
    th_out_arr = np.asarray(_torch_tensor_to_numpy(th_out), dtype=np.float64)
    th_out.backward(torch.as_tensor(grad_out.copy()))

    out_diff = float(np.max(np.abs(mt_out_arr - th_out_arr))) if mt_out_arr.size else 0.0
    out_ok = bool(np.allclose(mt_out_arr, th_out_arr, atol=atol, rtol=rtol))

    grad_diffs: List[float] = []
    grads_ok = True
    for mt_t, th_t, req in zip(mt_ins, th_ins, req_flags):
        if not req:
            grad_diffs.append(0.0)
            continue
        mg = (
            np.zeros_like(mt_t.data, dtype=np.float64)
            if mt_t.grad is None
            else np.asarray(mt_t.grad, dtype=np.float64)
        )
        tg_raw = getattr(th_t, "grad", None)
        tg = (
            np.zeros_like(mt_t.data, dtype=np.float64)
            if tg_raw is None
            else np.asarray(_torch_tensor_to_numpy(tg_raw), dtype=np.float64)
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


def verify_module_parity(
    mt_module: Module,
    torch_module: Any,
    inputs: Union[np.ndarray, Tensor, Sequence[Any]],
    *,
    sync_weights: bool = True,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    torch_module_lib: Any = None,
) -> Dict[str, Any]:
    """Verifica paridade forward e backward de saída, entradas e todos os parâmetros nomeados.

    Quando ``sync_weights=True``, copia o ``state_dict`` e o modo ``training``
    de ``mt_module`` para ``torch_module`` antes de executar forward + backward
    nos dois frameworks, comparando a saída, cada gradiente de entrada e o
    gradiente de cada parâmetro nomeado.
    """
    torch = _require_torch(torch_module_lib)
    arrays = _normalize_input_sequence(inputs)
    mt_float_dtype = _infer_mt_floating_dtype(mt_module)
    th_device = _infer_torch_device(torch_module)

    if sync_weights:
        if mt_float_dtype is not None and hasattr(torch_module, "to"):
            th_dt = getattr(torch, mt_float_dtype.name, None)
            if th_dt is not None:
                try:
                    torch_module.to(dtype=th_dt)
                except TypeError:
                    pass
        state = export_state_dict_to_torch(
            mt_module, device=th_device, torch_module=torch
        )
        torch_module.load_state_dict(state)
        if hasattr(torch_module, "train"):
            torch_module.train(bool(mt_module.training))
        else:
            torch_module.training = bool(mt_module.training)

    th_float_dtype = _infer_torch_floating_dtype(torch_module)
    th_device = _infer_torch_device(torch_module)

    mt_module.zero_grad()
    if hasattr(torch_module, "zero_grad"):
        torch_module.zero_grad()
    elif hasattr(torch_module, "parameters"):
        for param in torch_module.parameters():
            param.grad = None

    mt_ins: List[Tensor] = []
    th_ins: List[Any] = []
    req_flags: List[bool] = []
    for arr in arrays:
        is_float = arr.dtype.kind == "f"
        mt_arr = arr.astype(mt_float_dtype) if (is_float and mt_float_dtype is not None) else arr
        th_arr = arr.astype(th_float_dtype) if (is_float and th_float_dtype is not None) else arr
        mt_ins.append(Tensor(mt_arr.copy(), requires_grad=is_float, dtype=mt_arr.dtype))
        th_ins.append(
            to_torch_tensor(
                th_arr.copy(),
                device=th_device,
                requires_grad=is_float,
                torch_module=torch,
            )
        )
        req_flags.append(is_float)

    mt_out = mt_module(*mt_ins)
    mt_out_arr = np.asarray(mt_out.data, dtype=np.float64)
    if mt_out_arr.size <= 1:
        grad_out = np.ones_like(mt_out_arr, dtype=np.float64)
    else:
        grad_out = np.linspace(0.5, 1.5, mt_out_arr.size, dtype=np.float64).reshape(
            mt_out_arr.shape
        )
    mt_out.backward(grad_out.astype(mt_out.data.dtype, copy=False))

    th_out = torch_module(*th_ins)
    th_out_raw = _torch_tensor_to_numpy(th_out)
    th_out_arr = np.asarray(th_out_raw, dtype=np.float64)
    th_grad_out = to_torch_tensor(
        grad_out.astype(th_out_raw.dtype, copy=False),
        device=th_device,
        requires_grad=False,
        torch_module=torch,
    )
    th_out.backward(th_grad_out)

    out_diff = float(np.max(np.abs(mt_out_arr - th_out_arr))) if mt_out_arr.size else 0.0
    out_ok = bool(np.allclose(mt_out_arr, th_out_arr, atol=atol, rtol=rtol))

    mt_named = dict(mt_module.named_parameters())
    th_named = dict(torch_module.named_parameters())
    if set(mt_named) != set(th_named):
        missing = sorted(set(mt_named) - set(th_named))
        extra = sorted(set(th_named) - set(mt_named))
        raise KeyError(
            "Parâmetros nomeados incompatíveis entre MiniTorch e PyTorch: "
            f"faltando={missing}, extras={extra}"
        )

    max_param_grad_diffs: Dict[str, float] = {}
    param_grads_ok = True
    for name, mt_p in mt_named.items():
        th_p = th_named[name]
        mg = (
            np.zeros_like(mt_p.data, dtype=np.float64)
            if mt_p.grad is None
            else np.asarray(mt_p.grad, dtype=np.float64)
        )
        tg_raw = getattr(th_p, "grad", None)
        tg = (
            np.zeros_like(mt_p.data, dtype=np.float64)
            if tg_raw is None
            else np.asarray(_torch_tensor_to_numpy(tg_raw), dtype=np.float64)
        )
        diff = float(np.max(np.abs(mg - tg))) if mg.size else 0.0
        max_param_grad_diffs[name] = diff
        if not np.allclose(mg, tg, atol=atol, rtol=rtol):
            param_grads_ok = False

    max_input_grad_diffs: List[float] = []
    input_grads_ok = True
    for mt_t, th_t, req in zip(mt_ins, th_ins, req_flags):
        if not req:
            max_input_grad_diffs.append(0.0)
            continue
        mg = (
            np.zeros_like(mt_t.data, dtype=np.float64)
            if mt_t.grad is None
            else np.asarray(mt_t.grad, dtype=np.float64)
        )
        tg_raw = getattr(th_t, "grad", None)
        tg = (
            np.zeros_like(mt_t.data, dtype=np.float64)
            if tg_raw is None
            else np.asarray(_torch_tensor_to_numpy(tg_raw), dtype=np.float64)
        )
        diff = float(np.max(np.abs(mg - tg))) if mg.size else 0.0
        max_input_grad_diffs.append(diff)
        if not np.allclose(mg, tg, atol=atol, rtol=rtol):
            input_grads_ok = False

    return {
        "passed": bool(out_ok and param_grads_ok and input_grads_ok),
        "max_output_diff": out_diff,
        "max_param_grad_diffs": max_param_grad_diffs,
        "max_input_grad_diffs": max_input_grad_diffs,
    }


def verify_optimizer_step_parity(
    mt_opt_factory: Callable[[List[Parameter]], Any],
    torch_opt_factory: Callable[[List[Any]], Any],
    initial_params: Sequence[Union[np.ndarray, Tensor]],
    grad_steps: Sequence[Any],
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    torch_module: Any = None,
) -> Dict[str, Any]:
    """Executa ``K`` passos idênticos em ambos os otimizadores e compara as trajetórias.

    Recebe fábricas de otimizadores para MiniTorch e PyTorch, os pesos iniciais
    e a sequência de gradientes de cada passo, retornando um relatório com
    ``passed``, ``max_param_diffs`` e ``steps``.
    """
    torch = _require_torch(torch_module)
    if not initial_params:
        raise ValueError("initial_params deve conter ao menos um parâmetro")

    init_arrays: List[np.ndarray] = []
    for item in initial_params:
        raw = item.data if isinstance(item, Tensor) else np.asarray(item)
        if raw.dtype.kind != "f":
            arr = np.asarray(raw, dtype=np.float64)
        else:
            arr = np.array(raw, copy=True)
        init_arrays.append(arr)

    mt_params: List[Parameter] = []
    th_params: List[Any] = []
    for idx, arr in enumerate(init_arrays):
        mt_p = Parameter(arr.copy(), name=f"param_{idx}")
        mt_p.data = arr.copy()
        mt_params.append(mt_p)
        th_params.append(
            to_torch_tensor(arr.copy(), requires_grad=True, torch_module=torch)
        )

    mt_opt = mt_opt_factory(mt_params)
    th_opt = torch_opt_factory(th_params)

    max_param_diffs = [0.0 for _ in init_arrays]
    all_ok = True
    n_params = len(init_arrays)

    for step_idx, raw_step in enumerate(grad_steps):
        if isinstance(raw_step, (np.ndarray, Tensor)):
            step_grads: Sequence[Any] = [raw_step]
        else:
            step_grads = list(raw_step)
        if len(step_grads) != n_params:
            raise ValueError(
                f"Passo {step_idx}: esperados {n_params} gradientes, "
                f"recebidos {len(step_grads)}"
            )

        mt_opt.zero_grad()
        th_opt.zero_grad()

        for mt_p, th_p, grad in zip(mt_params, th_params, step_grads):
            g_raw = grad.data if isinstance(grad, Tensor) else np.asarray(grad)
            g_arr = np.asarray(g_raw, dtype=mt_p.data.dtype)
            if g_arr.shape != mt_p.data.shape:
                raise ValueError(
                    f"Passo {step_idx}: gradiente com shape {g_arr.shape} "
                    f"difere do parâmetro {mt_p.data.shape}"
                )
            mt_p.grad = g_arr.copy()
            th_p.grad = to_torch_tensor(
                g_arr.copy(), requires_grad=False, torch_module=torch
            )

        mt_opt.step()
        th_opt.step()

        for i, (mt_p, th_p) in enumerate(zip(mt_params, th_params)):
            mt_arr = np.asarray(mt_p.data, dtype=np.float64)
            th_arr = np.asarray(_torch_tensor_to_numpy(th_p), dtype=np.float64)
            diff = float(np.max(np.abs(mt_arr - th_arr))) if mt_arr.size else 0.0
            if diff > max_param_diffs[i]:
                max_param_diffs[i] = diff
            if not np.allclose(mt_arr, th_arr, atol=atol, rtol=rtol):
                all_ok = False

    return {
        "passed": bool(all_ok),
        "max_param_diffs": max_param_diffs,
        "steps": len(grad_steps),
    }


# ========================================= exportação em produção e benchmarking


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


def export_torchscript(
    mt_module: Module,
    example_input: Any,
    path: Union[str, Path],
    *,
    torch_module: Any = None,
) -> Path:
    """Converte ``mt_module`` para PyTorch, faz trace TorchScript e salva em ``path``."""
    torch = _require_torch(torch_module)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    th_mod = convert_module_to_torch(mt_module, torch_module=torch)
    if hasattr(th_mod, "eval"):
        th_mod.eval()
    target_dtype = _infer_torch_floating_dtype(th_mod)
    th_input = _prepare_example_inputs(example_input, dtype=target_dtype, torch=torch)

    ctx = torch.no_grad() if hasattr(torch, "no_grad") else contextlib.nullcontext()
    with ctx:
        traced = torch.jit.trace(th_mod, th_input)
    traced.save(str(dest))
    return dest


def export_onnx_via_torch(
    mt_module: Module,
    example_input: Any,
    path: Union[str, Path],
    *,
    opset_version: int = 17,
    input_names: Sequence[str] = ("input",),
    output_names: Sequence[str] = ("output",),
    torch_module: Any = None,
) -> Path:
    """Converte ``mt_module`` para PyTorch e exporta o grafo para ONNX em ``path``."""
    torch = _require_torch(torch_module)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    th_mod = convert_module_to_torch(mt_module, torch_module=torch)
    if hasattr(th_mod, "eval"):
        th_mod.eval()
    target_dtype = _infer_torch_floating_dtype(th_mod)
    th_input = _prepare_example_inputs(example_input, dtype=target_dtype, torch=torch)

    ctx = torch.no_grad() if hasattr(torch, "no_grad") else contextlib.nullcontext()
    with ctx:
        torch.onnx.export(
            th_mod,
            th_input,
            str(dest),
            opset_version=int(opset_version),
            input_names=list(input_names),
            output_names=list(output_names),
        )
    return dest


def benchmark_vs_pytorch(
    mt_module: Module,
    inputs: Union[np.ndarray, Tensor, Sequence[Any]],
    *,
    repeats: int = 10,
    warmup: int = 2,
    device: str = "cpu",
    torch_module: Any = None,
) -> Dict[str, Any]:
    """Mede latência forward do MiniTorch vs PyTorch equivalente e valida concordância.

    Converte ``mt_module`` para PyTorch no dispositivo indicado, executa ciclos
    de aquecimento e repetição em ambos os frameworks e devolve as métricas
    ``minitorch_ms``, ``torch_ms``, ``ratio_mt_over_torch``,
    ``max_output_diff``, ``device`` e ``repeats``.
    """
    if repeats < 1:
        raise ValueError(f"repeats deve ser >= 1; recebeu {repeats}")
    if warmup < 0:
        raise ValueError(f"warmup deve ser >= 0; recebeu {warmup}")

    torch = _require_torch(torch_module)
    arrays = _normalize_input_sequence(inputs)
    th_mod = convert_module_to_torch(mt_module, device=device, torch_module=torch)
    mt_float_dtype = _infer_mt_floating_dtype(mt_module)
    th_float_dtype = _infer_torch_floating_dtype(th_mod)

    mt_ins: List[Tensor] = []
    for arr in arrays:
        if arr.dtype.kind == "f" and mt_float_dtype is not None:
            mt_arr = arr.astype(mt_float_dtype)
        else:
            mt_arr = arr
        mt_ins.append(Tensor(mt_arr.copy(), requires_grad=False, dtype=mt_arr.dtype))
    th_ins = [
        to_torch_tensor(
            arr.copy(),
            device=device,
            dtype=th_float_dtype if arr.dtype.kind == "f" else None,
            requires_grad=False,
            torch_module=torch,
        )
        for arr in arrays
    ]

    th_ctx = torch.no_grad() if hasattr(torch, "no_grad") else contextlib.nullcontext()
    with no_grad():
        for _ in range(warmup):
            mt_module(*mt_ins)
    with th_ctx:
        for _ in range(warmup):
            th_mod(*th_ins)
    _sync_device(torch, device)

    mt_out: Any = None
    t0 = time.perf_counter()
    with no_grad():
        for _ in range(repeats):
            mt_out = mt_module(*mt_ins)
    mt_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    th_out: Any = None
    _sync_device(torch, device)
    t1 = time.perf_counter()
    with th_ctx:
        for _ in range(repeats):
            th_out = th_mod(*th_ins)
    _sync_device(torch, device)
    th_ms = (time.perf_counter() - t1) * 1000.0 / repeats

    mt_arr = np.asarray(mt_out.data, dtype=np.float64)
    th_arr = np.asarray(_torch_tensor_to_numpy(th_out), dtype=np.float64)
    max_output_diff = float(np.max(np.abs(mt_arr - th_arr))) if mt_arr.size else 0.0
    ratio = float(mt_ms / th_ms) if th_ms > 0.0 else float("inf")

    return {
        "minitorch_ms": float(mt_ms),
        "torch_ms": float(th_ms),
        "ratio_mt_over_torch": ratio,
        "max_output_diff": max_output_diff,
        "device": str(device),
        "repeats": int(repeats),
    }
