#!/usr/bin/env python3
"""Ponte MiniTorch <-> PyTorch: tensores, tradutor de módulos, LoRA e paridade.

Demonstra o fluxo completo de ``minitorch.interop_torch`` 100% offline:
1. Construção de ``nn.Sequential`` (``Linear -> ReLU -> Linear``) e ``LoRALinear``.
2. Conversão de tensores (``to_torch_tensor`` / ``from_torch_tensor``) e
   ``state_dict`` (``export_state_dict_to_torch`` / ``load_torch_state_dict``).
3. Tradução bidirecional de arquiteturas com ``convert_module_to_torch``
   (incluindo fusão automática sem overhead de ``LoRALinear``) e
   ``convert_module_from_torch``.
4. Validação numérica com ``verify_forward_backward_parity``,
   ``verify_module_parity`` e medição com ``benchmark_vs_pytorch``.

Quando ``torch`` está instalado, usa o PyTorch real; caso contrário, executa o
mesmo fluxo com um dublê leve compatível com a interface duck-typed.
"""

from __future__ import annotations

import importlib.util
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import Tensor, functional as F, nn  # noqa: E402
from minitorch.interop_torch import (  # noqa: E402
    benchmark_vs_pytorch,
    convert_module_from_torch,
    convert_module_to_torch,
    export_state_dict_to_torch,
    from_torch_tensor,
    load_torch_state_dict,
    to_torch_tensor,
    verify_forward_backward_parity,
    verify_module_parity,
)
from minitorch.nn.lora import LoRALinear  # noqa: E402


def _unwrap_array(value: Any) -> np.ndarray:
    if isinstance(value, _MiniTorchTensor):
        return value._t.data
    if isinstance(value, Tensor):
        return value.data
    return np.asarray(value)


class _MiniTorchTensor:
    """Tensor duck-typed compatível com PyTorch para execução sem ``torch``."""

    def __init__(self, data: Any, requires_grad: bool = False) -> None:
        if isinstance(data, _MiniTorchTensor):
            arr = np.array(data._t.data, copy=True)
            self._t = Tensor(arr, requires_grad=requires_grad, dtype=arr.dtype)
        elif isinstance(data, Tensor):
            self._t = data
        else:
            arr = np.array(data, copy=True)
            self._t = Tensor(arr, requires_grad=requires_grad, dtype=arr.dtype)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._t.shape

    @property
    def dtype(self) -> np.dtype:
        return self._t.data.dtype

    @property
    def requires_grad(self) -> bool:
        return self._t.requires_grad

    @requires_grad.setter
    def requires_grad(self, flag: bool) -> None:
        self._t.requires_grad = bool(flag)

    @property
    def grad(self) -> Optional[_MiniTorchTensor]:
        if self._t.grad is None:
            return None
        return _MiniTorchTensor(self._t.grad, requires_grad=False)

    @grad.setter
    def grad(self, value: Optional[Any]) -> None:
        self._t.grad = None if value is None else np.array(_unwrap_array(value), copy=True)

    def is_floating_point(self) -> bool:
        return self._t.data.dtype.kind == "f"

    def to(self, device: Any = None, *, dtype: Any = None) -> _MiniTorchTensor:
        target = dtype if dtype is not None else (
            device if isinstance(device, (type, np.dtype)) else None
        )
        if target is not None:
            arr = self._t.data.astype(np.dtype(target), copy=True)
            return _MiniTorchTensor(arr, requires_grad=self.requires_grad)
        return self

    def detach(self) -> _MiniTorchTensor:
        return _MiniTorchTensor(self._t.data, requires_grad=False)

    def requires_grad_(self, flag: bool = True) -> _MiniTorchTensor:
        self._t.requires_grad = bool(flag)
        return self

    def cpu(self) -> _MiniTorchTensor:
        return self

    def clone(self) -> _MiniTorchTensor:
        return _MiniTorchTensor(self._t.data.copy(), requires_grad=self.requires_grad)

    def numpy(self) -> np.ndarray:
        return self._t.data

    def backward(self, gradient: Optional[Any] = None) -> None:
        if gradient is None:
            self._t.backward()
        else:
            grad_arr = np.asarray(_unwrap_array(gradient), dtype=self._t.data.dtype)
            self._t.backward(grad_arr)

    def __matmul__(self, other: Any) -> _MiniTorchTensor:
        rhs = other._t if isinstance(other, _MiniTorchTensor) else Tensor(np.asarray(other))
        return _MiniTorchTensor(self._t @ rhs)

    def __add__(self, other: Any) -> _MiniTorchTensor:
        rhs = other._t if isinstance(other, _MiniTorchTensor) else other
        return _MiniTorchTensor(self._t + rhs)

    def __mul__(self, other: Any) -> _MiniTorchTensor:
        rhs = other._t if isinstance(other, _MiniTorchTensor) else other
        return _MiniTorchTensor(self._t * rhs)

    def tanh(self) -> _MiniTorchTensor:
        return _MiniTorchTensor(self._t.tanh())

    def sum(self) -> _MiniTorchTensor:
        return _MiniTorchTensor(self._t.sum())


class Parameter(_MiniTorchTensor):
    """Parâmetro duck-typed equivalente a ``torch.nn.Parameter``."""

    def __init__(self, data: Any, requires_grad: bool = True) -> None:
        super().__init__(data, requires_grad=requires_grad)


class Module:
    """Base duck-typed equivalente a ``torch.nn.Module``."""

    def __init__(self) -> None:
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "training", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, Parameter):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        elif value is None and name in self._parameters:
            self._parameters.pop(name, None)
        object.__setattr__(self, name, value)

    def train(self, mode: bool = True) -> Module:
        object.__setattr__(self, "training", bool(mode))
        for child in self._modules.values():
            child.train(mode)
        return self

    def eval(self) -> Module:
        return self.train(False)

    def to(self, device: Any = None, *, dtype: Any = None) -> Module:
        target = dtype if dtype is not None else (
            device if isinstance(device, (type, np.dtype)) else None
        )
        if target is not None:
            dt = np.dtype(target)
            for name, param in list(self._parameters.items()):
                arr = param._t.data.astype(dt, copy=True)
                new_p = Parameter(arr, requires_grad=param.requires_grad)
                self._parameters[name] = new_p
                object.__setattr__(self, name, new_p)
            for child in self._modules.values():
                child.to(dtype=dt)
        return self

    def named_children(self) -> Iterator[Tuple[str, Module]]:
        return iter(self._modules.items())

    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, Parameter]]:
        for name, param in self._parameters.items():
            full = f"{prefix}.{name}" if prefix else name
            yield full, param
        for mod_name, child in self._modules.items():
            sub_prefix = f"{prefix}.{mod_name}" if prefix else mod_name
            yield from child.named_parameters(sub_prefix)

    def parameters(self) -> Iterator[Parameter]:
        for _, param in self.named_parameters():
            yield param

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.grad = None

    def load_state_dict(self, state: Mapping[str, Any], strict: bool = True) -> None:
        named = dict(self.named_parameters())
        if strict and set(named) != set(state):
            raise KeyError("chaves de state_dict incompatíveis no dublê PyTorch")
        for name, param in named.items():
            if name in state:
                arr = np.asarray(_unwrap_array(state[name]), dtype=param._t.data.dtype)
                param._t.data = arr.copy()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


class Linear(Module):
    """Camada linear duck-typed com nome idêntico a ``torch.nn.Linear``."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = Parameter(np.zeros((out_features, in_features), dtype=np.float64))
        self.bias: Optional[Parameter] = (
            Parameter(np.zeros(out_features, dtype=np.float64)) if bias else None
        )

    def forward(self, x: _MiniTorchTensor) -> _MiniTorchTensor:
        out = x._t @ self.weight._t.T
        if self.bias is not None:
            out = out + self.bias._t
        return _MiniTorchTensor(out)


class ReLU(Module):
    """Ativação ReLU duck-typed com nome idêntico a ``torch.nn.ReLU``."""

    def forward(self, x: _MiniTorchTensor) -> _MiniTorchTensor:
        return _MiniTorchTensor(F.relu(x._t))


class Sequential(Module):
    """Contêiner sequencial duck-typed com nome idêntico a ``torch.nn.Sequential``."""

    def __init__(self, *args: Any) -> None:
        super().__init__()
        if len(args) == 1 and isinstance(args[0], OrderedDict):
            for key, mod in args[0].items():
                self._modules[str(key)] = mod
        else:
            for idx, mod in enumerate(args):
                self._modules[str(idx)] = mod

    def forward(self, x: _MiniTorchTensor) -> _MiniTorchTensor:
        out = x
        for mod in self._modules.values():
            out = mod(out)
        return out


class _MiniTorchNN:
    Module = Module
    Parameter = Parameter
    Linear = Linear
    ReLU = ReLU
    Sequential = Sequential


class _MiniTorchBackend:
    """Backend PyTorch mínimo para executar o exemplo sem ``torch`` instalado."""

    nn = _MiniTorchNN
    float32 = np.float32
    float64 = np.float64
    int64 = np.int64

    @staticmethod
    def as_tensor(arr: Any) -> _MiniTorchTensor:
        return _MiniTorchTensor(np.asarray(arr), requires_grad=False)

    @staticmethod
    def tanh(x: _MiniTorchTensor) -> _MiniTorchTensor:
        return x.tanh()

    @staticmethod
    def no_grad() -> Any:
        return mt.no_grad()


def _load_torch_backend() -> Tuple[Any, bool]:
    if importlib.util.find_spec("torch") is not None:
        import torch  # type: ignore[import-not-found]

        return torch, True
    return _MiniTorchBackend(), False


def main() -> None:
    mt.manual_seed(42)
    th, is_real_torch = _load_torch_backend()
    backend_label = "torch real" if is_real_torch else "duble offline (torch nao instalado)"
    print(f"=== Ponte MiniTorch <-> PyTorch ({backend_label}) ===")

    # 1. Construção de MLP Sequential e camada adaptada com LoRALinear
    mt_mlp = nn.Sequential(
        nn.Linear(4, 8, rng=np.random.default_rng(0)),
        nn.ReLU(),
        nn.Linear(8, 2, rng=np.random.default_rng(1)),
    )
    base_lin = nn.Linear(4, 3, rng=np.random.default_rng(2))
    lora_lin = LoRALinear(base_lin, r=2, alpha=4.0, rng=np.random.default_rng(3))
    lora_lin.lora_B.data = (
        np.random.default_rng(4).normal(0.0, 0.25, size=lora_lin.lora_B.shape)
    )
    x_np = np.random.default_rng(7).standard_normal((5, 4))

    # 2. Conversão de tensores e state_dict
    t_mt = Tensor(np.array([[1.0, -2.5], [0.5, 3.0]], dtype=np.float64), requires_grad=True)
    t_th = to_torch_tensor(t_mt, torch_module=th)
    t_back = from_torch_tensor(t_th)
    tensor_diff = float(np.max(np.abs(t_back.data - t_mt.data)))
    assert t_back.requires_grad and tensor_diff < 1e-12

    mt_clone = nn.Sequential(
        nn.Linear(4, 8, rng=np.random.default_rng(10)),
        nn.ReLU(),
        nn.Linear(8, 2, rng=np.random.default_rng(11)),
    )
    exported_state = export_state_dict_to_torch(mt_mlp, torch_module=th)
    load_torch_state_dict(mt_clone, exported_state, strict=True)
    state_diff = float(np.max(np.abs(mt_clone(Tensor(x_np)).data - mt_mlp(Tensor(x_np)).data)))
    assert state_diff < 1e-12
    print(
        f"[1/4] Round-trip tensor diff={tensor_diff:.2e} | "
        f"state_dict ({len(exported_state)} tensores) diff={state_diff:.2e}"
    )

    # 3. Tradução bidirecional de módulos + fusão zero-overhead de LoRALinear
    th_mlp = convert_module_to_torch(mt_mlp, torch_module=th)
    mt_back = convert_module_from_torch(th_mlp)
    rt_diff = float(np.max(np.abs(mt_back(Tensor(x_np)).data - mt_mlp(Tensor(x_np)).data)))
    assert isinstance(mt_back, nn.Sequential) and rt_diff < 1e-12

    th_fused = convert_module_to_torch(lora_lin, merge_peft=True, torch_module=th)
    assert not lora_lin.merged and type(th_fused).__name__ == "Linear"
    mt_lora_out = lora_lin(Tensor(x_np)).data
    th_fused_out = th_fused(to_torch_tensor(x_np, torch_module=th)).detach().cpu().numpy()
    lora_diff = float(np.max(np.abs(mt_lora_out - th_fused_out)))
    assert lora_diff < 1e-10
    mt_fused = convert_module_from_torch(th_fused)
    fused_rt_diff = float(np.max(np.abs(mt_fused(Tensor(x_np)).data - mt_lora_out)))
    assert isinstance(mt_fused, nn.Linear) and fused_rt_diff < 1e-10
    print(
        f"[2/4] Traducao Sequential diff={rt_diff:.2e} | "
        f"LoRA fundido -> Linear diff={lora_diff:.2e} (original merged={lora_lin.merged})"
    )

    # 4. Paridade forward/backward (função + módulo) e benchmark comparativo
    rng_fn = np.random.default_rng(19)
    a_np = rng_fn.standard_normal((3, 4))
    b_np = rng_fn.standard_normal((4, 2))
    fn_report = verify_forward_backward_parity(
        lambda a, b: (a @ b).tanh().sum(),
        lambda a, b: th.tanh(a @ b).sum(),
        [a_np, b_np],
        torch_module=th,
    )
    assert fn_report["passed"]

    mod_report = verify_module_parity(
        mt_mlp,
        th_mlp,
        [x_np],
        sync_weights=True,
        torch_module_lib=th,
    )
    assert mod_report["passed"]
    max_param_diff = max(mod_report["max_param_grad_diffs"].values())
    max_in_diff = max(mod_report["max_input_grad_diffs"])
    print(
        f"[3/4] Paridade op passed={fn_report['passed']} "
        f"(out={fn_report['max_output_diff']:.2e}) | "
        f"modulo passed={mod_report['passed']} "
        f"(param_grad={max_param_diff:.2e}, input_grad={max_in_diff:.2e})"
    )

    bench = benchmark_vs_pytorch(
        mt_mlp,
        [x_np],
        repeats=8,
        warmup=2,
        device="cpu",
        torch_module=th,
    )
    assert bench["repeats"] == 8 and bench["max_output_diff"] < 1e-10
    print(
        f"[4/4] Benchmark ({bench['repeats']}x, {bench['device']}): "
        f"MiniTorch={bench['minitorch_ms']:.3f} ms | "
        f"PyTorch={bench['torch_ms']:.3f} ms | "
        f"razao={bench['ratio_mt_over_torch']:.2f}x | "
        f"diff={bench['max_output_diff']:.2e}"
    )


if __name__ == "__main__":
    main()
