"""Testes completos de interoperabilidade, tradução de arquiteturas e paridade com PyTorch."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pytest

import minitorch.interop_torch as interop_torch_mod
from minitorch import Tensor, nn, optim
from minitorch.interop_torch import (
    benchmark_vs_pytorch,
    convert_module_from_torch,
    convert_module_to_torch,
    export_onnx_via_torch,
    export_state_dict_to_torch,
    export_torchscript,
    from_torch_tensor,
    load_torch_checkpoint,
    load_torch_state_dict,
    save_torch_checkpoint,
    to_torch_tensor,
    verify_forward_backward_parity,
    verify_module_parity,
    verify_optimizer_step_parity,
)
from minitorch.nn.lora import LoRALinear
from minitorch.nn.peft import IA3Linear

# ========================================================== simulador offline _FakeTorch


class _FakeDType:
    def __init__(self, name: str, np_dtype: Any) -> None:
        self.name = name
        self.np_dtype = np.dtype(np_dtype)

    def __str__(self) -> str:
        return f"torch.{self.name}"


class _FakeTorchTensor:
    def __init__(
        self,
        arr: np.ndarray,
        requires_grad: bool = False,
        device: str = "cpu",
        back_fn: Optional[Callable[[np.ndarray], None]] = None,
    ) -> None:
        self._arr = np.array(arr, copy=True)
        self.requires_grad = bool(requires_grad)
        self.device = str(device)
        self.grad: Optional[_FakeTorchTensor] = None
        self._back = back_fn

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._arr.shape

    @property
    def dtype(self) -> np.dtype:
        return self._arr.dtype

    def is_floating_point(self) -> bool:
        return self._arr.dtype.kind == "f"

    def to(self, device: Any = None, *, dtype: Any = None) -> _FakeTorchTensor:
        arr = self._arr
        dev = self.device
        if isinstance(device, _FakeDType):
            arr = arr.astype(device.np_dtype)
        elif device is not None:
            dev = str(device)
        if dtype is not None:
            np_dt = dtype.np_dtype if isinstance(dtype, _FakeDType) else np.dtype(dtype)
            arr = arr.astype(np_dt)
        return _FakeTorchTensor(arr, requires_grad=self.requires_grad, device=dev)

    def detach(self) -> _FakeTorchTensor:
        return _FakeTorchTensor(self._arr, requires_grad=False, device=self.device)

    def requires_grad_(self, flag: bool = True) -> _FakeTorchTensor:
        self.requires_grad = bool(flag)
        return self

    def cpu(self) -> _FakeTorchTensor:
        return _FakeTorchTensor(self._arr, requires_grad=self.requires_grad, device="cpu")

    def numpy(self) -> np.ndarray:
        return self._arr

    def _accumulate_grad(self, grad_arr: np.ndarray) -> None:
        if not self.requires_grad:
            return
        g = np.asarray(grad_arr, dtype=self._arr.dtype)
        if self.grad is None:
            self.grad = _FakeTorchTensor(g, requires_grad=False, device=self.device)
        else:
            self.grad = _FakeTorchTensor(
                self.grad._arr + g, requires_grad=False, device=self.device
            )

    def backward(self, grad_out: Optional[_FakeTorchTensor] = None) -> None:
        g = np.ones_like(self._arr) if grad_out is None else np.array(grad_out._arr, copy=True)
        if self._back is not None:
            self._back(g)
        else:
            self._accumulate_grad(g)


class _FakeParameter(_FakeTorchTensor):
    def __init__(self, data: _FakeTorchTensor, requires_grad: bool = True) -> None:
        super().__init__(data._arr, requires_grad=requires_grad, device=data.device)


class _FakeModule:
    def __init__(self) -> None:
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "_buffers", OrderedDict())
        object.__setattr__(self, "training", True)

    def __setattr__(self, key: str, value: Any) -> None:
        d = self.__dict__
        if "_parameters" not in d:
            object.__setattr__(self, key, value)
            return
        if isinstance(value, _FakeParameter):
            d["_modules"].pop(key, None)
            d["_buffers"].pop(key, None)
            d["_parameters"][key] = value
        elif isinstance(value, _FakeModule):
            d["_parameters"].pop(key, None)
            d["_buffers"].pop(key, None)
            d["_modules"][key] = value
        elif key in d["_buffers"]:
            d["_buffers"][key] = value
        else:
            d["_parameters"].pop(key, None)
            d["_modules"].pop(key, None)
        object.__setattr__(self, key, value)

    def register_buffer(self, name: str, tensor: Optional[_FakeTorchTensor]) -> None:
        self._buffers[name] = tensor
        object.__setattr__(self, name, tensor)

    def named_children(self) -> Iterator[Tuple[str, _FakeModule]]:
        for name, mod in self._modules.items():
            if mod is not None:
                yield name, mod

    def named_modules(self, prefix: str = "") -> Iterator[Tuple[str, _FakeModule]]:
        yield prefix, self
        for name, mod in self._modules.items():
            if mod is not None:
                sub = f"{prefix}.{name}" if prefix else name
                yield from mod.named_modules(sub)

    def modules(self) -> Iterator[_FakeModule]:
        for _, mod in self.named_modules():
            yield mod

    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, _FakeParameter]]:
        for mod_prefix, mod in self.named_modules(prefix):
            for name, param in mod._parameters.items():
                if param is not None:
                    full = f"{mod_prefix}.{name}" if mod_prefix else name
                    yield full, param

    def parameters(self) -> Iterator[_FakeParameter]:
        for _, param in self.named_parameters():
            yield param

    def buffers(self) -> Iterator[_FakeTorchTensor]:
        for _, mod in self.named_modules():
            for buf in mod._buffers.values():
                if buf is not None:
                    yield buf

    def state_dict(self) -> OrderedDict[str, _FakeTorchTensor]:
        out: OrderedDict[str, _FakeTorchTensor] = OrderedDict()
        for mod_prefix, mod in self.named_modules():
            pre = f"{mod_prefix}." if mod_prefix else ""
            for name, param in mod._parameters.items():
                if param is not None:
                    out[pre + name] = param.detach()
            for name, buf in mod._buffers.items():
                if buf is not None:
                    out[pre + name] = buf.detach()
        return out

    def load_state_dict(self, state: Mapping[str, _FakeTorchTensor]) -> None:
        for mod_prefix, mod in self.named_modules():
            pre = f"{mod_prefix}." if mod_prefix else ""
            for name, param in list(mod._parameters.items()):
                key = pre + name
                if param is not None and key in state:
                    arr = np.array(state[key].detach().cpu().numpy(), copy=True)
                    setattr(mod, name, _FakeParameter(_FakeTorchTensor(arr), param.requires_grad))
            for name in list(mod._buffers.keys()):
                key = pre + name
                if key in state:
                    arr = np.array(state[key].detach().cpu().numpy(), copy=True)
                    mod.register_buffer(name, _FakeTorchTensor(arr))

    def train(self, mode: bool = True) -> _FakeModule:
        for mod in self.modules():
            object.__setattr__(mod, "training", bool(mode))
        return self

    def eval(self) -> _FakeModule:
        return self.train(False)

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.grad = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def _make_fake_nn() -> Any:
    class Sequential(_FakeModule):
        def __init__(self, *args: Any) -> None:
            super().__init__()
            if len(args) == 1 and isinstance(args[0], OrderedDict):
                for name, mod in args[0].items():
                    setattr(self, str(name), mod)
            else:
                for idx, mod in enumerate(args):
                    setattr(self, str(idx), mod)

        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            for mod in self._modules.values():
                x = mod(x)
            return x

        def __len__(self) -> int:
            return len(self._modules)

        def __getitem__(self, idx: int) -> _FakeModule:
            return list(self._modules.values())[idx]

    class ModuleList(_FakeModule):
        def __init__(self, modules: Sequence[_FakeModule] = ()) -> None:
            super().__init__()
            for idx, mod in enumerate(modules):
                setattr(self, str(idx), mod)

        def __iter__(self) -> Iterator[_FakeModule]:
            return iter(self._modules.values())

        def __len__(self) -> int:
            return len(self._modules)

        def __getitem__(self, idx: int) -> _FakeModule:
            return list(self._modules.values())[idx]

    class ModuleDict(_FakeModule):
        def __init__(self, modules: Optional[Mapping[str, _FakeModule]] = None) -> None:
            super().__init__()
            if modules is not None:
                for k, v in modules.items():
                    setattr(self, str(k), v)

        def items(self) -> Any:
            return self._modules.items()

        def __getitem__(self, key: str) -> _FakeModule:
            return self._modules[key]

    class Linear(_FakeModule):
        def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.weight = _FakeParameter(_FakeTorchTensor(np.zeros((out_features, in_features))))
            self.bias = (
                _FakeParameter(_FakeTorchTensor(np.zeros(out_features))) if bias else None
            )

        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            w = self.weight._arr
            y = x._arr @ w.T
            if self.bias is not None:
                y = y + self.bias._arr

            def _back(g: np.ndarray) -> None:
                x2 = x._arr.reshape(-1, x._arr.shape[-1])
                g2 = g.reshape(-1, g.shape[-1])
                self.weight._accumulate_grad(g2.T @ x2)
                if self.bias is not None:
                    self.bias._accumulate_grad(g2.sum(axis=0))
                gx = g @ w
                if x._back is not None:
                    x._back(gx)
                else:
                    x._accumulate_grad(gx)

            return _FakeTorchTensor(
                y, requires_grad=True, device=x.device, back_fn=_back
            )

    class Bilinear(_FakeModule):
        def __init__(
            self, in1_features: int, in2_features: int, out_features: int, bias: bool = True
        ) -> None:
            super().__init__()
            self.in1_features = in1_features
            self.in2_features = in2_features
            self.out_features = out_features
            self.weight = _FakeParameter(
                _FakeTorchTensor(np.zeros((out_features, in1_features, in2_features)))
            )
            self.bias = (
                _FakeParameter(_FakeTorchTensor(np.zeros(out_features))) if bias else None
            )

    class Flatten(_FakeModule):
        def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
            super().__init__()
            self.start_dim = start_dim
            self.end_dim = end_dim

        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            sd = self.start_dim % x._arr.ndim
            ed = self.end_dim % x._arr.ndim
            new_shape = x._arr.shape[:sd] + (-1,) + x._arr.shape[ed + 1 :]
            orig_shape = x._arr.shape

            def _back(g: np.ndarray) -> None:
                gx = g.reshape(orig_shape)
                if x._back is not None:
                    x._back(gx)
                else:
                    x._accumulate_grad(gx)

            return _FakeTorchTensor(x._arr.reshape(new_shape), True, x.device, _back)

    class Identity(_FakeModule):
        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            return x

    class Dropout(_FakeModule):
        def __init__(self, p: float = 0.5) -> None:
            super().__init__()
            self.p = p

        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            return x

    class Embedding(_FakeModule):
        def __init__(
            self, num_embeddings: int, embedding_dim: int, padding_idx: Optional[int] = None
        ) -> None:
            super().__init__()
            self.num_embeddings = num_embeddings
            self.embedding_dim = embedding_dim
            self.padding_idx = padding_idx
            self.weight = _FakeParameter(
                _FakeTorchTensor(np.zeros((num_embeddings, embedding_dim)))
            )

        def forward(self, idx: _FakeTorchTensor) -> _FakeTorchTensor:
            indices = idx._arr.astype(np.int64)
            y = self.weight._arr[indices]

            def _back(g: np.ndarray) -> None:
                gw = np.zeros_like(self.weight._arr)
                np.add.at(gw, indices, g)
                if self.padding_idx is not None:
                    gw[self.padding_idx] = 0.0
                self.weight._accumulate_grad(gw)

            return _FakeTorchTensor(y, True, idx.device, _back)

    class Conv1d(_FakeModule):
        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: Any,
            stride: Any = 1,
            padding: Any = 0,
            dilation: Any = 1,
            groups: int = 1,
            bias: bool = True,
        ) -> None:
            super().__init__()
            k = (kernel_size,) if isinstance(kernel_size, int) else tuple(kernel_size)
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.kernel_size = k
            self.stride = (stride,) if isinstance(stride, int) else tuple(stride)
            self.padding = (
                padding
                if isinstance(padding, str)
                else ((padding,) if isinstance(padding, int) else tuple(padding))
            )
            self.dilation = (dilation,) if isinstance(dilation, int) else tuple(dilation)
            self.groups = groups
            self.weight = _FakeParameter(
                _FakeTorchTensor(np.zeros((out_channels, in_channels // groups, k[0])))
            )
            self.bias = (
                _FakeParameter(_FakeTorchTensor(np.zeros(out_channels))) if bias else None
            )

    class Conv2d(_FakeModule):
        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: Any,
            stride: Any = 1,
            padding: Any = 0,
            dilation: Any = 1,
            groups: int = 1,
            bias: bool = True,
        ) -> None:
            super().__init__()
            k = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.kernel_size = k
            self.stride = (stride, stride) if isinstance(stride, int) else tuple(stride)
            self.padding = (
                padding
                if isinstance(padding, str)
                else ((padding, padding) if isinstance(padding, int) else tuple(padding))
            )
            self.dilation = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
            self.groups = groups
            self.weight = _FakeParameter(
                _FakeTorchTensor(np.zeros((out_channels, in_channels // groups, k[0], k[1])))
            )
            self.bias = (
                _FakeParameter(_FakeTorchTensor(np.zeros(out_channels))) if bias else None
            )

    class ConvTranspose2d(_FakeModule):
        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: Any,
            stride: Any = 1,
            padding: Any = 0,
            output_padding: Any = 0,
            bias: bool = True,
        ) -> None:
            super().__init__()
            k = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.kernel_size = k
            self.stride = stride
            self.padding = padding
            self.output_padding = output_padding
            self.weight = _FakeParameter(
                _FakeTorchTensor(np.zeros((in_channels, out_channels, k[0], k[1])))
            )
            self.bias = (
                _FakeParameter(_FakeTorchTensor(np.zeros(out_channels))) if bias else None
            )

    class _Pool(_FakeModule):
        def __init__(self, kernel_size: Any, stride: Any = None, padding: Any = 0) -> None:
            super().__init__()
            self.kernel_size = kernel_size
            self.stride = kernel_size if stride is None else stride
            self.padding = padding

    class MaxPool1d(_Pool):
        pass

    class MaxPool2d(_Pool):
        pass

    class AvgPool1d(_Pool):
        pass

    class AvgPool2d(_Pool):
        pass

    class AdaptiveAvgPool2d(_FakeModule):
        def __init__(self, output_size: Any) -> None:
            super().__init__()
            self.output_size = output_size

    class AdaptiveMaxPool2d(_FakeModule):
        def __init__(self, output_size: Any) -> None:
            super().__init__()
            self.output_size = output_size

    class PixelShuffle(_FakeModule):
        def __init__(self, upscale_factor: int) -> None:
            super().__init__()
            self.upscale_factor = upscale_factor

    class PixelUnshuffle(_FakeModule):
        def __init__(self, downscale_factor: int) -> None:
            super().__init__()
            self.downscale_factor = downscale_factor

    class _BatchNorm(_FakeModule):
        def __init__(
            self,
            num_features: int,
            eps: float = 1e-5,
            momentum: Optional[float] = 0.1,
            affine: bool = True,
            track_running_stats: bool = True,
        ) -> None:
            super().__init__()
            self.num_features = num_features
            self.eps = eps
            self.momentum = momentum
            self.affine = affine
            self.track_running_stats = track_running_stats
            if affine:
                self.weight = _FakeParameter(_FakeTorchTensor(np.ones(num_features)))
                self.bias = _FakeParameter(_FakeTorchTensor(np.zeros(num_features)))
            else:
                self.weight = None
                self.bias = None
            if track_running_stats:
                self.register_buffer("running_mean", _FakeTorchTensor(np.zeros(num_features)))
                self.register_buffer("running_var", _FakeTorchTensor(np.ones(num_features)))
                self.register_buffer(
                    "num_batches_tracked", _FakeTorchTensor(np.array(0, dtype=np.int64))
                )
            else:
                self.register_buffer("running_mean", None)
                self.register_buffer("running_var", None)
                self.register_buffer("num_batches_tracked", None)

        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            if self.training or self.running_mean is None:
                mean = x._arr.mean(axis=0)
                var = x._arr.var(axis=0)
            else:
                mean = self.running_mean._arr
                var = self.running_var._arr
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = (x._arr - mean) * inv_std
            y = x_hat
            if self.affine and self.weight is not None and self.bias is not None:
                y = x_hat * self.weight._arr + self.bias._arr

            def _back(g: np.ndarray) -> None:
                if self.affine and self.weight is not None and self.bias is not None:
                    self.weight._accumulate_grad((g * x_hat).sum(axis=0))
                    self.bias._accumulate_grad(g.sum(axis=0))
                    g_hat = g * self.weight._arr
                else:
                    g_hat = g
                if not self.training and self.running_mean is not None:
                    gx = g_hat * inv_std
                else:
                    n = x._arr.shape[0]
                    gx = (
                        (1.0 / n)
                        * inv_std
                        * (n * g_hat - g_hat.sum(axis=0) - x_hat * (g_hat * x_hat).sum(axis=0))
                    )
                if x._back is not None:
                    x._back(gx)
                else:
                    x._accumulate_grad(gx)

            return _FakeTorchTensor(y, True, x.device, _back)

    class BatchNorm1d(_BatchNorm):
        pass

    class BatchNorm2d(_BatchNorm):
        pass

    class LayerNorm(_FakeModule):
        def __init__(
            self,
            normalized_shape: Any,
            eps: float = 1e-5,
            elementwise_affine: bool = True,
        ) -> None:
            super().__init__()
            ns = (
                (normalized_shape,)
                if isinstance(normalized_shape, int)
                else tuple(normalized_shape)
            )
            self.normalized_shape = ns
            self.eps = eps
            self.elementwise_affine = elementwise_affine
            if elementwise_affine:
                self.weight = _FakeParameter(_FakeTorchTensor(np.ones(ns)))
                self.bias = _FakeParameter(_FakeTorchTensor(np.zeros(ns)))
            else:
                self.weight = None
                self.bias = None

        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            axes = tuple(range(x._arr.ndim - len(self.normalized_shape), x._arr.ndim))
            mean = x._arr.mean(axis=axes, keepdims=True)
            var = x._arr.var(axis=axes, keepdims=True)
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = (x._arr - mean) * inv_std
            y = x_hat
            if self.elementwise_affine and self.weight is not None:
                y = y * self.weight._arr
            if self.elementwise_affine and self.bias is not None:
                y = y + self.bias._arr

            def _back(g: np.ndarray) -> None:
                lead = tuple(range(x._arr.ndim - len(self.normalized_shape)))
                if self.elementwise_affine and self.weight is not None:
                    self.weight._accumulate_grad((g * x_hat).sum(axis=lead))
                    g_hat = g * self.weight._arr
                else:
                    g_hat = g
                if self.elementwise_affine and self.bias is not None:
                    self.bias._accumulate_grad(g.sum(axis=lead))
                d = int(np.prod(self.normalized_shape))
                gx = (
                    (1.0 / d)
                    * inv_std
                    * (
                        d * g_hat
                        - g_hat.sum(axis=axes, keepdims=True)
                        - x_hat * (g_hat * x_hat).sum(axis=axes, keepdims=True)
                    )
                )
                if x._back is not None:
                    x._back(gx)
                else:
                    x._accumulate_grad(gx)

            return _FakeTorchTensor(y, True, x.device, _back)

    class GroupNorm(_FakeModule):
        def __init__(
            self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True
        ) -> None:
            super().__init__()
            self.num_groups = num_groups
            self.num_channels = num_channels
            self.eps = eps
            self.affine = affine
            if affine:
                self.weight = _FakeParameter(_FakeTorchTensor(np.ones(num_channels)))
                self.bias = _FakeParameter(_FakeTorchTensor(np.zeros(num_channels)))
            else:
                self.weight = None
                self.bias = None

    class InstanceNorm2d(_FakeModule):
        def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False) -> None:
            super().__init__()
            self.num_features = num_features
            self.eps = eps
            self.affine = affine
            if affine:
                self.weight = _FakeParameter(_FakeTorchTensor(np.ones(num_features)))
                self.bias = _FakeParameter(_FakeTorchTensor(np.zeros(num_features)))
            else:
                self.weight = None
                self.bias = None

    class ReLU(_FakeModule):
        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            mask = x._arr > 0
            y = np.where(mask, x._arr, 0.0)

            def _back(g: np.ndarray) -> None:
                gx = np.where(mask, g, 0.0)
                if x._back is not None:
                    x._back(gx)
                else:
                    x._accumulate_grad(gx)

            return _FakeTorchTensor(y, True, x.device, _back)

    class ReLU6(_FakeModule):
        pass

    class LeakyReLU(_FakeModule):
        def __init__(self, negative_slope: float = 0.01) -> None:
            super().__init__()
            self.negative_slope = negative_slope

    class ELU(_FakeModule):
        def __init__(self, alpha: float = 1.0) -> None:
            super().__init__()
            self.alpha = alpha

    class SELU(_FakeModule):
        pass

    class GELU(_FakeModule):
        def __init__(self, approximate: str = "none") -> None:
            super().__init__()
            self.approximate = approximate

        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            c = np.sqrt(2.0 / np.pi)
            inner = c * (x._arr + 0.044715 * (x._arr**3))
            th = np.tanh(inner)
            y = 0.5 * x._arr * (1.0 + th)
            return _FakeTorchTensor(y, True, x.device)

    class SiLU(_FakeModule):
        pass

    class Mish(_FakeModule):
        pass

    class Sigmoid(_FakeModule):
        pass

    class Hardsigmoid(_FakeModule):
        pass

    class Hardswish(_FakeModule):
        pass

    class Hardtanh(_FakeModule):
        def __init__(self, min_val: float = -1.0, max_val: float = 1.0) -> None:
            super().__init__()
            self.min_val = min_val
            self.max_val = max_val

    class Tanh(_FakeModule):
        pass

    class Softplus(_FakeModule):
        def __init__(self, beta: float = 1.0) -> None:
            super().__init__()
            self.beta = beta

    class LogSigmoid(_FakeModule):
        pass

    class Softmax(_FakeModule):
        def __init__(self, dim: Optional[int] = None) -> None:
            super().__init__()
            self.dim = dim

    class LogSoftmax(_FakeModule):
        def __init__(self, dim: Optional[int] = None) -> None:
            super().__init__()
            self.dim = dim

    class _NNNamespace:
        pass

    ns = _NNNamespace()
    for obj in (
        Sequential,
        ModuleList,
        ModuleDict,
        Linear,
        Bilinear,
        Flatten,
        Identity,
        Dropout,
        Embedding,
        Conv1d,
        Conv2d,
        ConvTranspose2d,
        MaxPool1d,
        MaxPool2d,
        AvgPool1d,
        AvgPool2d,
        AdaptiveAvgPool2d,
        AdaptiveMaxPool2d,
        PixelShuffle,
        PixelUnshuffle,
        BatchNorm1d,
        BatchNorm2d,
        LayerNorm,
        GroupNorm,
        InstanceNorm2d,
        ReLU,
        ReLU6,
        LeakyReLU,
        ELU,
        SELU,
        GELU,
        SiLU,
        Mish,
        Sigmoid,
        Hardsigmoid,
        Hardswish,
        Hardtanh,
        Tanh,
        Softplus,
        LogSigmoid,
        Softmax,
        LogSoftmax,
    ):
        setattr(ns, obj.__name__, obj)
    setattr(ns, "Parameter", _FakeParameter)
    setattr(ns, "Module", _FakeModule)
    return ns


class _FakeSGD:
    def __init__(
        self,
        params: Sequence[_FakeTorchTensor],
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        self.params = list(params)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self._bufs: Dict[int, np.ndarray] = {}

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad._arr.copy()
            if self.weight_decay:
                g = g + self.weight_decay * p._arr
            if self.momentum:
                buf = self._bufs.get(idx)
                buf = g.copy() if buf is None else self.momentum * buf + g
                self._bufs[idx] = buf
                g = buf
            p._arr = p._arr - self.lr * g


class _FakeAdam:
    def __init__(
        self,
        params: Sequence[_FakeTorchTensor],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        self.params = list(params)
        self.lr = float(lr)
        self.b1, self.b2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self._state: Dict[int, Dict[str, Any]] = {}

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            st = self._state.setdefault(
                idx,
                {
                    "t": 0,
                    "m": np.zeros_like(p._arr),
                    "v": np.zeros_like(p._arr),
                },
            )
            st["t"] += 1
            g = p.grad._arr
            st["m"] = self.b1 * st["m"] + (1.0 - self.b1) * g
            st["v"] = self.b2 * st["v"] + (1.0 - self.b2) * (g * g)
            m_hat = st["m"] / (1.0 - self.b1 ** st["t"])
            v_hat = st["v"] / (1.0 - self.b2 ** st["t"])
            p._arr = p._arr - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class _FakeTracedModule:
    def __init__(self, mod: _FakeModule, example_input: Any, output: Any) -> None:
        self.mod = mod
        self.example_input = example_input
        self.output = output
        self.saved_paths: List[str] = []

    def save(self, path: str) -> None:
        Path(path).write_bytes(b"FAKE_TORCHSCRIPT_V1")
        self.saved_paths.append(path)


class _FakeJIT:
    def __init__(self) -> None:
        self.traced: List[_FakeTracedModule] = []

    def trace(self, mod: _FakeModule, example_input: Any) -> _FakeTracedModule:
        args = example_input if isinstance(example_input, tuple) else (example_input,)
        out = mod(*args)
        traced = _FakeTracedModule(mod, example_input, out)
        self.traced.append(traced)
        return traced


class _FakeONNX:
    def __init__(self) -> None:
        self.exports: List[Dict[str, Any]] = []

    def export(
        self,
        mod: _FakeModule,
        example_input: Any,
        path: str,
        *,
        opset_version: int = 17,
        input_names: Sequence[str] = ("input",),
        output_names: Sequence[str] = ("output",),
    ) -> None:
        args = example_input if isinstance(example_input, tuple) else (example_input,)
        out = mod(*args)
        Path(path).write_bytes(b"FAKE_ONNX_V1")
        self.exports.append(
            {
                "mod": mod,
                "training": mod.training,
                "path": path,
                "opset_version": opset_version,
                "input_names": list(input_names),
                "output_names": list(output_names),
                "output": out,
            }
        )


class _FakeOptimNamespace:
    SGD = _FakeSGD
    Adam = _FakeAdam


class _FakeTorch:
    float32 = _FakeDType("float32", np.float32)
    float64 = _FakeDType("float64", np.float64)
    int64 = _FakeDType("int64", np.int64)
    bool = _FakeDType("bool", np.bool_)

    def __init__(self) -> None:
        self.nn = _make_fake_nn()
        self.optim = _FakeOptimNamespace()
        self.jit = _FakeJIT()
        self.onnx = _FakeONNX()
        self._saved: Dict[str, Any] = {}
        self.load_calls: List[Dict[str, Any]] = []

    @staticmethod
    def as_tensor(arr: np.ndarray) -> _FakeTorchTensor:
        return _FakeTorchTensor(np.asarray(arr))

    @staticmethod
    def no_grad() -> Any:
        return contextlib.nullcontext()

    def save(self, obj: Any, path: str) -> None:
        self._saved[path] = obj
        Path(path).write_bytes(b"FAKE_PT_CHECKPOINT")

    def load(
        self, path: str, map_location: str = "cpu", weights_only: bool = True
    ) -> Any:
        self.load_calls.append(
            {"path": path, "map_location": map_location, "weights_only": weights_only}
        )
        assert map_location == "cpu" and weights_only is True
        return self._saved[path]


# ============================================================ testes offline completos


def test_lazy_import_and_missing_torch_error(monkeypatch):
    # O módulo nunca importa torch em nível de topo e erro traz orientação clara
    def _fail_import(name: str) -> Any:
        raise ImportError(f"No module named {name!r}")

    monkeypatch.setattr(importlib, "import_module", _fail_import)
    with pytest.raises(ImportError, match="minitorch\\[torch\\]"):
        to_torch_tensor(Tensor([1.0, 2.0]))


def test_tensor_roundtrip_dtypes_device_and_requires_grad():
    fake = _FakeTorch()
    cases = [
        (np.array([1.5, -2.5], dtype=np.float32), True),
        (np.array([3.25, 0.5], dtype=np.float64), True),
        (np.array([1, 2, 3], dtype=np.int64), False),
        (np.array([True, False, True], dtype=np.bool_), False),
    ]
    for arr, req in cases:
        t_mt = Tensor(arr, requires_grad=req, dtype=arr.dtype)
        t_th = to_torch_tensor(t_mt, device="cuda:0", torch_module=fake)
        assert t_th.dtype == arr.dtype
        assert t_th.device == "cuda:0"
        assert t_th.requires_grad is req
        t_back = from_torch_tensor(t_th)
        assert t_back.data.dtype == arr.dtype
        assert t_back.requires_grad is req
        np.testing.assert_array_equal(t_back.data, arr)

    # Override explícito de dtype e requires_grad (via string, np.dtype e torch.dtype)
    base = Tensor(np.array([1.0, 2.0], dtype=np.float64), requires_grad=True)
    as_f32 = to_torch_tensor(base, dtype=fake.float32, requires_grad=False, torch_module=fake)
    assert as_f32.dtype == np.float32 and as_f32.requires_grad is False
    as_i64 = to_torch_tensor(base, dtype="int64", torch_module=fake)
    assert as_i64.dtype == np.int64 and as_i64.requires_grad is False
    as_mps = to_torch_tensor(base, device="mps", dtype=np.float32, torch_module=fake)
    assert as_mps.device == "mps" and as_mps.dtype == np.float32 and as_mps.requires_grad is True


def test_state_dict_and_checkpoint_roundtrip(tmp_path):
    fake = _FakeTorch()
    rng = np.random.default_rng(7)
    src = nn.Sequential(nn.Linear(4, 3, rng=rng), nn.BatchNorm1d(3), nn.Linear(3, 2, rng=rng))
    src[1].running_mean[...] = np.array([0.1, -0.2, 0.3])
    src[1].running_var[...] = np.array([1.5, 0.8, 2.1])
    src[1].num_batches_tracked[...] = 9

    dst = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3), nn.Linear(3, 2))
    exported = export_state_dict_to_torch(src, device="cpu", torch_module=fake)
    assert set(exported.keys()) == set(src.state_dict().keys())
    load_torch_state_dict(dst, exported, strict=True)
    for key, arr in src.state_dict().items():
        np.testing.assert_allclose(dst.state_dict()[key], arr)

    ckpt_path = tmp_path / "nested" / "model.pt"
    saved_path = save_torch_checkpoint(src, ckpt_path, torch_module=fake)
    assert saved_path == ckpt_path and ckpt_path.exists()

    dst2 = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3), nn.Linear(3, 2))
    load_torch_checkpoint(dst2, ckpt_path, strict=True, torch_module=fake)
    assert fake.load_calls[-1]["weights_only"] is True
    assert fake.load_calls[-1]["map_location"] == "cpu"
    for key, arr in src.state_dict().items():
        np.testing.assert_allclose(dst2.state_dict()[key], arr)


def test_convert_module_to_torch_containers_layers_and_activations():
    fake = _FakeTorch()
    rng = np.random.default_rng(12)

    bn1 = nn.BatchNorm1d(4, eps=1e-4, momentum=0.2)
    bn1.running_mean[...] = np.array([0.2, 0.4, -0.1, 0.5])
    bn1.running_var[...] = np.array([1.2, 0.9, 1.8, 0.7])
    bn1.num_batches_tracked[...] = 5
    bn1.eval()

    bn2 = nn.BatchNorm2d(2, affine=False, track_running_stats=False)
    ln = nn.LayerNorm(4, eps=1e-6)
    gn = nn.GroupNorm(2, 4, eps=1e-4)
    inst = nn.InstanceNorm2d(2, affine=True)

    activations = nn.ModuleList(
        [
            nn.ReLU(),
            nn.ReLU6(),
            nn.LeakyReLU(0.2),
            nn.ELU(0.5),
            nn.SELU(),
            nn.GELU("tanh"),
            nn.SiLU(),
            nn.Mish(),
            nn.Sigmoid(),
            nn.Hardsigmoid(),
            nn.Hardswish(),
            nn.Hardtanh(-2.0, 2.0),
            nn.Tanh(),
            nn.Softplus(2.0),
            nn.LogSigmoid(),
            nn.Softmax(axis=1),
            nn.LogSoftmax(axis=-1),
        ]
    )

    conv_block = nn.ModuleDict(
        {
            "c1": nn.Conv1d(2, 3, kernel_size=3, stride=2, padding=1, dilation=2, rng=rng),
            "c2": nn.Conv2d(2, 4, kernel_size=(3, 2), stride=1, padding="same", groups=2, rng=rng),
            "ct": nn.ConvTranspose2d(4, 2, kernel_size=2, stride=2, output_padding=1, rng=rng),
            "mp1": nn.MaxPool1d(2, stride=2, padding=0),
            "mp2": nn.MaxPool2d(2, stride=2, padding=1),
            "ap1": nn.AvgPool1d(3, stride=1, padding=1),
            "ap2": nn.AvgPool2d((2, 2), stride=2),
            "aap": nn.AdaptiveAvgPool2d((1, 2)),
            "amp": nn.AdaptiveMaxPool2d(2),
            "ps": nn.PixelShuffle(2),
            "pu": nn.PixelUnshuffle(2),
        }
    )

    named_seq = nn.Sequential(
        OrderedDict(
            [
                ("emb", nn.Embedding(10, 4, padding_idx=0, rng=rng)),
                ("lin", nn.Linear(4, 4, bias=False, rng=rng)),
                ("bilin", nn.Bilinear(4, 4, 3, rng=rng)),
                ("flat", nn.Flatten(1, -1)),
                ("id", nn.Identity()),
                ("drop", nn.Dropout(0.25)),
                ("bn1", bn1),
                ("bn2", bn2),
                ("ln", ln),
                ("gn", gn),
                ("inst", inst),
                ("acts", activations),
                ("convs", conv_block),
            ]
        )
    )

    th_root = convert_module_to_torch(named_seq, device="cpu", torch_module=fake)
    assert type(th_root).__name__ == "Sequential"
    assert th_root.training is True
    assert th_root._modules["bn1"].training is False
    assert th_root._modules["lin"].bias is None
    np.testing.assert_allclose(
        th_root._modules["lin"].weight.numpy(), named_seq._modules["lin"].weight.data
    )
    np.testing.assert_allclose(
        th_root._modules["bn1"].running_mean.numpy(), bn1.running_mean
    )
    np.testing.assert_allclose(
        th_root._modules["bn1"].running_var.numpy(), bn1.running_var
    )
    assert int(th_root._modules["bn1"].num_batches_tracked.numpy()) == 5
    assert th_root._modules["bn2"].affine is False
    assert th_root._modules["bn2"].track_running_stats is False
    assert th_root._modules["emb"].padding_idx == 0
    assert th_root._modules["drop"].p == pytest.approx(0.25)

    th_acts = th_root._modules["acts"]
    assert len(th_acts) == 17
    assert th_acts[2].negative_slope == pytest.approx(0.2)
    assert th_acts[3].alpha == pytest.approx(0.5)
    assert th_acts[5].approximate == "tanh"
    assert th_acts[11].min_val == pytest.approx(-2.0)
    assert th_acts[11].max_val == pytest.approx(2.0)
    assert th_acts[13].beta == pytest.approx(2.0)
    assert th_acts[15].dim == 1
    assert th_acts[16].dim == -1

    th_convs = th_root._modules["convs"]
    assert th_convs["c1"].dilation == (2,)
    assert th_convs["c2"].groups == 2 and th_convs["c2"].padding == "same"
    assert th_convs["ct"].output_padding == 1
    assert th_convs["ps"].upscale_factor == 2
    assert th_convs["pu"].downscale_factor == 2


def test_convert_module_to_torch_unsupported_raises_not_implemented():
    fake = _FakeTorch()

    class CustomUnsupportedBlock(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return x

    with pytest.raises(NotImplementedError, match="CustomUnsupportedBlock"):
        convert_module_to_torch(CustomUnsupportedBlock(), torch_module=fake)

    with pytest.raises(TypeError, match="minitorch.nn.Module"):
        convert_module_to_torch("not-a-module", torch_module=fake)  # type: ignore[arg-type]


def test_convert_module_to_torch_lora_and_ia3_fusion_non_mutating():
    fake = _FakeTorch()
    rng = np.random.default_rng(99)
    x_np = rng.standard_normal((3, 5))

    # 1) LoRALinear não-mesclado: funde W + (alpha/r) * B @ A sem mutar fonte
    base_lora = nn.Linear(5, 4, rng=rng)
    base_lora.bias.data = rng.standard_normal(4)
    lora = LoRALinear(base_lora, r=2, alpha=6.0, rng=rng)
    lora.lora_B.data = rng.standard_normal((4, 2))
    orig_w = lora.base.weight.data.copy()
    orig_a = lora.lora_A.data.copy()
    orig_b = lora.lora_B.data.copy()

    th_lora = convert_module_to_torch(lora, merge_peft=True, torch_module=fake)
    assert type(th_lora).__name__ == "Linear"
    expected_w = orig_w + (6.0 / 2.0) * (orig_b @ orig_a)
    np.testing.assert_allclose(th_lora.weight.numpy(), expected_w, atol=1e-12)
    np.testing.assert_allclose(th_lora.bias.numpy(), lora.base.bias.data, atol=1e-12)
    # Módulo original intacto
    assert lora.merged is False
    np.testing.assert_array_equal(lora.base.weight.data, orig_w)
    np.testing.assert_array_equal(lora.lora_A.data, orig_a)
    np.testing.assert_array_equal(lora.lora_B.data, orig_b)

    # Concordância exata no forward
    mt_out = lora(Tensor(x_np)).data
    th_out = th_lora(to_torch_tensor(x_np, torch_module=fake)).numpy()
    np.testing.assert_allclose(th_out, mt_out, atol=1e-12)

    # Caso LoRA já mesclado não soma delta duas vezes
    lora.merge()
    th_lora_already = convert_module_to_torch(lora, merge_peft=True, torch_module=fake)
    np.testing.assert_allclose(th_lora_already.weight.numpy(), expected_w, atol=1e-12)

    # merge_peft=False lança NotImplementedError explícito
    with pytest.raises(NotImplementedError, match="LoRALinear"):
        convert_module_to_torch(lora, merge_peft=False, torch_module=fake)

    # 2) IA3Linear (padrão e feedforward, incluindo bias não nulo) sem mutar fonte
    for is_ff in (False, True):
        base_ia3 = nn.Linear(5, 4, rng=rng)
        base_ia3.bias.data = rng.standard_normal(4)
        ia3 = IA3Linear(base_ia3, is_feedforward=is_ff)
        ia3.ia3_l.data = rng.normal(1.2, 0.3, size=ia3.ia3_l.data.shape)
        w_before = ia3.base.weight.data.copy()
        b_before = ia3.base.bias.data.copy()

        th_ia3 = convert_module_to_torch(ia3, merge_peft=True, torch_module=fake)
        assert type(th_ia3).__name__ == "Linear"
        assert ia3.merged is False
        np.testing.assert_array_equal(ia3.base.weight.data, w_before)
        np.testing.assert_array_equal(ia3.base.bias.data, b_before)

        mt_y = ia3(Tensor(x_np)).data
        th_y = th_ia3(to_torch_tensor(x_np, torch_module=fake)).numpy()
        np.testing.assert_allclose(th_y, mt_y, atol=1e-12)

        with pytest.raises(NotImplementedError, match="IA3Linear"):
            convert_module_to_torch(ia3, merge_peft=False, torch_module=fake)

    # PEFT dentro de Sequential é fundido recursivamente
    seq_peft = nn.Sequential(
        LoRALinear(nn.Linear(5, 4, rng=rng), r=2, alpha=4.0, rng=rng),
        nn.ReLU(),
        IA3Linear(nn.Linear(4, 2, rng=rng), is_feedforward=True),
    )
    seq_peft[0].lora_B.data = rng.standard_normal((4, 2))
    seq_peft[2].ia3_l.data = rng.normal(1.0, 0.2, size=(4,))
    th_seq = convert_module_to_torch(seq_peft, merge_peft=True, torch_module=fake)
    assert type(th_seq[0]).__name__ == "Linear" and type(th_seq[2]).__name__ == "Linear"
    np.testing.assert_allclose(
        th_seq(to_torch_tensor(x_np, torch_module=fake)).numpy(),
        seq_peft(Tensor(x_np)).data,
        atol=1e-12,
    )


def test_convert_module_from_torch_roundtrip_and_errors():
    fake = _FakeTorch()
    rng = np.random.default_rng(21)

    th_bn1 = fake.nn.BatchNorm1d(4, eps=1e-4, momentum=0.15)
    th_bn1.weight = _FakeParameter(_FakeTorchTensor(np.array([1.1, 0.9, 1.2, 0.8])))
    th_bn1.bias = _FakeParameter(_FakeTorchTensor(np.array([0.1, -0.1, 0.2, 0.0])))
    th_bn1.running_mean = _FakeTorchTensor(np.array([0.3, -0.2, 0.1, 0.5]))
    th_bn1.running_var = _FakeTorchTensor(np.array([1.4, 0.8, 1.1, 0.9]))
    th_bn1.num_batches_tracked = _FakeTorchTensor(np.array(12, dtype=np.int64))
    th_bn1.eval()

    th_lin1 = fake.nn.Linear(5, 4)
    th_lin1.weight = _FakeParameter(_FakeTorchTensor(rng.standard_normal((4, 5))))
    th_lin1.bias = _FakeParameter(_FakeTorchTensor(rng.standard_normal(4)))
    th_ln = fake.nn.LayerNorm(4, eps=1e-5)
    th_ln.weight = _FakeParameter(_FakeTorchTensor(np.array([1.2, 0.8, 1.0, 1.5])))
    th_ln.bias = _FakeParameter(_FakeTorchTensor(np.array([0.05, -0.05, 0.1, 0.0])))
    th_lin2 = fake.nn.Linear(4, 2)
    th_lin2.weight = _FakeParameter(_FakeTorchTensor(rng.standard_normal((2, 4))))
    th_lin2.bias = _FakeParameter(_FakeTorchTensor(rng.standard_normal(2)))

    th_mlp = fake.nn.Sequential(th_lin1, fake.nn.ReLU(), th_bn1, th_ln, th_lin2)
    th_mlp.eval()
    mt_mlp = convert_module_from_torch(th_mlp)

    assert isinstance(mt_mlp, nn.Sequential)
    assert mt_mlp.training is False
    assert mt_mlp[2].training is False
    assert int(mt_mlp[2].num_batches_tracked) == 12
    x_np = rng.standard_normal((4, 5))
    np.testing.assert_allclose(
        mt_mlp(Tensor(x_np)).data,
        th_mlp(to_torch_tensor(x_np, torch_module=fake)).numpy(),
        atol=1e-12,
    )

    # Contêineres, convoluções 1D/2D (tuplas PyTorch), Embedding, Dropout e ativações
    th_c1 = fake.nn.Conv1d(3, 5, kernel_size=(3,), stride=(2,), padding="valid", dilation=(1,))
    th_c1.weight = _FakeParameter(_FakeTorchTensor(rng.standard_normal((5, 3, 3))))
    th_c2 = fake.nn.Conv2d(3, 4, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    th_c2.weight = _FakeParameter(_FakeTorchTensor(rng.standard_normal((4, 3, 3, 3))))
    th_emb = fake.nn.Embedding(8, 3, padding_idx=0)
    th_emb.weight = _FakeParameter(_FakeTorchTensor(rng.standard_normal((8, 3))))

    th_bundle = fake.nn.ModuleDict(
        {
            "c1": th_c1,
            "c2": th_c2,
            "bn2": fake.nn.BatchNorm2d(4),
            "emb": th_emb,
            "drop": fake.nn.Dropout(0.3),
            "flat": fake.nn.Flatten(1, -1),
            "id": fake.nn.Identity(),
            "acts": fake.nn.ModuleList(
                [
                    fake.nn.ReLU(),
                    fake.nn.GELU("tanh"),
                    fake.nn.SiLU(),
                    fake.nn.Tanh(),
                    fake.nn.Sigmoid(),
                    fake.nn.LeakyReLU(0.1),
                    fake.nn.ELU(0.7),
                    fake.nn.Softmax(dim=1),
                    fake.nn.LogSoftmax(dim=-1),
                ]
            ),
        }
    )
    mt_bundle = convert_module_from_torch(th_bundle)
    assert isinstance(mt_bundle, nn.ModuleDict)
    assert isinstance(mt_bundle["c1"], nn.Conv1d)
    assert mt_bundle["c1"].kernel_size == 3 and mt_bundle["c1"].padding == 0
    assert isinstance(mt_bundle["c2"], nn.Conv2d)
    assert isinstance(mt_bundle["bn2"], nn.BatchNorm2d)
    assert isinstance(mt_bundle["emb"], nn.Embedding) and mt_bundle["emb"].padding_idx == 0
    assert isinstance(mt_bundle["drop"], nn.Dropout) and mt_bundle["drop"].p == pytest.approx(0.3)
    assert isinstance(mt_bundle["flat"], nn.Flatten) and isinstance(mt_bundle["id"], nn.Identity)
    acts = mt_bundle["acts"]
    assert isinstance(acts, nn.ModuleList)
    assert isinstance(acts[1], nn.GELU) and acts[1].approximate == "tanh"
    assert isinstance(acts[5], nn.LeakyReLU) and acts[5].negative_slope == pytest.approx(0.1)
    assert isinstance(acts[6], nn.ELU) and acts[6].alpha == pytest.approx(0.7)
    assert isinstance(acts[7], nn.Softmax) and acts[7].axis == 1
    assert isinstance(acts[8], nn.LogSoftmax) and acts[8].axis == -1

    # Erros claros para tipos inválidos ou não suportados
    class UnknownTorchLayer(_FakeModule):
        pass

    with pytest.raises(NotImplementedError, match="UnknownTorchLayer"):
        convert_module_from_torch(UnknownTorchLayer())
    with pytest.raises(TypeError, match="módulo PyTorch"):
        convert_module_from_torch(nn.Linear(2, 2))


def test_verify_forward_backward_parity_and_module_parity():
    fake = _FakeTorch()
    rng = np.random.default_rng(101)

    # 1) verify_forward_backward_parity
    def th_quad(a: _FakeTorchTensor) -> _FakeTorchTensor:
        out = _FakeTorchTensor(np.sum(a._arr * a._arr))
        out._back = lambda g: a._accumulate_grad(2.0 * a._arr * g)
        return out

    fb = verify_forward_backward_parity(
        lambda a: (a * a).sum(),
        th_quad,
        [np.array([1.5, -2.0, 0.5])],
        torch_module=fake,
    )
    assert fb["passed"] is True and fb["max_output_diff"] < 1e-12
    assert fb["max_grad_diffs"][0] < 1e-12

    # 2) verify_module_parity (forward + backward em todos os parâmetros nomeados e entradas)
    mt_net = nn.Sequential(
        nn.Linear(5, 4, rng=rng),
        nn.ReLU(),
        nn.LayerNorm(4),
        nn.BatchNorm1d(4),
        nn.Linear(4, 3, rng=rng),
    )
    mt_net[3].running_mean[...] = np.array([0.1, -0.3, 0.2, 0.4])
    mt_net[3].running_var[...] = np.array([1.1, 0.9, 1.5, 0.8])
    mt_net.eval()

    th_net = fake.nn.Sequential(
        fake.nn.Linear(5, 4),
        fake.nn.ReLU(),
        fake.nn.LayerNorm(4),
        fake.nn.BatchNorm1d(4),
        fake.nn.Linear(4, 3),
    )
    x_np = rng.standard_normal((4, 5))
    rep = verify_module_parity(
        mt_net,
        th_net,
        [x_np],
        sync_weights=True,
        torch_module_lib=fake,
    )
    assert rep["passed"] is True
    assert rep["max_output_diff"] < 1e-12
    expected_param_names = {
        "0.weight",
        "0.bias",
        "2.weight",
        "2.bias",
        "3.weight",
        "3.bias",
        "4.weight",
        "4.bias",
    }
    assert set(rep["max_param_grad_diffs"].keys()) == expected_param_names
    assert all(d < 1e-11 for d in rep["max_param_grad_diffs"].values())
    assert len(rep["max_input_grad_diffs"]) == 1 and rep["max_input_grad_diffs"][0] < 1e-11

    # Detecção de divergência quando sync_weights=False com peso alterado
    th_net[0].weight._arr = th_net[0].weight._arr + 0.5
    rep_bad = verify_module_parity(
        mt_net,
        th_net,
        [x_np],
        sync_weights=False,
        torch_module_lib=fake,
    )
    assert rep_bad["passed"] is False and rep_bad["max_output_diff"] > 1e-2

    # Erro claro quando conjunto de parâmetros nomeados diverge
    with pytest.raises(KeyError, match="incompatíveis"):
        verify_module_parity(
            nn.Linear(3, 2, bias=True),
            fake.nn.Linear(3, 2, bias=False),
            [rng.standard_normal((2, 3))],
            sync_weights=False,
            torch_module_lib=fake,
        )


def test_verify_optimizer_step_parity():
    fake = _FakeTorch()
    rng = np.random.default_rng(77)
    init_params = [rng.standard_normal((3, 2)), rng.standard_normal(2)]
    grad_steps = [
        [rng.standard_normal((3, 2)), rng.standard_normal(2)]
        for _ in range(5)
    ]

    rep_sgd = verify_optimizer_step_parity(
        lambda ps: optim.SGD(ps, lr=0.05, momentum=0.9, weight_decay=1e-2),
        lambda ps: fake.optim.SGD(ps, lr=0.05, momentum=0.9, weight_decay=1e-2),
        init_params,
        grad_steps,
        torch_module=fake,
    )
    assert rep_sgd["passed"] is True
    assert rep_sgd["steps"] == 5
    assert len(rep_sgd["max_param_diffs"]) == 2
    assert all(d < 1e-12 for d in rep_sgd["max_param_diffs"])

    rep_adam = verify_optimizer_step_parity(
        lambda ps: optim.Adam(ps, lr=1e-2, betas=(0.9, 0.999), eps=1e-8),
        lambda ps: fake.optim.Adam(ps, lr=1e-2, betas=(0.9, 0.999), eps=1e-8),
        init_params,
        grad_steps,
        torch_module=fake,
    )
    assert rep_adam["passed"] is True
    assert rep_adam["steps"] == 5
    assert all(d < 1e-12 for d in rep_adam["max_param_diffs"])

    # Divergência de hiperparâmetro deve reprovar
    rep_fail = verify_optimizer_step_parity(
        lambda ps: optim.SGD(ps, lr=0.05),
        lambda ps: fake.optim.SGD(ps, lr=0.01),
        init_params,
        grad_steps[:2],
        torch_module=fake,
    )
    assert rep_fail["passed"] is False and rep_fail["max_param_diffs"][0] > 1e-3


def test_export_torchscript_and_export_onnx_via_torch(tmp_path):
    fake = _FakeTorch()
    rng = np.random.default_rng(5)
    model = nn.Sequential(nn.Linear(4, 3, rng=rng), nn.ReLU(), nn.Linear(3, 2, rng=rng))
    example = Tensor(rng.standard_normal((2, 4)))

    ts_path = tmp_path / "artifacts" / "traced.pt"
    ret_ts = export_torchscript(model, example, ts_path, torch_module=fake)
    assert ret_ts == ts_path and ts_path.exists()
    assert len(fake.jit.traced) == 1
    assert fake.jit.traced[0].mod.training is False
    np.testing.assert_allclose(
        fake.jit.traced[0].output.numpy(), model(example).data, atol=1e-12
    )

    onnx_path = tmp_path / "artifacts" / "model.onnx"
    ret_onnx = export_onnx_via_torch(
        model,
        example,
        onnx_path,
        opset_version=18,
        input_names=("features",),
        output_names=("logits",),
        torch_module=fake,
    )
    assert ret_onnx == onnx_path and onnx_path.exists()
    assert len(fake.onnx.exports) == 1
    meta = fake.onnx.exports[0]
    assert meta["training"] is False
    assert meta["opset_version"] == 18
    assert meta["input_names"] == ["features"]
    assert meta["output_names"] == ["logits"]
    np.testing.assert_allclose(meta["output"].numpy(), model(example).data, atol=1e-12)


def test_benchmark_vs_pytorch():
    fake = _FakeTorch()
    rng = np.random.default_rng(33)
    model = nn.Sequential(nn.Linear(6, 4, rng=rng), nn.ReLU(), nn.Linear(4, 2, rng=rng))
    model.eval()
    x_np = rng.standard_normal((3, 6))

    report = benchmark_vs_pytorch(
        model, x_np, repeats=5, warmup=2, device="cpu", torch_module=fake
    )
    assert set(report.keys()) == {
        "minitorch_ms",
        "torch_ms",
        "ratio_mt_over_torch",
        "max_output_diff",
        "device",
        "repeats",
    }
    assert report["minitorch_ms"] >= 0.0
    assert report["torch_ms"] >= 0.0
    assert report["max_output_diff"] < 1e-12
    assert report["device"] == "cpu"
    assert report["repeats"] == 5

    with pytest.raises(ValueError, match="repeats"):
        benchmark_vs_pytorch(model, x_np, repeats=0, torch_module=fake)
    with pytest.raises(ValueError, match="warmup"):
        benchmark_vs_pytorch(model, x_np, warmup=-1, torch_module=fake)


def test_public_exports_complete():
    expected = {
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
    }
    assert expected.issubset(set(interop_torch_mod.__all__))


# =========================================== testes condicionais com PyTorch real

_HAS_TORCH = importlib.util.find_spec("torch") is not None


@pytest.mark.skipif(not _HAS_TORCH, reason="torch não instalado")
def test_real_torch_convert_roundtrip_and_module_parity():
    import torch

    rng = np.random.default_rng(123)
    mt_mlp = nn.Sequential(
        nn.Linear(6, 8, rng=rng),
        nn.BatchNorm1d(8),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.LayerNorm(8),
        nn.Linear(8, 3, rng=rng),
    )
    mt_mlp.eval()
    th_mlp = convert_module_to_torch(mt_mlp)
    x = rng.standard_normal((4, 6))

    parity = verify_module_parity(mt_mlp, th_mlp, [x], sync_weights=False)
    assert parity["passed"] is True
    assert parity["max_output_diff"] < 1e-10
    assert all(d < 1e-10 for d in parity["max_param_grad_diffs"].values())

    mt_back = convert_module_from_torch(th_mlp)
    np.testing.assert_allclose(
        mt_back(Tensor(x)).data,
        th_mlp(torch.as_tensor(x)).detach().numpy(),
        atol=1e-10,
    )

    mt_cnn = nn.Sequential(
        nn.Conv2d(2, 4, kernel_size=3, padding=1, rng=rng),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(4 * 2 * 2, 3, rng=rng),
    )
    th_cnn = convert_module_to_torch(mt_cnn)
    img = rng.standard_normal((2, 2, 4, 4))
    cnn_parity = verify_module_parity(mt_cnn, th_cnn, [img], sync_weights=False)
    assert cnn_parity["passed"] is True


@pytest.mark.skipif(not _HAS_TORCH, reason="torch não instalado")
def test_real_torch_peft_fusion_and_optimizer_parity():
    import torch

    rng = np.random.default_rng(456)
    lora = LoRALinear(nn.Linear(5, 4, rng=rng), r=2, alpha=8.0, rng=rng)
    lora.lora_B.data = rng.standard_normal((4, 2))
    ia3 = IA3Linear(nn.Linear(4, 3, rng=rng), is_feedforward=False)
    ia3.ia3_l.data = rng.normal(1.1, 0.2, size=(3,))
    mt_peft = nn.Sequential(lora, nn.SiLU(), ia3)
    th_peft = convert_module_to_torch(mt_peft, merge_peft=True)
    x = rng.standard_normal((3, 5))
    np.testing.assert_allclose(
        th_peft(torch.as_tensor(x)).detach().numpy(),
        mt_peft(Tensor(x)).data,
        atol=1e-10,
    )
    assert lora.merged is False and ia3.merged is False

    init_params = [rng.standard_normal((4, 3)), rng.standard_normal(3)]
    grads = [[rng.standard_normal((4, 3)), rng.standard_normal(3)] for _ in range(4)]
    opt_rep = verify_optimizer_step_parity(
        lambda ps: optim.AdamW(ps, lr=1e-2, weight_decay=1e-2),
        lambda ps: torch.optim.AdamW(ps, lr=1e-2, weight_decay=1e-2),
        init_params,
        grads,
    )
    assert opt_rep["passed"] is True and opt_rep["steps"] == 4


@pytest.mark.skipif(not _HAS_TORCH, reason="torch não instalado")
def test_real_torch_torchscript_and_benchmark(tmp_path):
    import torch

    rng = np.random.default_rng(789)
    model = nn.Sequential(nn.Linear(4, 6, rng=rng), nn.Tanh(), nn.Linear(6, 2, rng=rng))
    model.eval()
    x = rng.standard_normal((2, 4))

    ts_file = export_torchscript(model, x, tmp_path / "net.pt")
    loaded = torch.jit.load(str(ts_file))
    np.testing.assert_allclose(
        loaded(torch.as_tensor(x)).detach().numpy(),
        model(Tensor(x)).data,
        atol=1e-10,
    )

    bench = benchmark_vs_pytorch(model, x, repeats=3, warmup=1, device="cpu")
    assert bench["max_output_diff"] < 1e-10 and bench["repeats"] == 3
