"""Testes abrangentes do hub da tríade NumPy ↔ Pandas ↔ PyTorch e tradutor estendido."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import math
import sys
import types
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pytest

from minitorch import Tensor, nn
from minitorch.interop_hub import (
    TriadSession,
    convert_extended_module_to_torch,
    ecosystem_capabilities,
    export_rl_policy_to_torch,
    predictions_to_dataframe,
)
from minitorch.models import GPT, MLP, TransformerLM
from minitorch.nn.attention_vision import (
    CBAM2d,
    ChannelAttention2d,
    ConvNeXtBlock,
    ConvNeXtTiny,
    FeaturePyramidNeck,
    SpatialAttention2d,
    SqueezeExcitation2d,
)
from minitorch.nn.geometric import DeepSets, PointNetClassifier
from minitorch.nn.llm import SwiGLU
from minitorch.nn.lora import LoRALinear
from minitorch.nn.normalization import RMSNorm
from minitorch.nn.rnn import GRU, LSTM, RNN
from minitorch.nn.ssm_moe import LayerScale
from minitorch.nn.transformer import MultiheadAttention
from minitorch.rl.agents import A2C, DQN, REINFORCE
from minitorch.rl.ppo import PPO
from minitorch.timeseries import DLinear, NLinear, RevIN
from minitorch.uncertainty import SplitConformalClassifier, TemperatureScaler

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


# ============================================================ simulador _FakePandas


class _FakeSeries:
    """Série mínima compatível com ``pandas.Series`` para testes offline."""

    def __init__(self, values: List[Any]) -> None:
        self._values = list(values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, idx: Any) -> Any:
        return self._values[idx]

    def to_numpy(self) -> np.ndarray:
        return np.asarray(self._values)

    def tolist(self) -> List[Any]:
        return list(self._values)


class _FakeILoc:
    """Indexador posicional ``.iloc`` compatível com ``pandas.DataFrame``."""

    def __init__(self, frame: "_FakeDataFrame") -> None:
        self._frame = frame

    def __getitem__(self, key: Any) -> "_FakeDataFrame":
        n = len(self._frame)
        if isinstance(key, slice):
            indices = list(range(*key.indices(n)))
        elif isinstance(key, (int, np.integer)):
            indices = [int(key)]
        elif isinstance(key, np.ndarray) and key.dtype == bool:
            indices = np.flatnonzero(key).tolist()
        else:
            indices = [int(i) for i in key]
        return _FakeDataFrame(
            {
                col: [self._frame._data[col][i] for i in indices]
                for col in self._frame.columns
            }
        )


class _FakeDataFrame:
    """DataFrame leve em memória para testar pipelines Pandas sem instalar Pandas."""

    def __init__(self, cols: Any = None) -> None:
        if cols is None:
            self._data: Dict[str, List[Any]] = {}
        elif isinstance(cols, list):
            keys: List[str] = []
            for row in cols:
                for k in row.keys():
                    if k not in keys:
                        keys.append(k)
            self._data = {k: [row.get(k) for row in cols] for k in keys}
        else:
            self._data = {k: list(v) for k, v in cols.items()}
        self.columns: List[str] = list(self._data.keys())
        self.iloc = _FakeILoc(self)

    def __len__(self) -> int:
        if not self.columns:
            return 0
        return len(self._data[self.columns[0]])

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, list):
            return _FakeDataFrame({k: self._data[k] for k in key})
        return _FakeSeries(self._data[key])


class _FakePandas:
    """Stub mínimo do módulo ``pandas`` contendo ``DataFrame``."""

    DataFrame = _FakeDataFrame


# ============================================================ simulador _FakeTorch


def _unbroadcast(grad: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    g = np.asarray(grad)
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for ax, dim in enumerate(shape):
        if dim == 1 and g.shape[ax] != 1:
            g = g.sum(axis=ax, keepdims=True)
    return g.reshape(shape)


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    pos = x >= 0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out.astype(x.dtype, copy=False)


def _np_gelu(x: np.ndarray) -> np.ndarray:
    inv_s2 = 1.0 / math.sqrt(2.0)
    vec_erf = np.vectorize(math.erf, otypes=[np.float64])
    out = 0.5 * x * (1.0 + vec_erf(x * inv_s2))
    return out.astype(x.dtype, copy=False)


def _np_bilinear_weights(in_sz: int, out_sz: int) -> np.ndarray:
    coords = np.clip(
        (np.arange(out_sz, dtype=np.float64) + 0.5) * (in_sz / out_sz) - 0.5,
        0.0,
        float(in_sz - 1),
    )
    lo = np.floor(coords).astype(np.int64)
    hi = np.minimum(lo + 1, in_sz - 1)
    w_hi = coords - lo
    w_lo = 1.0 - w_hi
    mat = np.zeros((out_sz, in_sz), dtype=np.float64)
    rows = np.arange(out_sz)
    mat[rows, lo] += w_lo
    mat[rows, hi] += w_hi
    return mat


class _FakeTorchTensor:
    """Tensor PyTorch simulado com autograd reverso sobre NumPy para testes offline."""

    def __init__(
        self,
        arr: Any,
        requires_grad: bool = False,
        device: str = "cpu",
        parents: Tuple["_FakeTorchTensor", ...] = (),
        back_fn: Optional[
            Callable[[np.ndarray], List[Tuple["_FakeTorchTensor", np.ndarray]]]
        ] = None,
    ) -> None:
        self._arr = np.array(arr, copy=True)
        self.requires_grad = bool(requires_grad)
        self.device = str(device)
        self.grad: Optional[_FakeTorchTensor] = None
        self._parents = parents
        self._back_fn = back_fn

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._arr.shape

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    @property
    def dtype(self) -> np.dtype:
        return self._arr.dtype

    def is_floating_point(self) -> bool:
        return self._arr.dtype.kind == "f"

    def to(self, device: Any = None, *, dtype: Any = None) -> "_FakeTorchTensor":
        arr = self._arr
        dev = self.device
        if isinstance(device, (np.dtype, type)):
            arr = arr.astype(np.dtype(device))
        elif device is not None:
            dev = str(device)
        if dtype is not None:
            arr = arr.astype(np.dtype(dtype))
        return _FakeTorchTensor(arr, requires_grad=self.requires_grad, device=dev)

    def detach(self) -> "_FakeTorchTensor":
        return _FakeTorchTensor(self._arr, requires_grad=False, device=self.device)

    def requires_grad_(self, flag: bool = True) -> "_FakeTorchTensor":
        self.requires_grad = bool(flag)
        return self

    def cpu(self) -> "_FakeTorchTensor":
        return _FakeTorchTensor(
            self._arr, requires_grad=self.requires_grad, device="cpu"
        )

    def numpy(self) -> np.ndarray:
        return self._arr

    def _wrap_other(self, other: Any) -> "_FakeTorchTensor":
        if isinstance(other, _FakeTorchTensor):
            return other
        return _FakeTorchTensor(
            np.asarray(other, dtype=self._arr.dtype), device=self.device
        )

    def __add__(self, other: Any) -> "_FakeTorchTensor":
        b = self._wrap_other(other)
        req = self.requires_grad or b.requires_grad
        return _FakeTorchTensor(
            self._arr + b._arr,
            requires_grad=req,
            device=self.device,
            parents=(self, b),
            back_fn=lambda g: [
                (self, _unbroadcast(g, self.shape)),
                (b, _unbroadcast(g, b.shape)),
            ],
        )

    def __radd__(self, other: Any) -> "_FakeTorchTensor":
        return self._wrap_other(other).__add__(self)

    def __sub__(self, other: Any) -> "_FakeTorchTensor":
        b = self._wrap_other(other)
        req = self.requires_grad or b.requires_grad
        return _FakeTorchTensor(
            self._arr - b._arr,
            requires_grad=req,
            device=self.device,
            parents=(self, b),
            back_fn=lambda g: [
                (self, _unbroadcast(g, self.shape)),
                (b, _unbroadcast(-g, b.shape)),
            ],
        )

    def __rsub__(self, other: Any) -> "_FakeTorchTensor":
        return self._wrap_other(other).__sub__(self)

    def __neg__(self) -> "_FakeTorchTensor":
        return _FakeTorchTensor(
            -self._arr,
            requires_grad=self.requires_grad,
            device=self.device,
            parents=(self,),
            back_fn=lambda g: [(self, -g)],
        )

    def __mul__(self, other: Any) -> "_FakeTorchTensor":
        b = self._wrap_other(other)
        req = self.requires_grad or b.requires_grad
        return _FakeTorchTensor(
            self._arr * b._arr,
            requires_grad=req,
            device=self.device,
            parents=(self, b),
            back_fn=lambda g: [
                (self, _unbroadcast(g * b._arr, self.shape)),
                (b, _unbroadcast(g * self._arr, b.shape)),
            ],
        )

    def __rmul__(self, other: Any) -> "_FakeTorchTensor":
        return self._wrap_other(other).__mul__(self)

    def __truediv__(self, other: Any) -> "_FakeTorchTensor":
        b = self._wrap_other(other)
        req = self.requires_grad or b.requires_grad
        return _FakeTorchTensor(
            self._arr / b._arr,
            requires_grad=req,
            device=self.device,
            parents=(self, b),
            back_fn=lambda g: [
                (self, _unbroadcast(g / b._arr, self.shape)),
                (b, _unbroadcast(-g * self._arr / (b._arr * b._arr), b.shape)),
            ],
        )

    def __matmul__(self, other: "_FakeTorchTensor") -> "_FakeTorchTensor":
        req = self.requires_grad or other.requires_grad
        return _FakeTorchTensor(
            self._arr @ other._arr,
            requires_grad=req,
            device=self.device,
            parents=(self, other),
            back_fn=lambda g: [
                (self, _unbroadcast(g @ np.swapaxes(other._arr, -1, -2), self.shape)),
                (other, _unbroadcast(np.swapaxes(self._arr, -1, -2) @ g, other.shape)),
            ],
        )

    def __eq__(self, other: Any) -> "_FakeTorchTensor":  # type: ignore[override]
        val = other._arr if isinstance(other, _FakeTorchTensor) else other
        return _FakeTorchTensor(self._arr == val, device=self.device)

    def __lt__(self, other: Any) -> "_FakeTorchTensor":
        val = other._arr if isinstance(other, _FakeTorchTensor) else other
        return _FakeTorchTensor(self._arr < val, device=self.device)

    def __getitem__(self, idx: Any) -> "_FakeTorchTensor":
        return _FakeTorchTensor(
            self._arr[idx], requires_grad=self.requires_grad, device=self.device
        )

    def sqrt(self) -> "_FakeTorchTensor":
        out = np.sqrt(self._arr)
        return _FakeTorchTensor(
            out,
            requires_grad=self.requires_grad,
            device=self.device,
            parents=(self,),
            back_fn=lambda g: [(self, g / (2.0 * out))],
        )

    def cos(self) -> "_FakeTorchTensor":
        return _FakeTorchTensor(np.cos(self._arr), device=self.device)

    def sin(self) -> "_FakeTorchTensor":
        return _FakeTorchTensor(np.sin(self._arr), device=self.device)

    def clamp(
        self, min: Optional[float] = None, max: Optional[float] = None
    ) -> "_FakeTorchTensor":
        return _FakeTorchTensor(
            np.clip(self._arr, min, max),
            requires_grad=self.requires_grad,
            device=self.device,
        )

    def mean(
        self, dim: Optional[Any] = None, keepdim: bool = False
    ) -> "_FakeTorchTensor":
        out = np.mean(self._arr, axis=dim, keepdims=keepdim)
        count = self._arr.size / max(out.size, 1)
        axes = dim if isinstance(dim, tuple) else (None if dim is None else (dim,))

        def _back(g: np.ndarray) -> List[Tuple[_FakeTorchTensor, np.ndarray]]:
            if not keepdim and axes is not None:
                norm_ax = tuple(sorted(a % self.ndim for a in axes))
                for a in norm_ax:
                    g = np.expand_dims(g, axis=a)
            return [(self, np.broadcast_to(g / count, self.shape).copy())]

        return _FakeTorchTensor(
            out,
            requires_grad=self.requires_grad,
            device=self.device,
            parents=(self,),
            back_fn=_back,
        )

    def sum(
        self, dim: Optional[Any] = None, keepdim: bool = False
    ) -> "_FakeTorchTensor":
        out = np.sum(self._arr, axis=dim, keepdims=keepdim)
        axes = dim if isinstance(dim, tuple) else (None if dim is None else (dim,))

        def _back(g: np.ndarray) -> List[Tuple[_FakeTorchTensor, np.ndarray]]:
            if not keepdim and axes is not None:
                norm_ax = tuple(sorted(a % self.ndim for a in axes))
                for a in norm_ax:
                    g = np.expand_dims(g, axis=a)
            return [(self, np.broadcast_to(g, self.shape).copy())]

        return _FakeTorchTensor(
            out,
            requires_grad=self.requires_grad,
            device=self.device,
            parents=(self,),
            back_fn=_back,
        )

    def amax(
        self, dim: Optional[Any] = None, keepdim: bool = False
    ) -> "_FakeTorchTensor":
        return _FakeTorchTensor(
            np.max(self._arr, axis=dim, keepdims=keepdim),
            requires_grad=self.requires_grad,
            device=self.device,
        )

    def unsqueeze(self, dim: int) -> "_FakeTorchTensor":
        out = np.expand_dims(self._arr, axis=dim)
        axis = dim if dim >= 0 else self.ndim + 1 + dim
        return _FakeTorchTensor(
            out,
            requires_grad=self.requires_grad,
            device=self.device,
            parents=(self,),
            back_fn=lambda g: [(self, np.squeeze(g, axis=axis))],
        )

    def permute(self, *dims: int) -> "_FakeTorchTensor":
        inv = np.argsort(dims).tolist()
        return _FakeTorchTensor(
            np.transpose(self._arr, dims),
            requires_grad=self.requires_grad,
            device=self.device,
            parents=(self,),
            back_fn=lambda g: [(self, np.transpose(g, inv))],
        )

    def transpose(self, dim0: int, dim1: int) -> "_FakeTorchTensor":
        return _FakeTorchTensor(
            np.swapaxes(self._arr, dim0, dim1),
            requires_grad=self.requires_grad,
            device=self.device,
            parents=(self,),
            back_fn=lambda g: [(self, np.swapaxes(g, dim0, dim1))],
        )

    def reshape(self, *shape: int) -> "_FakeTorchTensor":
        orig = self.shape
        return _FakeTorchTensor(
            self._arr.reshape(*shape),
            requires_grad=self.requires_grad,
            device=self.device,
            parents=(self,),
            back_fn=lambda g: [(self, g.reshape(orig))],
        )

    def expand(self, *sizes: int) -> "_FakeTorchTensor":
        return _FakeTorchTensor(
            np.broadcast_to(self._arr, sizes).copy(),
            requires_grad=self.requires_grad,
            device=self.device,
        )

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

    def backward(self, grad_out: Optional["_FakeTorchTensor"] = None) -> None:
        g0 = (
            np.ones_like(self._arr)
            if grad_out is None
            else np.array(grad_out._arr, copy=True)
        )
        topo: List[_FakeTorchTensor] = []
        visited: set[int] = set()

        def _visit(node: _FakeTorchTensor) -> None:
            nid = id(node)
            if nid in visited:
                return
            visited.add(nid)
            for p in node._parents:
                _visit(p)
            topo.append(node)

        _visit(self)
        grads: Dict[int, np.ndarray] = {id(self): g0}
        for node in reversed(topo):
            g = grads.get(id(node))
            if g is None:
                continue
            if node._back_fn is not None:
                for parent, pg in node._back_fn(g):
                    pid = id(parent)
                    pg_arr = np.asarray(pg, dtype=parent._arr.dtype)
                    grads[pid] = pg_arr if pid not in grads else grads[pid] + pg_arr
            elif node.requires_grad:
                node._accumulate_grad(g)


class _FakeParameter(_FakeTorchTensor):
    def __init__(self, data: _FakeTorchTensor, requires_grad: bool = True) -> None:
        super().__init__(data._arr, requires_grad=requires_grad, device=data.device)


class _FakeModule:
    """Base compatível com ``torch.nn.Module`` para testes offline do tradutor."""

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

    def named_modules(self, prefix: str = "") -> Iterator[Tuple[str, "_FakeModule"]]:
        yield prefix, self
        for name, mod in self._modules.items():
            if mod is not None:
                sub = f"{prefix}.{name}" if prefix else name
                yield from mod.named_modules(sub)

    def modules(self) -> Iterator["_FakeModule"]:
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

    def train(self, mode: bool = True) -> "_FakeModule":
        for mod in self.modules():
            object.__setattr__(mod, "training", bool(mode))
        return self

    def eval(self) -> "_FakeModule":
        return self.train(False)

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.grad = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def _make_fake_torch() -> Any:
    """Constrói um stub executável completo de ``torch`` (nn + functional + ops)."""

    class Sequential(_FakeModule):
        def __init__(self, *args: Any) -> None:
            super().__init__()
            if len(args) == 1 and isinstance(args[0], OrderedDict):
                for name, mod in args[0].items():
                    setattr(self, str(name), mod)
            else:
                for idx, mod in enumerate(args):
                    setattr(self, str(idx), mod)

        def forward(self, x: Any) -> Any:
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

    class Linear(_FakeModule):
        def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.weight = _FakeParameter(
                _FakeTorchTensor(np.zeros((out_features, in_features)))
            )
            self.bias = (
                _FakeParameter(_FakeTorchTensor(np.zeros(out_features))) if bias else None
            )

        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            y = x @ self.weight.transpose(0, 1)
            return y + self.bias if self.bias is not None else y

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
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.kernel_size = (
                (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
            )
            self.stride = (stride, stride) if isinstance(stride, int) else stride
            self.padding = (padding, padding) if isinstance(padding, int) else padding
            self.dilation = (dilation, dilation) if isinstance(dilation, int) else dilation
            self.groups = groups
            kh, kw = self.kernel_size
            self.weight = _FakeParameter(
                _FakeTorchTensor(np.zeros((out_channels, in_channels // groups, kh, kw)))
            )
            self.bias = (
                _FakeParameter(_FakeTorchTensor(np.zeros(out_channels))) if bias else None
            )

        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            arr = x._arr
            w = self.weight._arr
            ph, pw = self.padding
            sh, sw = self.stride
            kh, kw = self.kernel_size
            if ph or pw:
                arr = np.pad(arr, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
            patches = np.lib.stride_tricks.sliding_window_view(
                arr, (kh, kw), axis=(2, 3)
            )[:, :, ::sh, ::sw]
            n, _, oh, ow, _, _ = patches.shape
            out = np.empty((n, self.out_channels, oh, ow), dtype=arr.dtype)
            ci_g = self.in_channels // self.groups
            co_g = self.out_channels // self.groups
            for g in range(self.groups):
                p_g = patches[:, g * ci_g : (g + 1) * ci_g]
                w_g = w[g * co_g : (g + 1) * co_g]
                out[:, g * co_g : (g + 1) * co_g] = np.einsum(
                    "nchwab,ocab->nohw", p_g, w_g
                )
            if self.bias is not None:
                out = out + self.bias._arr[None, :, None, None]
            return _FakeTorchTensor(out, requires_grad=x.requires_grad, device=x.device)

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
            self.weight = (
                _FakeParameter(_FakeTorchTensor(np.ones(ns))) if elementwise_affine else None
            )
            self.bias = (
                _FakeParameter(_FakeTorchTensor(np.zeros(ns))) if elementwise_affine else None
            )

        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            dims = tuple(range(x.ndim - len(self.normalized_shape), x.ndim))
            mean = x.mean(dim=dims, keepdim=True)
            d = x - mean
            var = (d * d).mean(dim=dims, keepdim=True)
            out = d / (var + self.eps).sqrt()
            if self.weight is not None:
                out = out * self.weight
            if self.bias is not None:
                out = out + self.bias
            return out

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
            out = self.weight._arr[indices]
            return _FakeTorchTensor(out, requires_grad=self.weight.requires_grad, device=idx.device)

    class Dropout(_FakeModule):
        def __init__(self, p: float = 0.5) -> None:
            super().__init__()
            self.p = float(p)

        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            return x

    class ReLU(_FakeModule):
        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            return _functional.relu(x)

    class Tanh(_FakeModule):
        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            out = np.tanh(x._arr)
            return _FakeTorchTensor(
                out,
                requires_grad=x.requires_grad,
                device=x.device,
                parents=(x,),
                back_fn=lambda g: [(x, g * (1.0 - out * out))],
            )

    class GELU(_FakeModule):
        def __init__(self, approximate: str = "none") -> None:
            super().__init__()
            self.approximate = approximate

        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            return _functional.gelu(x)

    class SiLU(_FakeModule):
        def forward(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
            return _functional.silu(x)

    class _FakeRNNBase(_FakeModule):
        _kind = "rnn"

        def __init__(
            self,
            input_size: int,
            hidden_size: int,
            num_layers: int = 1,
            nonlinearity: str = "tanh",
            bias: bool = True,
            batch_first: bool = False,
            dropout: float = 0.0,
            bidirectional: bool = False,
        ) -> None:
            super().__init__()
            self.input_size = input_size
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            self.nonlinearity = nonlinearity
            self.bias = bias
            self.batch_first = batch_first
            self.dropout = dropout
            self.bidirectional = bidirectional

        def forward(self, x: _FakeTorchTensor) -> Tuple[_FakeTorchTensor, Any]:
            arr = x._arr
            if self.batch_first:
                arr = np.swapaxes(arr, 0, 1)
            steps, batch, _ = arr.shape
            dirs = 2 if self.bidirectional else 1
            hs = self.hidden_size
            cur = [arr[t] for t in range(steps)]
            finals: List[Any] = []
            for layer in range(self.num_layers):
                dir_outs: List[List[np.ndarray]] = []
                for d in range(dirs):
                    suf = f"l{layer}" if d == 0 else f"l{layer}_reverse"
                    w_ih = getattr(self, f"weight_ih_{suf}")._arr
                    w_hh = getattr(self, f"weight_hh_{suf}")._arr
                    b_ih = getattr(self, f"bias_ih_{suf}", None)
                    b_hh = getattr(self, f"bias_hh_{suf}", None)
                    bi = 0.0 if b_ih is None else b_ih._arr
                    bh = 0.0 if b_hh is None else b_hh._arr
                    h = np.zeros((batch, hs), dtype=arr.dtype)
                    c = np.zeros((batch, hs), dtype=arr.dtype)
                    outs: List[np.ndarray] = [h] * steps
                    order = range(steps) if d == 0 else range(steps - 1, -1, -1)
                    for t in order:
                        gi = cur[t] @ w_ih.T + bi
                        gh = h @ w_hh.T + bh
                        if self._kind == "rnn":
                            pre = gi + gh
                            h = (
                                np.tanh(pre)
                                if self.nonlinearity == "tanh"
                                else np.maximum(pre, 0.0)
                            )
                        elif self._kind == "lstm":
                            gates = gi + gh
                            i_g = _np_sigmoid(gates[:, :hs])
                            f_g = _np_sigmoid(gates[:, hs : 2 * hs])
                            g_g = np.tanh(gates[:, 2 * hs : 3 * hs])
                            o_g = _np_sigmoid(gates[:, 3 * hs :])
                            c = f_g * c + i_g * g_g
                            h = o_g * np.tanh(c)
                        else:
                            r = _np_sigmoid(gi[:, :hs] + gh[:, :hs])
                            z = _np_sigmoid(gi[:, hs : 2 * hs] + gh[:, hs : 2 * hs])
                            n_g = np.tanh(gi[:, 2 * hs :] + r * gh[:, 2 * hs :])
                            h = (1.0 - z) * n_g + z * h
                        outs[t] = h
                    dir_outs.append(outs)
                    finals.append((h, c) if self._kind == "lstm" else h)
                if dirs == 2:
                    cur = [
                        np.concatenate([dir_outs[0][t], dir_outs[1][t]], axis=-1)
                        for t in range(steps)
                    ]
                else:
                    cur = dir_outs[0]
            out_arr = np.stack(cur, axis=0)
            if self.batch_first:
                out_arr = np.swapaxes(out_arr, 0, 1)
            out_t = _FakeTorchTensor(out_arr, device=x.device)
            if self._kind == "lstm":
                hn = _FakeTorchTensor(np.stack([f[0] for f in finals], axis=0), device=x.device)
                cn = _FakeTorchTensor(np.stack([f[1] for f in finals], axis=0), device=x.device)
                return out_t, (hn, cn)
            return out_t, _FakeTorchTensor(np.stack(finals, axis=0), device=x.device)

    class FakeRNN(_FakeRNNBase):
        _kind = "rnn"

    class FakeLSTM(_FakeRNNBase):
        _kind = "lstm"

    class FakeGRU(_FakeRNNBase):
        _kind = "gru"

    class FakeMHA(_FakeModule):
        def __init__(
            self,
            embed_dim: int,
            num_heads: int,
            dropout: float = 0.0,
            bias: bool = True,
            batch_first: bool = False,
        ) -> None:
            super().__init__()
            self.embed_dim = embed_dim
            self.num_heads = num_heads
            self.head_dim = embed_dim // num_heads
            self.dropout = dropout
            self.batch_first = batch_first
            self.in_proj_weight = _FakeParameter(
                _FakeTorchTensor(np.zeros((3 * embed_dim, embed_dim)))
            )
            self.in_proj_bias = (
                _FakeParameter(_FakeTorchTensor(np.zeros(3 * embed_dim)))
                if bias
                else None
            )
            self.out_proj = Linear(embed_dim, embed_dim, bias=bias)

        def forward(
            self,
            query: _FakeTorchTensor,
            key: _FakeTorchTensor,
            value: _FakeTorchTensor,
            key_padding_mask: Any = None,
            need_weights: bool = True,
            attn_mask: Any = None,
        ) -> Tuple[_FakeTorchTensor, Optional[_FakeTorchTensor]]:
            q_arr, k_arr, v_arr = query._arr, key._arr, value._arr
            if not self.batch_first:
                q_arr = np.swapaxes(q_arr, 0, 1)
                k_arr = np.swapaxes(k_arr, 0, 1)
                v_arr = np.swapaxes(v_arr, 0, 1)
            n, l_len, e = q_arr.shape
            s_len = k_arr.shape[1]
            w = self.in_proj_weight._arr
            wq, wk, wv = w[:e], w[e : 2 * e], w[2 * e :]
            q = q_arr @ wq.T
            k = k_arr @ wk.T
            v = v_arr @ wv.T
            if self.in_proj_bias is not None:
                b = self.in_proj_bias._arr
                q = q + b[:e]
                k = k + b[e : 2 * e]
                v = v + b[2 * e :]
            q = q.reshape(n, l_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(n, s_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(n, s_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            scores = (q @ np.swapaxes(k, -2, -1)) / math.sqrt(self.head_dim)
            if attn_mask is not None:
                am = (
                    attn_mask._arr
                    if isinstance(attn_mask, _FakeTorchTensor)
                    else np.asarray(attn_mask)
                )
                if am.dtype == bool:
                    scores = np.where(am, -np.inf, scores)
                else:
                    scores = scores + am
            shifted = scores - np.max(scores, axis=-1, keepdims=True)
            attn = np.exp(shifted)
            attn = attn / np.sum(attn, axis=-1, keepdims=True)
            ctx = (attn @ v).transpose(0, 2, 1, 3).reshape(n, l_len, e)
            out = ctx @ self.out_proj.weight._arr.T
            if self.out_proj.bias is not None:
                out = out + self.out_proj.bias._arr
            if not self.batch_first:
                out = np.swapaxes(out, 0, 1)
            weights = (
                _FakeTorchTensor(attn.mean(axis=1), device=query.device)
                if need_weights
                else None
            )
            return _FakeTorchTensor(out, device=query.device), weights

    class _Functional:
        @staticmethod
        def sigmoid(x: _FakeTorchTensor) -> _FakeTorchTensor:
            out = _np_sigmoid(x._arr)
            return _FakeTorchTensor(
                out,
                requires_grad=x.requires_grad,
                device=x.device,
                parents=(x,),
                back_fn=lambda g: [(x, g * out * (1.0 - out))],
            )

        @staticmethod
        def relu(x: _FakeTorchTensor) -> _FakeTorchTensor:
            pos = x._arr > 0
            return _FakeTorchTensor(
                np.where(pos, x._arr, 0.0),
                requires_grad=x.requires_grad,
                device=x.device,
                parents=(x,),
                back_fn=lambda g: [(x, np.where(pos, g, 0.0))],
            )

        @staticmethod
        def silu(x: _FakeTorchTensor) -> _FakeTorchTensor:
            return x * _Functional.sigmoid(x)

        @staticmethod
        def gelu(x: _FakeTorchTensor) -> _FakeTorchTensor:
            return _FakeTorchTensor(
                _np_gelu(x._arr), requires_grad=x.requires_grad, device=x.device
            )

        @staticmethod
        def softmax(x: _FakeTorchTensor, dim: int = -1) -> _FakeTorchTensor:
            shifted = x._arr - np.max(x._arr, axis=dim, keepdims=True)
            exps = np.exp(shifted)
            out = exps / np.sum(exps, axis=dim, keepdims=True)
            return _FakeTorchTensor(out, requires_grad=x.requires_grad, device=x.device)

        @staticmethod
        def avg_pool1d(
            x: _FakeTorchTensor, kernel_size: int, stride: int = 1
        ) -> _FakeTorchTensor:
            win = np.lib.stride_tricks.sliding_window_view(x._arr, kernel_size, axis=2)
            out = np.mean(win[:, :, ::stride, :], axis=-1)
            return _FakeTorchTensor(out, requires_grad=x.requires_grad, device=x.device)

        @staticmethod
        def interpolate(
            x: _FakeTorchTensor,
            size: Tuple[int, int],
            mode: str = "bilinear",
            align_corners: bool = False,
        ) -> _FakeTorchTensor:
            assert mode == "bilinear" and not align_corners
            h, w = x.shape[2], x.shape[3]
            ah = _np_bilinear_weights(h, size[0]).astype(x.dtype)
            aw = _np_bilinear_weights(w, size[1]).astype(x.dtype)
            out = np.einsum("ih,nchw,jw->ncij", ah, x._arr, aw)
            return _FakeTorchTensor(out, requires_grad=x.requires_grad, device=x.device)

    _functional = _Functional()

    fake_nn = types.SimpleNamespace(
        Module=_FakeModule,
        Parameter=_FakeParameter,
        Sequential=Sequential,
        ModuleList=ModuleList,
        ModuleDict=ModuleDict,
        Linear=Linear,
        Conv2d=Conv2d,
        LayerNorm=LayerNorm,
        Embedding=Embedding,
        Dropout=Dropout,
        ReLU=ReLU,
        Tanh=Tanh,
        GELU=GELU,
        SiLU=SiLU,
        RNN=FakeRNN,
        LSTM=FakeLSTM,
        GRU=FakeGRU,
        MultiheadAttention=FakeMHA,
        functional=_functional,
    )

    def _cat(tensors: Sequence[_FakeTorchTensor], dim: int = 0) -> _FakeTorchTensor:
        arr = np.concatenate([t._arr for t in tensors], axis=dim)
        return _FakeTorchTensor(arr, device=tensors[0].device)

    def _as_tensor(arr: Any) -> _FakeTorchTensor:
        return _FakeTorchTensor(np.array(arr, copy=True))

    return types.SimpleNamespace(
        nn=fake_nn,
        as_tensor=_as_tensor,
        cat=_cat,
        no_grad=contextlib.nullcontext,
        float32=np.dtype(np.float32),
        float64=np.dtype(np.float64),
    )


# ============================================================ 1. ecosystem_capabilities


def test_ecosystem_capabilities_real_and_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida estrutura de ``ecosystem_capabilities``, lazy probing e flags CUDA/MPS."""
    caps = ecosystem_capabilities()
    assert isinstance(caps["python_version"], str)
    assert caps["available"]["numpy"] is True
    assert caps["versions"]["numpy"] == np.__version__
    assert isinstance(caps["torch_cuda_available"], bool)
    assert isinstance(caps["torch_mps_available"], bool)
    assert "torch_rnn" in caps["supported_domains"]
    assert "pandas_tabular" in caps["supported_domains"]
    for pkg in ("numpy", "pandas", "torch", "tokenizers", "gymnasium"):
        assert pkg in caps["packages"]
        assert pkg in caps["versions"]
        assert pkg in caps["available"]

    # Simula ambiente com torch + CUDA e sem gymnasium/tokenizers
    fake_torch_mod = types.SimpleNamespace(
        __version__="2.5.0+fake",
        cuda=types.SimpleNamespace(is_available=lambda: True),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_mod)
    monkeypatch.delitem(sys.modules, "gymnasium", raising=False)
    monkeypatch.delitem(sys.modules, "tokenizers", raising=False)
    monkeypatch.delitem(sys.modules, "pandas", raising=False)

    orig_find_spec = importlib.util.find_spec
    orig_version = importlib.metadata.version

    def _fake_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pandas":
            return object()
        if name in ("gymnasium", "tokenizers"):
            return None
        return orig_find_spec(name, *args, **kwargs)

    def _fake_version(name: str) -> str:
        if name == "pandas":
            return "2.2.9"
        return orig_version(name)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    monkeypatch.setattr(importlib.metadata, "version", _fake_version)

    probed = ecosystem_capabilities()
    assert probed["available"]["torch"] is True
    assert probed["versions"]["torch"] == "2.5.0+fake"
    assert probed["torch_cuda_available"] is True
    assert probed["torch_mps_available"] is False
    assert probed["available"]["pandas"] is True
    assert probed["versions"]["pandas"] == "2.2.9"
    assert "pandas" not in sys.modules  # consultou metadata sem importar pandas!
    assert probed["available"]["gymnasium"] is False
    assert probed["versions"]["gymnasium"] is None


# ======================================================== 2. predictions_to_dataframe


def test_predictions_to_dataframe_full_pipeline() -> None:
    """Valida softmax, TemperatureScaler, SplitConformalClassifier, nomes e erros."""
    logits = np.array(
        [
            [3.0, 0.5, -1.0],
            [0.2, 2.5, 0.1],
            [-0.5, 0.0, 2.0],
            [1.2, 1.0, -0.3],
        ],
        dtype=np.float64,
    )
    targets = np.array([0, 1, 2, 1], dtype=np.int64)

    scaler = TemperatureScaler()
    scaler.fit(logits, targets, lr=0.05, max_iter=20)

    # Calibra preditor conforme nas probabilidades calibradas
    with_scaler = predictions_to_dataframe(
        logits,
        targets=targets,
        scaler=scaler,
        class_names=["gato", "cao", "ave"],
        pandas_module=_FakePandas,
    )
    cal_probs = np.column_stack(
        [
            with_scaler["prob_gato"].to_numpy(),
            with_scaler["prob_cao"].to_numpy(),
            with_scaler["prob_ave"].to_numpy(),
        ]
    )
    conformal = SplitConformalClassifier(alpha=0.25)
    conformal.calibrate(cal_probs, targets)

    df = predictions_to_dataframe(
        Tensor(logits),
        targets=targets,
        conformal=conformal,
        scaler=scaler,
        class_names=["gato", "cao", "ave"],
        pandas_module=_FakePandas,
    )
    assert len(df) == 4
    assert df["pred_class"].tolist() == [0, 1, 2, 0]
    assert df["pred_label"].tolist() == ["gato", "cao", "ave", "gato"]
    assert df["y_true"].tolist() == [0, 1, 2, 1]
    assert df["correct"].tolist() == [True, True, True, False]
    assert all(0.0 < c <= 1.0 for c in df["confidence"].tolist())
    assert all(0.0 <= h <= math.log(3.0) + 1e-6 for h in df["predictive_entropy"].tolist())
    assert all(1 <= s <= 3 for s in df["set_size"].tolist())
    assert all(isinstance(v, bool) for v in df["covered"].tolist())
    assert np.allclose(cal_probs.sum(axis=1), 1.0)

    # Probabilidades já normalizadas sem scaler preservam valores diretamente
    raw_probs = np.array([[0.8, 0.2], [0.1, 0.9]], dtype=np.float64)
    df_p = predictions_to_dataframe(raw_probs, pandas_module=_FakePandas)
    assert df_p["confidence"].tolist() == pytest.approx([0.8, 0.9])
    assert df_p["pred_label"].tolist() == ["0", "1"]
    assert "y_true" not in df_p.columns
    assert "covered" not in df_p.columns

    # Validação de erros
    with pytest.raises(ValueError):
        predictions_to_dataframe(np.array([1.0, 2.0]), pandas_module=_FakePandas)
    with pytest.raises(ValueError):
        predictions_to_dataframe(
            logits, class_names=["a", "b"], pandas_module=_FakePandas
        )
    with pytest.raises(ValueError):
        predictions_to_dataframe(
            logits, targets=[0, 1], pandas_module=_FakePandas
        )


# ===================================== 3. convert_extended_module_to_torch (offline)


def test_convert_extended_norm_ffn_layerscale_and_container() -> None:
    """Testa tradução e paridade numérica de RMSNorm, SwiGLU, LayerScale e Sequential."""
    fake_torch = _make_fake_torch()
    rng = np.random.default_rng(7)
    x = rng.standard_normal((3, 8))

    # RMSNorm (com e sem afinidade)
    for affine in (True, False):
        rms = RMSNorm(8, eps=1e-6, elementwise_affine=affine)
        if affine:
            rms.weight.data = rng.uniform(0.5, 1.5, size=(8,))
        th_rms = convert_extended_module_to_torch(rms, torch_module=fake_torch)
        mt_out = rms(Tensor(x)).data
        th_out = th_rms(fake_torch.as_tensor(x)).numpy()
        assert np.allclose(mt_out, th_out, atol=1e-10)

    # SwiGLU
    swiglu = SwiGLU(8, hidden=16, bias=True, rng=rng)
    th_sw = convert_extended_module_to_torch(swiglu, torch_module=fake_torch)
    assert np.allclose(swiglu(Tensor(x)).data, th_sw(fake_torch.as_tensor(x)).numpy(), atol=1e-10)

    # LayerScale
    ls = LayerScale(8, init_values=0.25)
    ls.gamma.data = rng.uniform(0.1, 2.0, size=(8,))
    th_ls = convert_extended_module_to_torch(ls, torch_module=fake_torch)
    assert np.allclose(ls(Tensor(x)).data, th_ls(fake_torch.as_tensor(x)).numpy(), atol=1e-10)

    # Sequential composto contendo blocos estendidos
    seq = nn.Sequential(nn.Linear(8, 8, rng=rng), RMSNorm(8), SwiGLU(8, hidden=12, rng=rng), ls)
    th_seq = convert_extended_module_to_torch(seq, torch_module=fake_torch)
    assert np.allclose(seq(Tensor(x)).data, th_seq(fake_torch.as_tensor(x)).numpy(), atol=1e-10)


def test_convert_extended_vision_modules() -> None:
    """Testa tradução e paridade de SE2d, Channel/Spatial/CBAM, ConvNeXt e FPN."""
    fake_torch = _make_fake_torch()
    rng = np.random.default_rng(11)
    img = rng.standard_normal((2, 4, 8, 8))

    for mod in (
        SqueezeExcitation2d(4, reduction=2, rng=rng),
        ChannelAttention2d(4, reduction=2, rng=rng),
        SpatialAttention2d(kernel_size=3, rng=rng),
        CBAM2d(4, reduction=2, spatial_kernel=3, rng=rng),
        ConvNeXtBlock(4, kernel_size=3, expansion=2, layer_scale_init=0.1, rng=rng),
        ConvNeXtBlock(4, kernel_size=3, expansion=2, layer_scale_init=0.0, rng=rng),
    ):
        mod.eval()
        th_mod = convert_extended_module_to_torch(mod, torch_module=fake_torch)
        mt_out = mod(Tensor(img)).data
        th_out = th_mod(fake_torch.as_tensor(img)).numpy()
        assert np.allclose(mt_out, th_out, atol=1e-6)

    # ConvNeXtTiny
    tiny = ConvNeXtTiny(
        in_channels=2,
        num_classes=3,
        dims=(4, 8),
        depths=(1, 1),
        patch_size=2,
        kernel_size=3,
        rng=rng,
    )
    tiny.eval()
    img_tiny = rng.standard_normal((2, 2, 8, 8))
    th_tiny = convert_extended_module_to_torch(tiny, torch_module=fake_torch)
    assert np.allclose(
        tiny(Tensor(img_tiny)).data,
        th_tiny(fake_torch.as_tensor(img_tiny)).numpy(),
        atol=1e-6,
    )

    # FeaturePyramidNeck
    fpn = FeaturePyramidNeck([4, 8], out_channels=6, rng=rng)
    f0 = rng.standard_normal((2, 4, 8, 8))
    f1 = rng.standard_normal((2, 8, 4, 4))
    th_fpn = convert_extended_module_to_torch(fpn, torch_module=fake_torch)
    mt_outs = fpn([Tensor(f0), Tensor(f1)])
    th_outs = th_fpn([fake_torch.as_tensor(f0), fake_torch.as_tensor(f1)])
    assert len(mt_outs) == len(th_outs) == 2
    for m_o, t_o in zip(mt_outs, th_outs):
        assert np.allclose(m_o.data, t_o.numpy(), atol=1e-6)


def test_convert_extended_timeseries_and_geometric() -> None:
    """Testa tradução e paridade de RevIN, NLinear, DLinear, DeepSets e PointNet."""
    fake_torch = _make_fake_torch()
    rng = np.random.default_rng(19)
    ts = rng.standard_normal((2, 10, 3))

    # RevIN norm + denorm
    revin = RevIN(3, eps=1e-5, affine=True)
    revin.affine_weight.data = rng.uniform(0.5, 1.5, size=(3,))
    revin.affine_bias.data = rng.uniform(-0.5, 0.5, size=(3,))
    th_revin = convert_extended_module_to_torch(revin, torch_module=fake_torch)
    mt_n = revin(Tensor(ts), mode="norm")
    th_n = th_revin(fake_torch.as_tensor(ts), mode="norm")
    assert np.allclose(mt_n.data, th_n.numpy(), atol=1e-10)
    assert np.allclose(
        revin(mt_n, mode="denorm").data,
        th_revin(th_n, mode="denorm").numpy(),
        atol=1e-10,
    )

    # NLinear e DLinear (compartilhado e individual)
    for ind in (False, True):
        nl = NLinear(10, 4, channels=3, individual=ind, rng=rng)
        th_nl = convert_extended_module_to_torch(nl, torch_module=fake_torch)
        assert np.allclose(
            nl(Tensor(ts)).data, th_nl(fake_torch.as_tensor(ts)).numpy(), atol=1e-10
        )

        dl = DLinear(10, 4, kernel_size=3, channels=3, individual=ind, rng=rng)
        th_dl = convert_extended_module_to_torch(dl, torch_module=fake_torch)
        assert np.allclose(
            dl(Tensor(ts)).data, th_dl(fake_torch.as_tensor(ts)).numpy(), atol=1e-10
        )

    # DeepSets (sum, mean, max + mask)
    pts = rng.standard_normal((2, 6, 3))
    mask = np.array([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=bool)
    for pool in ("sum", "mean", "max"):
        ds = DeepSets(3, 8, 4, pool=pool, rng=rng)
        th_ds = convert_extended_module_to_torch(ds, torch_module=fake_torch)
        assert np.allclose(
            ds(Tensor(pts)).data, th_ds(fake_torch.as_tensor(pts)).numpy(), atol=1e-10
        )
        assert np.allclose(
            ds(Tensor(pts), mask=mask).data,
            th_ds(fake_torch.as_tensor(pts), mask=mask).numpy(),
            atol=1e-10,
        )

    # PointNetClassifier (com e sem TNet)
    for use_tnet in (True, False):
        pn = PointNetClassifier(
            in_dims=3, num_classes=4, hidden_dim=8, use_tnet=use_tnet, rng=rng
        )
        pn.eval()
        th_pn = convert_extended_module_to_torch(pn, torch_module=fake_torch)
        assert np.allclose(
            pn(Tensor(pts)).data, th_pn(fake_torch.as_tensor(pts)).numpy(), atol=1e-10
        )


def test_convert_extended_rnn_mha_and_llms() -> None:
    """Testa tradução e paridade de RNN, LSTM, GRU, MultiheadAttention, TransformerLM e GPT."""
    fake_torch = _make_fake_torch()
    rng = np.random.default_rng(29)

    # RNN, LSTM e GRU (multicamada e bidirecional)
    seq_in = rng.standard_normal((2, 5, 4))
    for rnn_cls in (RNN, LSTM, GRU):
        mod = rnn_cls(
            4, 6, num_layers=2, batch_first=True, bidirectional=True, rng=rng
        )
        mod.eval()
        th_mod = convert_extended_module_to_torch(mod, torch_module=fake_torch)
        assert hasattr(th_mod, "weight_ih_l0")
        assert hasattr(th_mod, "weight_ih_l0_reverse")
        assert hasattr(th_mod, "weight_hh_l1_reverse")
        mt_out, mt_state = mod(Tensor(seq_in))
        th_out, th_state = th_mod(fake_torch.as_tensor(seq_in))
        assert np.allclose(mt_out.data, th_out.numpy(), atol=1e-10)
        if rnn_cls is LSTM:
            assert np.allclose(mt_state[0].data, th_state[0].numpy(), atol=1e-10)
            assert np.allclose(mt_state[1].data, th_state[1].numpy(), atol=1e-10)
        else:
            assert np.allclose(mt_state.data, th_state.numpy(), atol=1e-10)

    # MultiheadAttention (com e sem bias)
    for use_bias in (True, False):
        mha = MultiheadAttention(8, 2, dropout=0.0, bias=use_bias, batch_first=True, rng=rng)
        mha.eval()
        th_mha = convert_extended_module_to_torch(mha, torch_module=fake_torch)
        qkv = rng.standard_normal((2, 4, 8))
        mt_out, mt_w = mha(Tensor(qkv), Tensor(qkv), Tensor(qkv))
        th_t = fake_torch.as_tensor(qkv)
        th_out, th_w = th_mha(th_t, th_t, th_t)
        assert np.allclose(mt_out.data, th_out.numpy(), atol=1e-10)
        assert mt_w is not None and th_w is not None
        assert np.allclose(mt_w.data, th_w.numpy(), atol=1e-10)

    # TransformerLM (tied e untied)
    idx = rng.integers(0, 16, size=(2, 5), dtype=np.int64)
    for tie in (True, False):
        lm = TransformerLM(
            vocab_size=16,
            d_model=8,
            n_heads=2,
            n_layers=1,
            n_kv_heads=1,
            tie_weights=tie,
            rng=rng,
        )
        lm.eval()
        th_lm = convert_extended_module_to_torch(lm, torch_module=fake_torch)
        assert hasattr(th_lm, "tok_emb") and hasattr(th_lm, "blocks")
        assert hasattr(th_lm, "norm") and hasattr(th_lm, "head")
        assert np.allclose(
            lm(idx).data, th_lm(fake_torch.as_tensor(idx)).numpy(), atol=1e-10
        )

    # GPT
    gpt = GPT(vocab_size=16, block_size=8, d_model=8, n_heads=2, n_layers=1, rng=rng)
    gpt.eval()
    th_gpt = convert_extended_module_to_torch(gpt, torch_module=fake_torch)
    assert hasattr(th_gpt, "tok_emb") and hasattr(th_gpt, "blocks")
    assert hasattr(th_gpt, "norm") and hasattr(th_gpt, "head")
    assert np.allclose(
        gpt(idx).data, th_gpt(fake_torch.as_tensor(idx)).numpy(), atol=1e-6
    )


def test_export_rl_policy_to_torch() -> None:
    """Testa exportação de políticas de PPO, A2C, REINFORCE, DQN e Sequential."""
    fake_torch = _make_fake_torch()
    rng = np.random.default_rng(37)
    obs = rng.standard_normal((3, 4))

    # PPO
    ppo = PPO(obs_dim=4, n_actions=2, hidden=8, rng=rng)
    th_ppo = export_rl_policy_to_torch(ppo, torch_module=fake_torch)
    assert th_ppo.training is False
    assert np.allclose(
        ppo.actor(Tensor(obs)).data, th_ppo(fake_torch.as_tensor(obs)).numpy(), atol=1e-10
    )

    # A2C, REINFORCE, DQN
    actor = MLP(4, [8], 2, activation="tanh", rng=rng)
    critic = MLP(4, [8], 1, activation="tanh", rng=rng)
    a2c = A2C(actor, critic, rng=rng)
    th_a2c = export_rl_policy_to_torch(a2c, torch_module=fake_torch)
    assert np.allclose(
        a2c.actor(Tensor(obs)).data, th_a2c(fake_torch.as_tensor(obs)).numpy(), atol=1e-10
    )

    reinforce = REINFORCE(nn.Sequential(nn.Linear(4, 2, rng=rng)), rng=rng)
    th_rf = export_rl_policy_to_torch(reinforce, torch_module=fake_torch)
    assert np.allclose(
        reinforce.policy(Tensor(obs)).data,
        th_rf(fake_torch.as_tensor(obs)).numpy(),
        atol=1e-10,
    )

    dqn = DQN(nn.Sequential(nn.Linear(4, 3, rng=rng)), n_actions=3, obs_shape=(4,), rng=rng)
    th_dqn = export_rl_policy_to_torch(dqn, torch_module=fake_torch)
    assert np.allclose(
        dqn.q_net(Tensor(obs)).data, th_dqn(fake_torch.as_tensor(obs)).numpy(), atol=1e-10
    )

    # Raw Sequential
    raw_seq = nn.Sequential(nn.Linear(4, 6, rng=rng), nn.Tanh(), nn.Linear(6, 2, rng=rng))
    th_raw = export_rl_policy_to_torch(raw_seq, torch_module=fake_torch)
    assert np.allclose(
        raw_seq(Tensor(obs)).data, th_raw(fake_torch.as_tensor(obs)).numpy(), atol=1e-10
    )

    with pytest.raises(TypeError):
        export_rl_policy_to_torch({"not": "an agent"}, torch_module=fake_torch)


# ============================================================ 4. TriadSession (offline)


def test_triad_session_end_to_end_offline() -> None:
    """Executa fluxo completo NumPy ↔ Pandas ↔ PyTorch em TriadSession offline."""
    fake_torch = _make_fake_torch()
    rng = np.random.default_rng(42)

    session = TriadSession(
        "demo-triad",
        dtype=np.float64,
        device="cpu",
        seed=42,
        pandas_module=_FakePandas,
        torch_module=fake_torch,
    )

    # 1) Capacidades e summary vazio
    caps = session.capabilities()
    assert caps["session_name"] == "demo-triad"
    assert caps["device"] == "cpu"
    empty_summary = session.summary_dataframe()
    assert len(empty_summary) == 0

    # 2) Preparação tabular sem vazamento (divisão temporal garante extremos só no teste)
    n = 30
    x1 = [float(i) for i in range(n)]
    x1[2] = float("nan")
    x1[-1] = 1e6  # outlier exclusivo de teste não deve contaminar treino
    cats = ["sp" if i % 2 == 0 else "rj" for i in range(n)]
    cats[-1] = "cat_inedita_teste"
    df_tab = _FakeDataFrame(
        {
            "t": list(range(n)),
            "x1": x1,
            "x2": [float(i) * 0.5 for i in range(n)],
            "uf": cats,
            "y": [i % 3 for i in range(n)],
        }
    )
    bundle = session.prepare_tabular(
        df_tab,
        num_cols=["x1", "x2"],
        cat_cols=["uf"],
        target_col="y",
        time_col="t",
        val_size=0.2,
        test_size=0.2,
    )
    assert bundle["preprocessor"].is_fitted
    assert len(bundle["train_df"]) + len(bundle["val_df"]) + len(bundle["test_df"]) == n
    assert bundle["feature_names"] == ["x1", "x2"]
    # Apenas <UNK>, 'rj', 'sp' vistos no treino; 'cat_inedita_teste' não vazou!
    assert bundle["cardinalities"] == (3,)
    assert int(bundle["test_dataset"].x_cat[-1, 0]) == 0
    # Estatísticas do treino não foram contaminadas pelo 1e6 do teste
    train_stats = bundle["preprocessor"].state_dict()["num_stats"]["x1"]
    assert train_stats["center"] < 50.0

    # 3) Conversão estendida, auditoria de paridade e benchmark
    model = nn.Sequential(
        nn.Linear(2, 6, rng=rng),
        RMSNorm(6),
        SwiGLU(6, hidden=8, rng=rng),
        LayerScale(6, init_values=0.5),
        nn.Linear(6, 3, rng=rng),
    )
    th_model = session.to_torch(model)
    x_eval = bundle["test_dataset"].x_num
    assert np.allclose(
        model(Tensor(x_eval)).data, th_model(fake_torch.as_tensor(x_eval)).numpy(), atol=1e-10
    )

    parity = session.audit_parity(model, [x_eval], atol=1e-6, rtol=1e-5)
    assert parity["passed"] is True
    assert parity["max_output_diff"] < 1e-10
    assert parity["max_param_grad_diffs"]  # verificou gradientes de todos os parâmetros

    # Auditoria também funciona com adaptadores LoRA fundidos e RNNs
    lora_layer = LoRALinear(nn.Linear(2, 3, rng=rng), r=2)
    lora_layer.lora_B.data = rng.standard_normal(lora_layer.lora_B.data.shape) * 0.1
    lora_parity = session.audit_parity(lora_layer, [x_eval], atol=1e-6, rtol=1e-5)
    assert lora_parity["passed"] is True

    lstm = LSTM(2, 4, batch_first=True, rng=rng)
    lstm_parity = session.audit_parity(
        lstm, [rng.standard_normal((2, 3, 2))], atol=1e-6, rtol=1e-5
    )
    assert lstm_parity["passed"] is True

    bench = session.benchmark(model, [x_eval], repeats=3)
    assert bench["repeats"] == 3
    assert bench["max_output_diff"] < 1e-10
    assert bench["minitorch_ms"] >= 0.0 and bench["torch_ms"] >= 0.0

    # 4) Análise de predições com calibração e conformal
    val_x = bundle["val_dataset"].x_num
    val_y = bundle["val_dataset"].y
    val_logits = model(Tensor(val_x)).data
    scaler = TemperatureScaler()
    scaler.fit(val_logits, val_y, max_iter=15)
    cal_df = predictions_to_dataframe(val_logits, scaler=scaler, pandas_module=_FakePandas)
    cal_p = np.column_stack([cal_df[f"prob_{c}"].to_numpy() for c in range(3)])
    conformal = SplitConformalClassifier(alpha=0.2)
    conformal.calibrate(cal_p, val_y)

    pred_df = session.analyze_predictions(
        model,
        x_eval,
        targets=bundle["test_dataset"].y,
        conformal=conformal,
        scaler=scaler,
        class_names=["baixo", "medio", "alto"],
    )
    assert len(pred_df) == len(x_eval)
    assert set(["pred_class", "pred_label", "confidence", "predictive_entropy"]).issubset(
        pred_df.columns
    )
    assert "set_size" in pred_df.columns and "covered" in pred_df.columns

    # 5) Trilha consolidada de auditoria em DataFrame
    summary = session.summary_dataframe()
    events = summary["event"].tolist()
    assert "prepare_tabular" in events
    assert "export_torch" in events
    assert "parity_audit" in events
    assert "benchmark" in events
    assert "analyze_predictions" in events
    assert len(summary) == len(session.events)


# =============================================== testes reais opcionais (Pandas / PyTorch)


@pytest.mark.skipif(not HAS_PANDAS, reason="pandas não está instalado")
def test_real_pandas_predictions_and_session() -> None:
    """Valida integração real com ``pandas.DataFrame`` quando Pandas está disponível."""
    import pandas as pd

    rng = np.random.default_rng(101)
    df = pd.DataFrame(
        {
            "f1": rng.standard_normal(24),
            "f2": rng.standard_normal(24),
            "cat": ["a", "b", "c"] * 8,
            "y": [0, 1, 2] * 8,
        }
    )
    session = TriadSession("real-pandas", seed=123)
    bundle = session.prepare_tabular(
        df, num_cols=["f1", "f2"], cat_cols=["cat"], target_col="y"
    )
    assert isinstance(bundle["train_df"], pd.DataFrame)
    model = nn.Sequential(nn.Linear(2, 3, rng=rng))
    pred_df = session.analyze_predictions(
        model, bundle["test_dataset"].x_num, targets=bundle["test_dataset"].y
    )
    assert isinstance(pred_df, pd.DataFrame)
    assert len(pred_df) == len(bundle["test_df"])
    summary = session.summary_dataframe()
    assert isinstance(summary, pd.DataFrame)
    assert len(summary) >= 2


@pytest.mark.skipif(not HAS_TORCH, reason="torch não está instalado")
def test_real_torch_extended_parity_and_rl_export() -> None:
    """Valida paridade real forward/backward contra PyTorch em arquiteturas estendidas."""
    import torch

    rng = np.random.default_rng(202)
    session = TriadSession("real-torch", device="cpu", seed=7, pandas_module=_FakePandas)

    # Blocos modernos com paridade completa de forward + gradientes
    x_vec = rng.standard_normal((2, 8))
    for mod in (
        RMSNorm(8),
        SwiGLU(8, hidden=12, rng=rng),
        LayerScale(8, init_values=0.2),
        DeepSets(4, 8, 3, pool="mean", rng=rng),
    ):
        inp = rng.standard_normal((2, 5, 4)) if isinstance(mod, DeepSets) else x_vec
        report = session.audit_parity(mod, [inp], atol=1e-5, rtol=1e-4)
        assert report["passed"] is True

    # Visão 2D + Séries temporais + Recorrentes + Atenção + LLM + RL
    img = rng.standard_normal((2, 4, 8, 8))
    for vis_mod in (
        SqueezeExcitation2d(4, reduction=2, rng=rng),
        CBAM2d(4, reduction=2, spatial_kernel=3, rng=rng),
        ConvNeXtBlock(4, kernel_size=3, expansion=2, rng=rng),
    ):
        vis_mod.eval()
        rep = session.audit_parity(vis_mod, [img], atol=1e-4, rtol=1e-3)
        assert rep["passed"] is True

    ts = rng.standard_normal((2, 10, 3))
    for ts_mod in (
        NLinear(10, 4, channels=3, rng=rng),
        DLinear(10, 4, kernel_size=3, channels=3, rng=rng),
    ):
        rep = session.audit_parity(ts_mod, [ts], atol=1e-5, rtol=1e-4)
        assert rep["passed"] is True

    lstm = LSTM(4, 6, num_layers=2, batch_first=True, bidirectional=True, rng=rng)
    lstm.eval()
    seq = rng.standard_normal((2, 5, 4))
    th_lstm = convert_extended_module_to_torch(lstm)
    mt_out, _ = lstm(Tensor(seq))
    th_out, _ = th_lstm(torch.as_tensor(seq))
    assert np.allclose(mt_out.data, th_out.detach().numpy(), atol=1e-5)

    mha = MultiheadAttention(8, 2, batch_first=True, rng=rng)
    mha.eval()
    th_mha = convert_extended_module_to_torch(mha)
    qkv = rng.standard_normal((2, 4, 8))
    mt_mha_out, _ = mha(Tensor(qkv), Tensor(qkv), Tensor(qkv))
    qkv_t = torch.as_tensor(qkv)
    th_mha_out, _ = th_mha(qkv_t, qkv_t, qkv_t)
    assert np.allclose(mt_mha_out.data, th_mha_out.detach().numpy(), atol=1e-5)

    lm = TransformerLM(vocab_size=16, d_model=8, n_heads=2, n_layers=1, rng=rng)
    lm.eval()
    idx = rng.integers(0, 16, size=(2, 5), dtype=np.int64)
    th_lm = convert_extended_module_to_torch(lm)
    assert np.allclose(
        lm(idx).data, th_lm(torch.as_tensor(idx)).detach().numpy(), atol=1e-5
    )

    ppo = PPO(obs_dim=4, n_actions=2, hidden=8, rng=rng)
    th_pol = export_rl_policy_to_torch(ppo)
    obs = rng.standard_normal((3, 4))
    assert np.allclose(
        ppo.actor(Tensor(obs)).data, th_pol(torch.as_tensor(obs)).detach().numpy(), atol=1e-5
    )
