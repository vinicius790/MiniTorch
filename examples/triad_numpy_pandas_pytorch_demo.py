#!/usr/bin/env python3
"""Tríade unificada NumPy + Pandas + PyTorch nos 15 domínios do MiniTorch.

Demonstra de ponta a ponta a integração entre ``minitorch.interop_hub``
(``TriadSession``, ``ecosystem_capabilities``, ``predictions_to_dataframe``,
``convert_extended_module_to_torch`` e ``export_rl_policy_to_torch``) e os 17
adaptadores de ``minitorch.interop_domains`` cobrindo todos os 15 domínios:

(a) Sondagem do ecossistema, ``TriadSession`` e fluxo tabular (``FTTransformer``).
(b) Fita de autograd (``autograd_tape_to_dataframe``) e placar de paridade.
(c) Visão (``ConvNeXtTiny``), grafos/EGNN 3D e nuvens de pontos (``PointNet``).
(d) Transformer/LLM e alinhamento por preferências (DPO/SimPO + auditoria).
(e) Neural ODE/Flow Matching e PINNs (campo, derivadas e jato vs autograd).
(f) Séries temporais (``RevIN``/``DLinear``), RNN e comparativo de otimizadores
    (``Muon`` vs ``SophiaG`` vs ``AdamW``).
(g) Quantização ``int8``, RL (``PPO``), predição conforme e otimização bayesiana.
(h) Tradução estendida para PyTorch, exportação de política RL e resumo da sessão.

Quando ``pandas`` e/ou ``torch`` estão instalados, usa as bibliotecas reais;
caso contrário, executa o mesmo fluxo com dublês leves duck-typed 100% offline.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import Tensor, functional as F, nn, optim  # noqa: E402
from minitorch.alignment import dpo_loss, sequence_log_probs, simpo_loss  # noqa: E402
from minitorch.bayes_opt import BayesianOptimizer  # noqa: E402
from minitorch.flow_matching import odeint_trajectory  # noqa: E402
from minitorch.interop_domains import (  # noqa: E402
    alignment_audit_to_dataframe,
    autograd_tape_to_dataframe,
    bayes_opt_to_dataframe,
    compare_optimizers_to_dataframe,
    conformal_audit_to_dataframe,
    forecast_to_dataframe,
    graph_from_dataframes,
    graph_to_torch_dict,
    image_manifest_to_dataset,
    ode_trajectory_to_dataframe,
    parity_suite_to_dataframe,
    pinn_solution_to_dataframe,
    pointcloud_dataframe_to_tensor,
    preference_dataframe_to_batches,
    quantization_report_to_dataframe,
    rl_rollout_to_dataframe,
    verify_pinn_jet_vs_torch_autograd,
)
from minitorch.interop_hub import (  # noqa: E402
    TriadSession,
    convert_extended_module_to_torch,
    ecosystem_capabilities,
    export_rl_policy_to_torch,
    predictions_to_dataframe,
)
from minitorch.interop_torch import to_torch_tensor  # noqa: E402
from minitorch.models import MLP, TransformerLM  # noqa: E402
from minitorch.nn.attention_vision import ConvNeXtTiny  # noqa: E402
from minitorch.nn.geometric import EGNNLayer, PointNetClassifier  # noqa: E402
from minitorch.nn.llm import SwiGLU  # noqa: E402
from minitorch.nn.tabular import FTTransformer  # noqa: E402
from minitorch.optim.modern import Muon, SophiaG  # noqa: E402
from minitorch.pinn import PINNNet, collocation_1d  # noqa: E402
from minitorch.quantization import quantize_dynamic  # noqa: E402
from minitorch.rl.envs import CartPole  # noqa: E402
from minitorch.rl.ppo import PPO  # noqa: E402
from minitorch.text import CharTokenizer  # noqa: E402
from minitorch.timeseries import DLinear, RevIN  # noqa: E402
from minitorch.uncertainty import SplitConformalClassifier, TemperatureScaler  # noqa: E402


# ============================================================ dublê offline Pandas


class _MiniSeries:
    """Série duck-typed mínima compatível com ``pandas.Series``."""

    def __init__(self, values: Sequence[Any]) -> None:
        self._values = list(values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, idx: Any) -> Any:
        return self._values[idx]

    def tolist(self) -> List[Any]:
        return list(self._values)

    def to_numpy(self, dtype: Any = None, na_value: Any = None) -> np.ndarray:
        vals = self._values
        if na_value is not None:
            vals = [na_value if v is None else v for v in vals]
        if dtype is not None:
            return np.asarray(vals, dtype=dtype)
        return np.asarray(vals)


class _MiniILoc:
    """Indexador ``.iloc`` mínimo para ``_MiniDataFrame``."""

    def __init__(self, df: _MiniDataFrame) -> None:
        self._df = df

    def __getitem__(self, idx: Any) -> _MiniDataFrame:
        n = len(self._df)
        if isinstance(idx, slice):
            indices = list(range(*idx.indices(n)))
        elif isinstance(idx, (int, np.integer)):
            indices = [int(idx)]
        else:
            indices = [int(i) for i in idx]
        return _MiniDataFrame(
            {col: [self._df._data[col][i] for i in indices] for col in self._df.columns}
        )


class _MiniDataFrame:
    """DataFrame duck-typed mínimo compatível com ``pandas.DataFrame``."""

    def __init__(self, data: Any = None) -> None:
        if data is None:
            self._data: Dict[str, List[Any]] = {}
        elif isinstance(data, _MiniDataFrame):
            self._data = {k: list(v) for k, v in data._data.items()}
        elif isinstance(data, Mapping):
            self._data = {str(k): list(v) for k, v in data.items()}
        elif isinstance(data, list):
            keys: List[str] = []
            for row in data:
                for k in row:
                    if str(k) not in keys:
                        keys.append(str(k))
            self._data = {k: [row.get(k, None) for row in data] for k in keys}
        else:
            raise TypeError(f"tipo não suportado em _MiniDataFrame: {type(data).__name__}")
        self.columns: List[str] = list(self._data.keys())

    @property
    def iloc(self) -> _MiniILoc:
        return _MiniILoc(self)

    def __len__(self) -> int:
        if not self.columns:
            return 0
        return len(self._data[self.columns[0]])

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (list, tuple)):
            return _MiniDataFrame({str(c): list(self._data[str(c)]) for c in key})
        return _MiniSeries(self._data[str(key)])

    def to_numpy(self) -> np.ndarray:
        if not self.columns:
            return np.empty((0, 0))
        return np.column_stack([np.asarray(self._data[c]) for c in self.columns])


class _MiniPandas:
    """Módulo Pandas mínimo para execução sem ``pandas`` instalado."""

    DataFrame = _MiniDataFrame


# ============================================================ dublê offline PyTorch


def _unwrap_arr(value: Any) -> np.ndarray:
    if isinstance(value, _MiniTorchTensor):
        return value._t.data
    if isinstance(value, Tensor):
        return value.data
    return np.asarray(value)


def _as_mt(value: Any) -> Tensor:
    if isinstance(value, _MiniTorchTensor):
        return value._t
    if isinstance(value, Tensor):
        return value
    return Tensor(np.asarray(value))


class _MiniTorchTensor:
    """Tensor duck-typed compatível com PyTorch (incluindo jato 2a ordem para PINNs)."""

    def __init__(self, data: Any, requires_grad: bool = False) -> None:
        if isinstance(data, _MiniTorchTensor):
            arr = np.array(data._t.data, copy=True)
            self._t = Tensor(arr, requires_grad=requires_grad, dtype=arr.dtype)
        elif isinstance(data, Tensor):
            self._t = data
        else:
            arr = np.array(data, copy=True)
            self._t = Tensor(arr, requires_grad=requires_grad, dtype=arr.dtype)
        self._jet: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._slice_jet: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._grad2_table: Optional[np.ndarray] = None
        self._grad2_col: Optional[Tuple[int, np.ndarray]] = None

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._t.shape

    @property
    def dtype(self) -> np.dtype:
        return self._t.data.dtype

    @property
    def T(self) -> _MiniTorchTensor:
        return _MiniTorchTensor(self._t.T)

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
        self._t.grad = None if value is None else np.array(_unwrap_arr(value), copy=True)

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
        if flag and self._t.ndim == 2 and self._t.data.dtype.kind == "f":
            n_pts, dim = self._t.shape
            eye = np.broadcast_to(
                np.eye(dim, dtype=np.float64)[None, :, :], (n_pts, dim, dim)
            ).copy()
            self._jet = (eye, np.zeros_like(eye))
        return self

    def cpu(self) -> _MiniTorchTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._t.data

    def backward(self, gradient: Optional[Any] = None) -> None:
        if gradient is None:
            self._t.backward()
        else:
            grad_arr = np.asarray(_unwrap_arr(gradient), dtype=self._t.data.dtype)
            self._t.backward(grad_arr)

    def __getitem__(self, idx: Any) -> _MiniTorchTensor:
        out = _MiniTorchTensor(self._t[idx])
        if (
            isinstance(idx, tuple)
            and len(idx) == 2
            and isinstance(idx[0], slice)
            and isinstance(idx[1], (int, np.integer))
        ):
            col = int(idx[1])
            if self._jet is not None:
                out._slice_jet = (self._jet[0][:, :, col], self._jet[1][:, :, col])
            if self._grad2_table is not None:
                out._grad2_col = (col, self._grad2_table[:, col])
        return out

    def __matmul__(self, other: Any) -> _MiniTorchTensor:
        return _MiniTorchTensor(self._t @ _as_mt(other))

    def __add__(self, other: Any) -> _MiniTorchTensor:
        rhs = other._t if isinstance(other, _MiniTorchTensor) else other
        return _MiniTorchTensor(self._t + rhs)

    def __sub__(self, other: Any) -> _MiniTorchTensor:
        rhs = other._t if isinstance(other, _MiniTorchTensor) else other
        return _MiniTorchTensor(self._t - rhs)

    def __mul__(self, other: Any) -> _MiniTorchTensor:
        rhs = other._t if isinstance(other, _MiniTorchTensor) else other
        out = _MiniTorchTensor(self._t * rhs)
        if self._jet is not None and isinstance(other, (int, float, np.number)):
            s = float(other)
            out._jet = (self._jet[0] * s, self._jet[1] * s)
        return out

    def __rmul__(self, other: Any) -> _MiniTorchTensor:
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> _MiniTorchTensor:
        rhs = other._t if isinstance(other, _MiniTorchTensor) else other
        return _MiniTorchTensor(self._t / rhs)

    def sum(self, dim: Any = None, keepdim: bool = False) -> _MiniTorchTensor:
        out = _MiniTorchTensor(self._t.sum(axis=dim, keepdims=keepdim))
        if dim is None:
            out._slice_jet = self._slice_jet
            out._grad2_col = self._grad2_col
        return out

    def mean(self, dim: Any = None, keepdim: bool = False) -> _MiniTorchTensor:
        return _MiniTorchTensor(self._t.mean(axis=dim, keepdims=keepdim))

    def max(self, dim: Any = None, keepdim: bool = False) -> _MiniTorchTensor:
        return _MiniTorchTensor(self._t.max(axis=dim, keepdims=keepdim))

    def sqrt(self) -> _MiniTorchTensor:
        return _MiniTorchTensor(self._t.sqrt())

    def tanh(self) -> _MiniTorchTensor:
        out = _MiniTorchTensor(self._t.tanh())
        if self._jet is not None:
            a = np.tanh(self._t.data.astype(np.float64))
            d1 = 1.0 - a * a
            d2 = -2.0 * a * d1
            j1, j2 = self._jet
            out._jet = (j1 * d1[:, None, :], j2 * d1[:, None, :] + (j1 * j1) * d2[:, None, :])
        return out

    def sin(self) -> _MiniTorchTensor:
        out = _MiniTorchTensor(self._t.sin())
        if self._jet is not None:
            arr = self._t.data.astype(np.float64)
            a, d1 = np.sin(arr), np.cos(arr)
            d2 = -a
            j1, j2 = self._jet
            out._jet = (j1 * d1[:, None, :], j2 * d1[:, None, :] + (j1 * j1) * d2[:, None, :])
        return out

    def permute(self, *dims: int) -> _MiniTorchTensor:
        return _MiniTorchTensor(self._t.permute(*dims))

    def reshape(self, *shape: int) -> _MiniTorchTensor:
        return _MiniTorchTensor(self._t.reshape(*shape))

    def unsqueeze(self, dim: int) -> _MiniTorchTensor:
        return _MiniTorchTensor(self._t.unsqueeze(dim))

    def expand(self, *shape: int) -> _MiniTorchTensor:
        return _MiniTorchTensor(self._t.expand(*shape))


class Parameter(_MiniTorchTensor):
    """Parâmetro duck-typed equivalente a ``torch.nn.Parameter``."""

    def __init__(self, data: Any, requires_grad: bool = True) -> None:
        super().__init__(data, requires_grad=requires_grad)


class Module:
    """Base duck-typed equivalente a ``torch.nn.Module``."""

    def __init__(self) -> None:
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "_buffers", OrderedDict())
        object.__setattr__(self, "training", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, Parameter):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        elif value is None and name in self._parameters:
            self._parameters.pop(name, None)
        object.__setattr__(self, name, value)

    def register_buffer(self, name: str, tensor: Optional[_MiniTorchTensor]) -> None:
        self._buffers[name] = tensor
        object.__setattr__(self, name, tensor)

    def train(self, mode: bool = True) -> Module:
        object.__setattr__(self, "training", bool(mode))
        for child in self._modules.values():
            child.train(mode)
        return self

    def eval(self) -> Module:
        return self.train(False)

    def named_children(self) -> Iterator[Tuple[str, Module]]:
        return iter(self._modules.items())

    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, Parameter]]:
        for name, param in self._parameters.items():
            yield (f"{prefix}.{name}" if prefix else name), param
        for mod_name, child in self._modules.items():
            sub = f"{prefix}.{mod_name}" if prefix else mod_name
            yield from child.named_parameters(sub)

    def parameters(self) -> Iterator[Parameter]:
        for _, param in self.named_parameters():
            yield param

    def buffers(self) -> Iterator[Optional[_MiniTorchTensor]]:
        for buf in self._buffers.values():
            yield buf
        for child in self._modules.values():
            yield from child.buffers()

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.grad = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


class Linear(Module):
    """Camada linear duck-typed compatível com ``torch.nn.Linear``."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features, self.out_features = int(in_features), int(out_features)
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
    def forward(self, x: _MiniTorchTensor) -> _MiniTorchTensor:
        return _MiniTorchTensor(F.relu(x._t))


class Tanh(Module):
    def forward(self, x: _MiniTorchTensor) -> _MiniTorchTensor:
        return x.tanh()


class Dropout(Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = float(p)

    def forward(self, x: _MiniTorchTensor) -> _MiniTorchTensor:
        return x


class Sequential(Module):
    def __init__(self, *args: Any) -> None:
        super().__init__()
        items = (
            args[0].items()
            if (len(args) == 1 and isinstance(args[0], OrderedDict))
            else ((str(i), m) for i, m in enumerate(args))
        )
        for key, mod in items:
            self._modules[str(key)] = mod

    def forward(self, x: _MiniTorchTensor) -> _MiniTorchTensor:
        out = x
        for mod in self._modules.values():
            out = mod(out)
        return out


class ModuleList(Module):
    def __init__(self, modules: Sequence[Module] = ()) -> None:
        super().__init__()
        for idx, mod in enumerate(modules):
            self._modules[str(idx)] = mod

    def __getitem__(self, idx: int) -> Module:
        return list(self._modules.values())[idx]

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())


class _MiniTorchFunctional:
    @staticmethod
    def linear(
        x: _MiniTorchTensor,
        weight: _MiniTorchTensor,
        bias: Optional[_MiniTorchTensor] = None,
    ) -> _MiniTorchTensor:
        out_t = x._t @ weight._t.T
        if bias is not None:
            out_t = out_t + bias._t
        out = _MiniTorchTensor(out_t)
        if x._jet is not None and x._jet[0].shape[-1] == weight._t.shape[1]:
            w_t = weight._t.data.astype(np.float64).T
            out._jet = (x._jet[0] @ w_t, x._jet[1] @ w_t)
        return out

    @staticmethod
    def relu(x: _MiniTorchTensor) -> _MiniTorchTensor:
        return _MiniTorchTensor(F.relu(x._t))

    @staticmethod
    def silu(x: _MiniTorchTensor) -> _MiniTorchTensor:
        return _MiniTorchTensor(F.silu(x._t))

    @staticmethod
    def avg_pool1d(x: _MiniTorchTensor, kernel_size: int, stride: int = 1) -> _MiniTorchTensor:
        return _MiniTorchTensor(F.avg_pool1d(x._t, kernel_size=kernel_size, stride=stride))


class _MiniTorchAutograd:
    @staticmethod
    def grad(
        output: _MiniTorchTensor,
        inputs: _MiniTorchTensor,
        create_graph: bool = False,
        retain_graph: bool = False,
        allow_unused: bool = False,
    ) -> Tuple[Optional[_MiniTorchTensor]]:
        del retain_graph, allow_unused
        if output._slice_jet is not None:
            j1, j2 = output._slice_jet
            g1 = _MiniTorchTensor(j1.copy(), requires_grad=bool(create_graph))
            g1._grad2_table = j2.copy()
            return (g1,)
        if output._grad2_col is not None:
            col_idx, vals = output._grad2_col
            g2 = np.zeros_like(inputs._t.data, dtype=np.float64)
            g2[:, col_idx] = vals
            return (_MiniTorchTensor(g2, requires_grad=False),)
        return (None,)


class _MiniTorchNN:
    Module = Module
    Parameter = Parameter
    Linear = Linear
    ReLU = ReLU
    Tanh = Tanh
    Dropout = Dropout
    Sequential = Sequential
    ModuleList = ModuleList
    functional = _MiniTorchFunctional


class _MiniTorchBackend:
    """Backend PyTorch mínimo para execução sem ``torch`` instalado."""

    nn = _MiniTorchNN
    autograd = _MiniTorchAutograd
    float32 = np.float32
    float64 = np.float64
    int64 = np.int64

    @staticmethod
    def as_tensor(arr: Any) -> _MiniTorchTensor:
        return _MiniTorchTensor(np.asarray(arr), requires_grad=False)

    @staticmethod
    def cat(tensors: Sequence[_MiniTorchTensor], dim: int = 0) -> _MiniTorchTensor:
        return _MiniTorchTensor(mt.cat([t._t for t in tensors], axis=dim))

    @staticmethod
    def tanh(x: _MiniTorchTensor) -> _MiniTorchTensor:
        return x.tanh()

    @staticmethod
    def sin(x: _MiniTorchTensor) -> _MiniTorchTensor:
        return x.sin()

    @staticmethod
    def no_grad() -> Any:
        return mt.no_grad()


def _load_backends() -> Tuple[Any, bool, Any, bool]:
    if importlib.util.find_spec("pandas") is not None:
        import pandas as pd_mod  # type: ignore[import-not-found]

        real_pd = True
    else:
        pd_mod, real_pd = _MiniPandas(), False

    if importlib.util.find_spec("torch") is not None:
        import torch as th_mod  # type: ignore[import-not-found]

        real_th = True
    else:
        th_mod, real_th = _MiniTorchBackend(), False

    return pd_mod, real_pd, th_mod, real_th


def main() -> None:
    mt.manual_seed(42)
    rng = np.random.default_rng(42)
    pd_mod, real_pd, th_mod, real_th = _load_backends()
    pd_lbl = "pandas real" if real_pd else "duble offline"
    th_lbl = "torch real" if real_th else "duble offline"
    print(f"=== Triade NumPy + Pandas ({pd_lbl}) + PyTorch ({th_lbl}) ===")

    # (a) Ecossistema, TriadSession e Tabular (FTTransformer + predictions_to_dataframe)
    caps = ecosystem_capabilities()
    session = TriadSession(
        "triad-15-dominios", seed=42, pandas_module=pd_mod, torch_module=th_mod
    )
    sess_caps = session.capabilities()
    assert len(caps["supported_domains"]) >= 10 and sess_caps["session_name"] == "triad-15-dominios"

    n_tab = 40
    x1 = rng.normal(0.0, 1.0, size=n_tab)
    x2 = rng.normal(2.0, 0.8, size=n_tab)
    grupos = [["norte", "sul"][i % 2] for i in range(n_tab)]
    alvos = (x1 + 0.5 * (x2 - 2.0) > 0.0).astype(np.int64)
    tab_df = pd_mod.DataFrame(
        {"x1": x1.tolist(), "x2": x2.tolist(), "grupo": grupos, "alvo": alvos.tolist()}
    )
    tab = session.prepare_tabular(
        tab_df, num_cols=["x1", "x2"], cat_cols=["grupo"], target_col="alvo",
        val_size=0.2, test_size=0.2,
    )
    val_ds = tab["val_dataset"]
    assert val_ds is not None and val_ds.x_cat is not None and val_ds.y is not None
    ft = FTTransformer(
        n_num_features=len(tab["feature_names"]), d_token=8, n_heads=2, n_layers=1,
        n_classes=2, cardinalities=tab["cardinalities"], rng=np.random.default_rng(1),
    )
    tab_preds_df = session.analyze_predictions(
        ft, (val_ds.x_num, val_ds.x_cat), targets=val_ds.y, class_names=("neg", "pos")
    )
    assert len(tab_preds_df) == len(val_ds) and "confidence" in tab_preds_df.columns
    print(
        f"[a] Ecossistema ({len(caps['supported_domains'])} dominios) | "
        f"Tabular FTTransformer: {len(tab['train_df'])}/{len(tab['val_df'])} linhas, "
        f"colunas pred={len(tab_preds_df.columns)}"
    )

    # (b) Autograd (fita em DataFrame) e suite de paridade contra PyTorch
    x_ag = Tensor(np.array([[1.2, -0.4], [0.5, 1.5]], dtype=np.float64), requires_grad=True)
    w_ag = Tensor(np.array([[0.7], [-0.9]], dtype=np.float64), requires_grad=True)
    loss_ag = ((x_ag @ w_ag).tanh() * (x_ag @ w_ag).tanh()).sum()
    loss_ag.backward()
    tape_df = autograd_tape_to_dataframe(loss_ag, pandas_module=pd_mod)

    a_p = rng.standard_normal((3, 4))
    b_p = rng.standard_normal((4, 2))
    parity_df = parity_suite_to_dataframe(
        [
            {
                "name": "matmul_tanh",
                "mt_fn": lambda a, b: (a @ b).tanh().sum(),
                "torch_fn": lambda a, b: th_mod.tanh(a @ b).sum(),
                "inputs": [a_p, b_p],
            }
        ],
        torch_module=th_mod,
        pandas_module=pd_mod,
    )
    assert len(tape_df) >= 5 and bool(parity_df["passed"].to_numpy()[0])
    print(
        f"[b] Autograd tape={len(tape_df)} nos | "
        f"Paridade max_out={float(parity_df['max_output_diff'].to_numpy()[0]):.2e}"
    )

    # (c) Visao (ConvNeXtTiny), GNN/EGNN 3D e nuvens de pontos (PointNetClassifier)
    img_df = pd_mod.DataFrame(
        {
            "image": [rng.integers(0, 255, size=(1, 8, 8)) for _ in range(4)],
            "label": [0, 1, 0, 1],
        }
    )
    img_ds = image_manifest_to_dataset(img_df, normalize_255=True)
    convnext = ConvNeXtTiny(
        in_channels=1, num_classes=2, dims=(4, 8), depths=(1, 1), patch_size=2,
        kernel_size=3, rng=np.random.default_rng(2),
    )
    cn_logits = convnext(Tensor(img_ds.tensors[0]))
    assert cn_logits.shape == (4, 2)

    nodes_df = pd_mod.DataFrame(
        {
            "node_id": ["a0", "a1", "a2", "a3"],
            "f0": [1.0, 0.2, -0.5, 0.8],
            "f1": [0.3, -0.7, 0.9, 0.1],
            "x": [0.0, 1.0, 0.0, 1.0],
            "y": [0.0, 0.0, 1.0, 1.0],
            "z": [0.0, 0.5, 0.5, 1.0],
            "label": [0, 0, 1, 1],
        }
    )
    edges_df = pd_mod.DataFrame(
        {"src": ["a0", "a1", "a2"], "dst": ["a1", "a2", "a3"], "bond": [1.0, 0.5, 1.0]}
    )
    graph = graph_from_dataframes(
        nodes_df, edges_df, node_id_col="node_id", feature_cols=["f0", "f1"],
        coord_cols=["x", "y", "z"], label_col="label", edge_attr_cols=["bond"],
        undirected=True,
    )
    egnn = EGNNLayer(node_dim=2, hidden_dim=6, edge_dim=1, rng=np.random.default_rng(3))
    h_egnn, x_egnn = egnn(
        Tensor(graph["x"]), Tensor(graph["coords"]), graph["edge_index"], Tensor(graph["edge_attr"])
    )
    th_graph = graph_to_torch_dict(graph, torch_module=th_mod)
    assert h_egnn.shape == (4, 2) and x_egnn.shape == (4, 3) and "edge_index" in th_graph

    pc_rows = 12
    pc_df = pd_mod.DataFrame(
        {
            "cloud_id": ["c0"] * 6 + ["c1"] * 6,
            "x": rng.normal(size=pc_rows).tolist(),
            "y": rng.normal(size=pc_rows).tolist(),
            "z": rng.normal(size=pc_rows).tolist(),
            "label": [0] * 6 + [1] * 6,
        }
    )
    pc = pointcloud_dataframe_to_tensor(pc_df, label_col="label")
    pointnet = PointNetClassifier(
        in_dims=3, num_classes=2, hidden_dim=8, use_tnet=True, dropout=0.0,
        rng=np.random.default_rng(4),
    )
    pn_logits = pointnet(Tensor(pc["points"]))
    assert pn_logits.shape == (2, 2)
    print(
        f"[c] ConvNeXt={tuple(cn_logits.shape)} | "
        f"EGNN={tuple(h_egnn.shape)}/{tuple(x_egnn.shape)} | "
        f"PointNet={tuple(pn_logits.shape)}"
    )

    # (d) Transformer/LLM e Alinhamento por preferencias (DPO + SimPO + auditoria)
    pref_df = pd_mod.DataFrame(
        {
            "prompt": ["soma:", "cor:", "item:"],
            "chosen": ["dois", "azul", "ok"],
            "rejected": ["erro", "nulo", "x"],
        }
    )
    corpus = "soma:cor:item:doisazulokerronulox?"
    tok = CharTokenizer(["<pad>"] + sorted(set(corpus)), unk="?")
    pref = preference_dataframe_to_batches(
        pref_df, prompt_col="prompt", tokenizer=tok, max_len=12, pad_id=0
    )
    lm_pi = TransformerLM(
        vocab_size=tok.vocab_size, d_model=8, n_heads=2, n_layers=1,
        max_seq_len=16, rng=np.random.default_rng(5),
    )
    lm_ref = copy.deepcopy(lm_pi)
    pi_c = sequence_log_probs(lm_pi(pref["chosen_ids"]), pref["chosen_ids"], pref["chosen_mask"])
    pi_r = sequence_log_probs(
        lm_pi(pref["rejected_ids"]), pref["rejected_ids"], pref["rejected_mask"]
    )
    ref_c = sequence_log_probs(
        lm_ref(pref["chosen_ids"]), pref["chosen_ids"], pref["chosen_mask"]
    )
    ref_r = sequence_log_probs(
        lm_ref(pref["rejected_ids"]), pref["rejected_ids"], pref["rejected_mask"]
    )
    loss_dpo, chosen_rew, rejected_rew = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.2)
    loss_dpo.backward()
    loss_simpo = simpo_loss(pi_c * 0.25, pi_r * 0.25, beta=1.0, gamma=0.2)
    align_df = alignment_audit_to_dataframe(
        chosen_rew, rejected_rew, prompts=pref_df["prompt"].tolist(), pandas_module=pd_mod
    )
    assert np.isfinite(loss_dpo.item()) and np.isfinite(loss_simpo.item()) and len(align_df) == 3
    print(
        f"[d] LLM+Alinhamento DPO={loss_dpo.item():.3f}, SimPO={loss_simpo.item():.3f} | "
        f"Auditoria={len(align_df)} pares"
    )

    # (e) Flow Matching / Neural ODE e PINNs (campo, derivadas e jato vs PyTorch)
    t_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    y0_ode = Tensor(np.array([[1.0, 0.0]], dtype=np.float64))
    traj = odeint_trajectory(
        lambda _t, y: mt.stack([y[:, 1], y[:, 0] * (-1.0)], axis=-1),
        y0_ode, t_grid, method="rk4",
    )
    ode_df = ode_trajectory_to_dataframe(
        t_grid, traj, state_names=("q", "p"), sample_idx=0, pandas_module=pd_mod
    )
    pinn_net = PINNNet(
        in_features=1, hidden_features=8, hidden_layers=1, out_features=1,
        rng=np.random.default_rng(6),
    )
    x_colloc = collocation_1d(6, 0.0, 1.0)
    pinn_df = pinn_solution_to_dataframe(
        pinn_net, x_colloc, exact_fn=lambda x: np.sin(np.pi * x),
        coord_names=("x",), pandas_module=pd_mod,
    )
    jet_res = verify_pinn_jet_vs_torch_autograd(pinn_net, x_colloc, torch_module=th_mod)
    assert len(ode_df) == 6 and len(pinn_df) == 6 and jet_res["passed"]
    print(
        f"[e] ODE={len(ode_df)} passos | PINN={len(pinn_df)} pontos | "
        f"Jet vs PyTorch passed={jet_res['passed']} (d2u={jet_res['max_d2u_diff']:.2e})"
    )

    # (f) Series temporais (RevIN+DLinear), RNN e comparativo Muon vs SophiaG vs AdamW
    x_ts = rng.normal(size=(2, 8, 2))
    y_ts = rng.normal(size=(2, 4, 2))
    revin = RevIN(num_features=2)
    dlinear = DLinear(
        seq_len=8, pred_len=4, kernel_size=3, channels=2, rng=np.random.default_rng(7)
    )
    pred_ts = revin(dlinear(revin(Tensor(x_ts), mode="norm")), mode="denorm")
    fc_df = forecast_to_dataframe(
        y_ts, pred_ts, lower=pred_ts.data - 0.5, upper=pred_ts.data + 0.5,
        channel_names=("carga", "temp"), pandas_module=pd_mod,
    )
    rnn_mod = nn.RNN(input_size=2, hidden_size=4, batch_first=True, rng=np.random.default_rng(8))
    rnn_out, _ = rnn_mod(Tensor(x_ts[:, :6, :]))
    assert rnn_out.shape == (2, 6, 4)

    target_eye = np.eye(4, dtype=np.float64)
    opt_df = compare_optimizers_to_dataframe(
        lambda ps: ((ps[0] - Tensor(target_eye)) * (ps[0] - Tensor(target_eye))).mean(),
        [(4, 4)],
        {
            "Muon": lambda ps: Muon(ps, lr=0.05),
            "SophiaG": lambda ps: SophiaG(ps, lr=0.05),
            "AdamW": lambda ps: optim.AdamW(ps, lr=0.05),
        },
        steps=6,
        seed=7,
        pandas_module=pd_mod,
    )
    assert len(fc_df) == 16 and len(opt_df) == 18
    print(
        f"[f] Forecast={len(fc_df)} linhas | RNN={tuple(rnn_out.shape)} | "
        f"Otimizadores (Muon/SophiaG/AdamW)={len(opt_df)} registros"
    )

    # (g) Quantizacao int8, RL (PPO), Predicao Conforme e Otimizacao Bayesiana
    fp_mlp = MLP(4, [8], 3, activation="relu", rng=np.random.default_rng(9))
    q_mlp = quantize_dynamic(copy.deepcopy(fp_mlp))
    x_q = rng.standard_normal((6, 4))
    q_df = quantization_report_to_dataframe(fp_mlp, q_mlp, x_q, pandas_module=pd_mod)
    assert float(q_df["compression_ratio"].to_numpy()[0]) > 1.0

    env = CartPole(max_steps=20)
    ppo = PPO(obs_dim=4, n_actions=2, hidden=8, rng=np.random.default_rng(10))
    obs_cur, _ = env.reset(seed=42)
    obs_l, act_l, rew_l, done_l, val_l, lp_l = [], [], [], [], [], []
    for _ in range(10):
        act, lp, val = ppo.act(obs_cur)
        nxt, rew, term, trunc, _ = env.step(act)
        done = bool(term or trunc)
        obs_l.append(obs_cur)
        act_l.append(act)
        rew_l.append(rew)
        done_l.append(done)
        val_l.append(val)
        lp_l.append(lp)
        obs_cur = env.reset(seed=43)[0] if done else nxt
    rl_df = rl_rollout_to_dataframe(
        obs_l, act_l, rew_l, done_l, values=val_l, log_probs=lp_l, pandas_module=pd_mod
    )

    logits_cal = rng.normal(size=(12, 3))
    y_cal = np.argmax(logits_cal, axis=1)
    scaler = TemperatureScaler()
    scaler.fit(logits_cal, y_cal, lr=0.05, max_iter=15)
    probs_cal = F.softmax(Tensor(logits_cal), axis=-1).data
    conf = SplitConformalClassifier(alpha=0.2)
    conf.calibrate(probs_cal, y_cal)

    logits_te = rng.normal(size=(6, 3))
    y_te = np.argmax(logits_te, axis=1)
    probs_te = F.softmax(Tensor(logits_te), axis=-1).data
    cal_probs_te = F.softmax(scaler(Tensor(logits_te)), axis=-1).data
    conf_df = conformal_audit_to_dataframe(
        probs_te, y_te, conf, calibrated_probs=cal_probs_te, pandas_module=pd_mod
    )
    preds_df = predictions_to_dataframe(
        logits_te, targets=y_te, conformal=conf, scaler=scaler,
        class_names=("baixo", "medio", "alto"), pandas_module=pd_mod,
    )

    bo = BayesianOptimizer(
        {"lr": ("log", 1e-3, 1e-1), "wd": (0.0, 0.1)},
        mode="min", n_initial=3, n_candidates=24, seed=0,
    )
    bo_res = bo.optimize(lambda p: (np.log10(p["lr"]) + 2.0) ** 2 + p["wd"], n_trials=6)
    bo_df = bayes_opt_to_dataframe(bo_res, mode="min", pandas_module=pd_mod)
    assert len(rl_df) == 10 and len(conf_df) == 6 and len(preds_df) == 6 and len(bo_df) == 6
    print(
        f"[g] Quant={float(q_df['compression_ratio'].to_numpy()[0]):.2f}x | "
        f"RL={len(rl_df)} passos | Conforme={len(conf_df)} amostras | "
        f"BayesOpt best={bo_res['best_score']:.4f}"
    )

    # (h) Traducao estendida PyTorch, exportacao politica RL e trilha da TriadSession
    swiglu = SwiGLU(d_model=8, hidden=16, rng=np.random.default_rng(11))
    x_sw = rng.standard_normal((2, 4, 8))
    th_pnet = convert_extended_module_to_torch(pointnet, torch_module=th_mod)
    th_pnet_out = th_pnet(to_torch_tensor(pc["points"], torch_module=th_mod)).detach().cpu().numpy()
    pnet_diff = float(np.max(np.abs(pn_logits.data - th_pnet_out)))
    th_policy = export_rl_policy_to_torch(ppo, torch_module=th_mod)
    obs_test = rng.standard_normal((2, 4))
    mt_pol_out = ppo.actor(Tensor(obs_test)).data
    th_pol_out = th_policy(to_torch_tensor(obs_test, torch_module=th_mod)).detach().cpu().numpy()
    pol_diff = float(np.max(np.abs(mt_pol_out - th_pol_out)))
    assert pnet_diff < 1e-10 and pol_diff < 1e-10

    sw_parity = session.audit_parity(swiglu, [x_sw])
    dlin_bench = session.benchmark(dlinear, [x_ts], repeats=4)
    summary_df = session.summary_dataframe()
    assert sw_parity["passed"] and dlin_bench["max_output_diff"] < 1e-10 and len(summary_df) >= 4
    print(
        f"[h] Extended->Torch (PointNet/SwiGLU/DLinear) parity={sw_parity['passed']} | "
        f"RL policy diff={pol_diff:.2e} | TriadSession eventos={len(summary_df)}"
    )


if __name__ == "__main__":
    main()
