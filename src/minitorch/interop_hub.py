"""Hub unificado da tríade NumPy ↔ Pandas ↔ PyTorch e tradutor estendido de arquiteturas.

Orquestra sondagem de capacidades do ecossistema, tradução de arquiteturas avançadas
do MiniTorch (recorrentes, atenção, visão 2D, séries temporais, redes geométricas,
LLMs e políticas de RL) para módulos executáveis em PyTorch, análise tabular rica de
predições calibradas/conformes em Pandas e sessões integradas (:class:`TriadSession`)
sem importar ``pandas`` ou ``torch`` no carregamento do módulo.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import importlib.util
import math
import platform
import sys
import time
import weakref
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from minitorch.interop_pandas import (
    DataFrameDataset,
    DataFramePreprocessor,
    split_dataframe,
)
from minitorch.interop_torch import (
    convert_module_to_torch,
    to_torch_tensor,
    verify_module_parity,
)
from minitorch.models import GPT, MLP, LMBlock, TransformerLM
from minitorch.nn.attention_vision import (
    CBAM2d,
    ChannelAttention2d,
    ConvNeXtBlock,
    ConvNeXtTiny,
    FeaturePyramidNeck,
    SpatialAttention2d,
    SqueezeExcitation2d,
)
from minitorch.nn.container import ModuleDict, ModuleList, Sequential
from minitorch.nn.geometric import DeepSets, PointNetClassifier, TNet
from minitorch.nn.llm import GroupedQueryAttention, RotaryEmbedding, SwiGLU
from minitorch.nn.module import Module
from minitorch.nn.normalization import RMSNorm
from minitorch.nn.rnn import GRU, LSTM, RNN
from minitorch.nn.ssm_moe import LayerScale
from minitorch.nn.transformer import (
    MultiheadAttention,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from minitorch.nn.vision import StochasticDepth
from minitorch.rl.agents import A2C, DQN, REINFORCE
from minitorch.rl.ppo import PPO
from minitorch.tensor import Tensor, no_grad
from minitorch.timeseries import DLinear, MovingAvgDecomposition, NLinear, RevIN

__all__ = [
    "ecosystem_capabilities",
    "predictions_to_dataframe",
    "convert_extended_module_to_torch",
    "export_rl_policy_to_torch",
    "TriadSession",
]

_ECOSYSTEM_PACKAGES: Tuple[str, ...] = (
    "numpy",
    "pandas",
    "torch",
    "tokenizers",
    "gymnasium",
)

_SUPPORTED_DOMAINS: Tuple[str, ...] = (
    "numpy_core",
    "pandas_tabular",
    "pandas_timeseries",
    "pandas_analytics",
    "torch_tensors",
    "torch_standard_nn",
    "torch_rnn",
    "torch_attention_llm",
    "torch_vision",
    "torch_timeseries",
    "torch_geometric",
    "torch_rl_policy",
    "torch_parity_audit",
)

_WRAPPER_CACHE: "weakref.WeakKeyDictionary[Any, Dict[str, type]]" = (
    weakref.WeakKeyDictionary()
)


# ============================================================ utilitários internos


def _require_pandas(backend: Any = None) -> Any:
    """Importa ``pandas`` sob demanda ou devolve um módulo compatível injetado."""
    if backend is not None:
        return backend
    try:
        return importlib.import_module("pandas")
    except ImportError as exc:
        raise ImportError(
            "O hub de análise requer 'pandas' instalado "
            '(ex.: pip install "minitorch[pandas]").'
        ) from exc


def _require_torch(backend: Any = None) -> Any:
    """Importa ``torch`` sob demanda ou devolve um módulo compatível injetado."""
    if backend is not None:
        return backend
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "O tradutor PyTorch requer 'torch' instalado "
            '(ex.: pip install "minitorch[torch]").'
        ) from exc


def _probe_package(name: str) -> Tuple[bool, Optional[str]]:
    """Verifica disponibilidade e versão de um pacote sem disparar imports pesados."""
    loaded = sys.modules.get(name)
    if loaded is not None:
        ver = getattr(loaded, "__version__", None)
        if ver is None:
            try:
                ver = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                ver = None
        return True, None if ver is None else str(ver)

    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError, AttributeError):
        spec = None
    if spec is None:
        return False, None

    try:
        ver = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        ver = None
    return True, None if ver is None else str(ver)


def _tensor_to_numpy(value: Any) -> np.ndarray:
    """Converte ``minitorch.Tensor``, ``torch.Tensor`` ou array em ``np.ndarray``."""
    if isinstance(value, Tensor):
        return np.asarray(value.data)
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy())
    return np.asarray(value)


def _is_torch_floating(tensor: Any) -> bool:
    if hasattr(tensor, "is_floating_point"):
        return bool(tensor.is_floating_point())
    return _tensor_to_numpy(tensor).dtype.kind == "f"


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


def _set_training_mode(th_mod: Any, training: bool) -> None:
    if hasattr(th_mod, "train"):
        th_mod.train(bool(training))
    else:
        th_mod.training = bool(training)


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
            arr = _tensor_to_numpy(param)
            if arr.dtype.kind == "f":
                return arr.dtype
    if hasattr(th_mod, "buffers"):
        for buf in th_mod.buffers():
            if buf is not None:
                arr = _tensor_to_numpy(buf)
                if arr.dtype.kind == "f":
                    return arr.dtype
    return None


def _normalize_inputs(inputs: Any) -> List[np.ndarray]:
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
        arr = _tensor_to_numpy(item)
        if arr.dtype.kind not in "fiub":
            arr = arr.astype(np.float64)
        arrays.append(np.array(arr, copy=True))
    return arrays


def _extract_primary(output: Any) -> Any:
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    return output


def _sync_device(torch: Any, device: str) -> None:
    if device.startswith("cuda"):
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and hasattr(cuda, "synchronize"):
            cuda.synchronize()
    elif device.startswith("mps"):
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "synchronize"):
            mps.synchronize()


# =============================================== shims funcionais para wrappers PyTorch


def _th_functional(torch: Any) -> Any:
    return getattr(getattr(torch, "nn", None), "functional", None)


def _th_sigmoid(torch: Any, x: Any) -> Any:
    fn = getattr(_th_functional(torch), "sigmoid", None)
    if callable(fn):
        return fn(x)
    if hasattr(x, "sigmoid"):
        return x.sigmoid()
    return torch.nn.Sigmoid()(x)


def _th_relu(torch: Any, x: Any) -> Any:
    fn = getattr(_th_functional(torch), "relu", None)
    if callable(fn):
        return fn(x)
    if hasattr(x, "relu"):
        return x.relu()
    return torch.nn.ReLU()(x)


def _th_silu(torch: Any, x: Any) -> Any:
    fn = getattr(_th_functional(torch), "silu", None)
    if callable(fn):
        return fn(x)
    return x * _th_sigmoid(torch, x)


def _th_gelu(torch: Any, x: Any) -> Any:
    fn = getattr(_th_functional(torch), "gelu", None)
    if callable(fn):
        return fn(x)
    return torch.nn.GELU()(x)


def _th_softmax(torch: Any, x: Any, dim: int = -1) -> Any:
    fn = getattr(_th_functional(torch), "softmax", None)
    if callable(fn):
        return fn(x, dim=dim)
    return torch.nn.Softmax(dim=dim)(x)


def _th_avg_pool1d(torch: Any, x: Any, kernel_size: int, stride: int = 1) -> Any:
    fn = getattr(_th_functional(torch), "avg_pool1d", None)
    if callable(fn):
        return fn(x, kernel_size=kernel_size, stride=stride)
    return torch.nn.AvgPool1d(kernel_size, stride=stride)(x)


def _th_interpolate(torch: Any, x: Any, size: Tuple[int, int]) -> Any:
    fn = getattr(_th_functional(torch), "interpolate", None)
    if callable(fn):
        return fn(x, size=size, mode="bilinear", align_corners=False)
    raise NotImplementedError(
        "torch.nn.functional.interpolate é necessário para FeaturePyramidNeck."
    )


def _th_max(x: Any, dim: Union[int, Tuple[int, ...]], keepdim: bool = False) -> Any:
    if hasattr(x, "amax"):
        return x.amax(dim=dim, keepdim=keepdim)
    if isinstance(dim, tuple):
        out = x
        ndim = len(x.shape)
        norm_dims = sorted({d % ndim for d in dim}, reverse=True)
        for d in norm_dims:
            res = out.max(dim=d, keepdim=keepdim)
            out = res[0] if isinstance(res, tuple) else res
        return out
    res = x.max(dim=dim, keepdim=keepdim)
    return res[0] if isinstance(res, tuple) else res


def _th_arange_int(torch: Any, length: int, *, device: Any = None) -> Any:
    arr = np.arange(length, dtype=np.int64)
    dev_str = None if device is None else str(device)
    return to_torch_tensor(arr, device=dev_str, requires_grad=False, torch_module=torch)


def _th_causal_mask(
    torch: Any, q_len: int, k_len: int, *, dtype: Any, device: Any = None
) -> Any:
    mask_np = np.triu(np.full((q_len, k_len), -np.inf, dtype=np.float64), k=1)
    dev_str = None if device is None else str(device)
    t = to_torch_tensor(
        mask_np, device=dev_str, requires_grad=False, torch_module=torch
    )
    if dtype is not None and hasattr(t, "to"):
        t = t.to(dtype=dtype)
    return t


# ============================================================ 1. ecosystem_capabilities


def ecosystem_capabilities() -> Dict[str, Any]:
    """Sonda pacotes opcionais e aceleradores disponíveis no ecossistema MiniTorch.

    Verifica ``numpy``, ``pandas``, ``torch``, ``tokenizers`` e ``gymnasium``
    via ``importlib.util.find_spec`` e ``importlib.metadata.version`` sem
    importar bibliotecas pesadas quando ausentes, reportando também suporte
    CUDA/MPS do PyTorch e a lista de domínios de ponte suportados.
    """
    packages: Dict[str, Dict[str, Any]] = {}
    versions: Dict[str, Optional[str]] = {}
    available: Dict[str, bool] = {}

    for pkg in _ECOSYSTEM_PACKAGES:
        is_avail, ver = _probe_package(pkg)
        packages[pkg] = {"available": is_avail, "version": ver}
        versions[pkg] = ver
        available[pkg] = is_avail

    torch_cuda_available = False
    torch_mps_available = False
    if available["torch"]:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            try:
                torch_mod = importlib.import_module("torch")
            except Exception:
                torch_mod = None
        if torch_mod is not None:
            cuda = getattr(torch_mod, "cuda", None)
            if cuda is not None and callable(getattr(cuda, "is_available", None)):
                try:
                    torch_cuda_available = bool(cuda.is_available())
                except Exception:
                    torch_cuda_available = False
            backends = getattr(torch_mod, "backends", None)
            mps = getattr(backends, "mps", None) if backends is not None else None
            if mps is not None and callable(getattr(mps, "is_available", None)):
                try:
                    torch_mps_available = bool(mps.is_available())
                except Exception:
                    torch_mps_available = False

    mt_mod = sys.modules.get("minitorch")
    mt_version = getattr(mt_mod, "__version__", None)
    return {
        "python_version": platform.python_version(),
        "minitorch_version": None if mt_version is None else str(mt_version),
        "packages": packages,
        "versions": versions,
        "available": available,
        "torch_cuda_available": bool(torch_cuda_available),
        "torch_mps_available": bool(torch_mps_available),
        "supported_domains": list(_SUPPORTED_DOMAINS),
    }


# ======================================================== 2. predictions_to_dataframe


def _softmax_2d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _looks_like_probabilities(arr: np.ndarray) -> bool:
    if arr.shape[1] < 2:
        return False
    return bool(
        np.all(arr >= -1e-7)
        and np.all(arr <= 1.0 + 1e-7)
        and np.allclose(np.sum(arr, axis=1), 1.0, atol=1e-5)
    )


def predictions_to_dataframe(
    logits_or_probs: Any,
    *,
    targets: Optional[Any] = None,
    conformal: Optional[Any] = None,
    scaler: Optional[Any] = None,
    class_names: Optional[Sequence[str]] = None,
    pandas_module: Any = None,
) -> Any:
    """Converte logits ou probabilidades em um ``DataFrame`` analítico completo.

    Aplica calibração opcional via ``scaler`` (ex.: ``TemperatureScaler``),
    calcula probabilidades softmax, ``pred_class``, ``pred_label``,
    ``confidence``, ``predictive_entropy``, métricas supervisionadas opcionais
    (``y_true``, ``correct``) e incerteza conforme via ``conformal``
    (``set_size`` e ``covered``).
    """
    pd = _require_pandas(pandas_module)
    raw = np.asarray(_tensor_to_numpy(logits_or_probs), dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] < 1 or raw.shape[1] < 1:
        raise ValueError(
            "logits_or_probs deve ser uma matriz 2D não vazia (N, K); "
            f"recebeu shape={raw.shape}"
        )
    if not np.isfinite(raw).all():
        raise ValueError("logits_or_probs deve conter apenas valores finitos")

    n_samples, n_classes = raw.shape
    if class_names is not None and len(class_names) != n_classes:
        raise ValueError(
            f"class_names deve ter comprimento {n_classes}; recebeu {len(class_names)}"
        )

    if scaler is not None:
        with no_grad():
            scaled = scaler(Tensor(raw.copy(), requires_grad=False, dtype=np.float64))
        scaled_arr = np.asarray(_tensor_to_numpy(scaled), dtype=np.float64)
        if scaled_arr.shape != raw.shape or not np.isfinite(scaled_arr).all():
            raise ValueError("scaler retornou logits inválidos ou não finitos")
        probs = _softmax_2d(scaled_arr)
    elif _looks_like_probabilities(raw):
        clipped = np.clip(raw, 0.0, 1.0)
        probs = clipped / np.sum(clipped, axis=1, keepdims=True)
    else:
        probs = _softmax_2d(raw)

    pred_idx = np.argmax(probs, axis=1).astype(np.int64)
    pred_class = [int(c) for c in pred_idx.tolist()]
    if class_names is not None:
        labels = [str(name) for name in class_names]
        pred_label = [labels[c] for c in pred_class]
    else:
        labels = [str(c) for c in range(n_classes)]
        pred_label = [str(c) for c in pred_class]

    confidence = [float(v) for v in np.max(probs, axis=1).tolist()]
    safe_p = np.clip(probs, 1e-12, 1.0)
    entropy_arr = np.maximum(-np.sum(probs * np.log(safe_p), axis=1), 0.0)
    predictive_entropy = [float(v) for v in entropy_arr.tolist()]

    data: Dict[str, Any] = {
        "pred_class": pred_class,
        "pred_label": pred_label,
        "confidence": confidence,
        "predictive_entropy": predictive_entropy,
    }
    for c_idx, label in enumerate(labels):
        data[f"prob_{label}"] = [float(v) for v in probs[:, c_idx].tolist()]

    y_arr: Optional[np.ndarray] = None
    if targets is not None:
        y_arr = np.asarray(_tensor_to_numpy(targets), dtype=np.int64).reshape(-1)
        if y_arr.shape[0] != n_samples:
            raise ValueError(
                f"targets deve ter {n_samples} elementos; recebeu {y_arr.shape[0]}"
            )
        if np.any(y_arr < 0) or np.any(y_arr >= n_classes):
            raise ValueError(
                f"targets contém índices fora de [0, {n_classes - 1}]"
            )
        y_list = [int(v) for v in y_arr.tolist()]
        data["y_true"] = y_list
        data["correct"] = [bool(p == t) for p, t in zip(pred_class, y_list)]

    if conformal is not None:
        pred_sets = np.asarray(conformal.predict_sets(probs), dtype=bool)
        if pred_sets.shape != (n_samples, n_classes):
            raise ValueError(
                f"conformal.predict_sets retornou shape {pred_sets.shape}; "
                f"esperado {(n_samples, n_classes)}"
            )
        data["set_size"] = [int(v) for v in np.sum(pred_sets, axis=1).tolist()]
        if y_arr is not None:
            data["covered"] = [
                bool(pred_sets[i, int(y_arr[i])]) for i in range(n_samples)
            ]

    return pd.DataFrame(data)


# ===================================== 3. tradutores estendidos MiniTorch -> PyTorch


def _build_wrapper_classes(torch: Any) -> Dict[str, type]:
    """Constrói e armazena em cache subclasses dinâmicas de ``torch.nn.Module``."""
    base_cls = torch.nn.Module
    cached = _WRAPPER_CACHE.get(base_cls)
    if cached is not None:
        return cached

    class _TorchRMSNorm(base_cls):  # type: ignore[valid-type, misc]
        def __init__(
            self,
            normalized_shape: Tuple[int, ...],
            eps: float,
            elementwise_affine: bool,
        ) -> None:
            super().__init__()
            self.normalized_shape = tuple(normalized_shape)
            self.eps = float(eps)
            self.elementwise_affine = bool(elementwise_affine)
            self.weight: Any = None

        def forward(self, x: Any) -> Any:
            ndim = len(x.shape)
            dims = tuple(range(ndim - len(self.normalized_shape), ndim))
            rms = (x * x).mean(dim=dims, keepdim=True) + self.eps
            out = x / rms.sqrt()
            return out * self.weight if self.weight is not None else out

    class _TorchSwiGLU(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, w1: Any, w3: Any, w2: Any, d_model: int, hidden: int) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.hidden = int(hidden)
            self.w1 = w1
            self.w3 = w3
            self.w2 = w2

        def forward(self, x: Any) -> Any:
            return self.w2(_th_silu(torch, self.w1(x)) * self.w3(x))

    class _TorchLayerScale(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.dim = int(dim)
            self.gamma: Any = None

        def forward(self, x: Any) -> Any:
            return x * self.gamma

    class _TorchStochasticDepth(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, p: float) -> None:
            super().__init__()
            self.p = float(p)

        def forward(self, x: Any) -> Any:
            if not self.training or self.p == 0.0:
                return x
            keep_prob = 1.0 - self.p
            shape = (x.shape[0],) + (1,) * (len(x.shape) - 1)
            mask = (
                torch.rand(shape, dtype=x.dtype, device=getattr(x, "device", None))
                < keep_prob
            ).to(x.dtype)
            return x * (mask / keep_prob)

    class _TorchSqueezeExcitation2d(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, fc1: Any, fc2: Any) -> None:
            super().__init__()
            self.fc1 = fc1
            self.fc2 = fc2

        def forward(self, x: Any) -> Any:
            s = x.mean(dim=(2, 3))
            gate = _th_sigmoid(
                torch, self.fc2(_th_silu(torch, self.fc1(s)))
            ).unsqueeze(-1).unsqueeze(-1)
            return x * gate

    class _TorchChannelAttention2d(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, fc1: Any, fc2: Any) -> None:
            super().__init__()
            self.fc1 = fc1
            self.fc2 = fc2

        def forward(self, x: Any) -> Any:
            avg_out = self.fc2(_th_relu(torch, self.fc1(x.mean(dim=(2, 3)))))
            max_out = self.fc2(_th_relu(torch, self.fc1(_th_max(x, dim=(2, 3)))))
            gate = _th_sigmoid(torch, avg_out + max_out).unsqueeze(-1).unsqueeze(-1)
            return x * gate

    class _TorchSpatialAttention2d(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, conv: Any) -> None:
            super().__init__()
            self.conv = conv

        def forward(self, x: Any) -> Any:
            avg_map = x.mean(dim=1, keepdim=True)
            max_map = _th_max(x, dim=1, keepdim=True)
            gate = _th_sigmoid(torch, self.conv(torch.cat([avg_map, max_map], dim=1)))
            return x * gate

    class _TorchCBAM2d(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, channel: Any, spatial: Any) -> None:
            super().__init__()
            self.channel = channel
            self.spatial = spatial

        def forward(self, x: Any) -> Any:
            return self.spatial(self.channel(x))

    class _TorchConvNeXtBlock(base_cls):  # type: ignore[valid-type, misc]
        def __init__(
            self,
            dwconv: Any,
            norm: Any,
            pwconv1: Any,
            pwconv2: Any,
            drop_path: Any = None,
        ) -> None:
            super().__init__()
            self.dwconv = dwconv
            self.norm = norm
            self.pwconv1 = pwconv1
            self.pwconv2 = pwconv2
            self.gamma: Any = None
            self.drop_path = drop_path

        def forward(self, x: Any) -> Any:
            h = self.dwconv(x).permute(0, 2, 3, 1)
            h = self.pwconv2(_th_gelu(torch, self.pwconv1(self.norm(h))))
            if self.gamma is not None:
                h = h * self.gamma
            h = h.permute(0, 3, 1, 2)
            if self.drop_path is not None:
                h = self.drop_path(h)
            return x + h

    class _TorchConvNeXtTiny(base_cls):  # type: ignore[valid-type, misc]
        def __init__(
            self,
            stem_conv: Any,
            stem_norm: Any,
            downsamples: Any,
            stages: Any,
            head_norm: Any,
            head: Any,
        ) -> None:
            super().__init__()
            self.stem_conv = stem_conv
            self.stem_norm = stem_norm
            self.downsamples = downsamples
            self.stages = stages
            self.head_norm = head_norm
            self.head = head

        def extract_stages(self, x: Any) -> List[Any]:
            h = self.stem_conv(x)
            h = self.stem_norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            outputs: List[Any] = []
            for idx, stage in enumerate(self.stages):
                if idx > 0:
                    ln, conv = self.downsamples[idx - 1]
                    h = conv(ln(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
                h = stage(h)
                outputs.append(h)
            return outputs

        def forward(self, x: Any) -> Any:
            last = self.extract_stages(x)[-1]
            pooled = last.mean(dim=(2, 3))
            return self.head(self.head_norm(pooled))

    class _TorchFeaturePyramidNeck(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, laterals: Any, smooths: Any) -> None:
            super().__init__()
            self.laterals = laterals
            self.smooths = smooths

        def forward(self, features: Sequence[Any]) -> List[Any]:
            lats = [lat(f) for lat, f in zip(self.laterals, features)]
            for i in range(len(lats) - 2, -1, -1):
                target_hw = (int(lats[i].shape[2]), int(lats[i].shape[3]))
                up = _th_interpolate(torch, lats[i + 1], size=target_hw)
                lats[i] = lats[i] + up
            return [smooth(f) for smooth, f in zip(self.smooths, lats)]

    class _TorchRevIN(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, num_features: int, eps: float, affine: bool) -> None:
            super().__init__()
            self.num_features = int(num_features)
            self.eps = float(eps)
            self.affine = bool(affine)
            self.affine_weight: Any = None
            self.affine_bias: Any = None
            self._last_mean: Any = None
            self._last_stdev: Any = None

        def forward(
            self, x: Any, mode: str = "norm", stats: Optional[Tuple[Any, Any]] = None
        ) -> Any:
            if mode == "norm":
                mean = x.mean(dim=1, keepdim=True)
                centered = x - mean
                var = (centered * centered).mean(dim=1, keepdim=True)
                stdev = (var + self.eps).sqrt()
                self._last_mean = mean
                self._last_stdev = stdev
                y = centered / stdev
                if self.affine:
                    y = y * self.affine_weight + self.affine_bias
                return y
            if mode == "denorm":
                if stats is not None:
                    mean, stdev = stats
                else:
                    if self._last_mean is None or self._last_stdev is None:
                        raise RuntimeError(
                            "chame mode='norm' antes de mode='denorm' ou informe stats"
                        )
                    mean, stdev = self._last_mean, self._last_stdev
                y = x
                if self.affine:
                    w = self.affine_weight
                    safe_w = w + (w == 0).to(w.dtype) * self.eps
                    y = (y - self.affine_bias) / safe_w
                return y * stdev + mean
            raise ValueError(f"mode inválido: {mode!r}; use 'norm' ou 'denorm'")

    class _TorchMovingAvgDecomposition(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, kernel_size: int) -> None:
            super().__init__()
            self.kernel_size = int(kernel_size)

        def forward(self, x: Any) -> Tuple[Any, Any]:
            if self.kernel_size == 1:
                return x - x, x
            pad = self.kernel_size // 2
            front = x[:, :1, :].expand(x.shape[0], pad, x.shape[2])
            back = x[:, -1:, :].expand(x.shape[0], pad, x.shape[2])
            padded = torch.cat([front, x, back], dim=1)
            trend = _th_avg_pool1d(
                torch, padded.permute(0, 2, 1), self.kernel_size, stride=1
            ).permute(0, 2, 1)
            return x - trend, trend

    class _TorchNLinear(base_cls):  # type: ignore[valid-type, misc]
        def __init__(
            self,
            seq_len: int,
            pred_len: int,
            channels: int,
            individual: bool,
            linear: Any = None,
            linears: Any = None,
        ) -> None:
            super().__init__()
            self.seq_len = int(seq_len)
            self.pred_len = int(pred_len)
            self.channels = int(channels)
            self.individual = bool(individual)
            self.linear = linear
            self.linears = linears

        def forward(self, x: Any) -> Any:
            seq_last = x[:, -1:, :]
            shifted = x - seq_last
            if self.individual:
                parts = [
                    self.linears[c](shifted[:, :, c]).unsqueeze(-1)
                    for c in range(self.channels)
                ]
                out = torch.cat(parts, dim=-1)
            else:
                out = self.linear(shifted.permute(0, 2, 1)).permute(0, 2, 1)
            return out + seq_last

    class _TorchDLinear(base_cls):  # type: ignore[valid-type, misc]
        def __init__(
            self,
            seq_len: int,
            pred_len: int,
            channels: int,
            individual: bool,
            decomposition: Any,
            seasonal_linear: Any = None,
            trend_linear: Any = None,
            seasonal_linears: Any = None,
            trend_linears: Any = None,
        ) -> None:
            super().__init__()
            self.seq_len = int(seq_len)
            self.pred_len = int(pred_len)
            self.channels = int(channels)
            self.individual = bool(individual)
            self.decomposition = decomposition
            self.seasonal_linear = seasonal_linear
            self.trend_linear = trend_linear
            self.seasonal_linears = seasonal_linears
            self.trend_linears = trend_linears

        def forward(self, x: Any) -> Any:
            seasonal, trend = self.decomposition(x)
            if self.individual:
                s_parts = [
                    self.seasonal_linears[c](seasonal[:, :, c]).unsqueeze(-1)
                    for c in range(self.channels)
                ]
                t_parts = [
                    self.trend_linears[c](trend[:, :, c]).unsqueeze(-1)
                    for c in range(self.channels)
                ]
                return torch.cat(s_parts, dim=-1) + torch.cat(t_parts, dim=-1)
            s_out = self.seasonal_linear(seasonal.permute(0, 2, 1)).permute(0, 2, 1)
            t_out = self.trend_linear(trend.permute(0, 2, 1)).permute(0, 2, 1)
            return s_out + t_out

    class _TorchDeepSets(base_cls):  # type: ignore[valid-type, misc]
        def __init__(
            self, pool: str, phi1: Any, phi2: Any, rho1: Any, rho2: Any
        ) -> None:
            super().__init__()
            self.pool = str(pool)
            self.phi1 = phi1
            self.phi2 = phi2
            self.rho1 = rho1
            self.rho2 = rho2

        def forward(self, x: Any, mask: Any = None) -> Any:
            h = _th_silu(torch, self.phi2(_th_silu(torch, self.phi1(x))))
            if mask is not None:
                if not hasattr(mask, "to"):
                    dev = getattr(x, "device", None)
                    mask = to_torch_tensor(
                        np.asarray(mask),
                        device=None if dev is None else str(dev),
                        requires_grad=False,
                        torch_module=torch,
                    )
                m = mask.to(dtype=x.dtype).unsqueeze(-1)
                if self.pool == "sum":
                    pooled = (h * m).sum(dim=1)
                elif self.pool == "mean":
                    denom = m.sum(dim=1).clamp(min=1.0)
                    pooled = (h * m).sum(dim=1) / denom
                else:
                    neg = (1.0 - m) * (-1e9)
                    pooled = _th_max(h + neg, dim=1)
            else:
                if self.pool == "sum":
                    pooled = h.sum(dim=1)
                elif self.pool == "mean":
                    pooled = h.mean(dim=1)
                else:
                    pooled = _th_max(h, dim=1)
            return self.rho2(_th_silu(torch, self.rho1(pooled)))

    class _TorchTNet(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, k: int, fc1: Any, fc2: Any, fc3: Any) -> None:
            super().__init__()
            self.k = int(k)
            self.fc1 = fc1
            self.fc2 = fc2
            self.fc3 = fc3

        def forward(self, points: Any) -> Any:
            h = _th_relu(torch, self.fc2(_th_relu(torch, self.fc1(points))))
            global_feat = _th_max(h, dim=1)
            delta = self.fc3(global_feat).reshape(points.shape[0], self.k, self.k)
            return delta + self.eye_k.to(dtype=points.dtype).unsqueeze(0)

    class _TorchPointNetClassifier(base_cls):  # type: ignore[valid-type, misc]
        def __init__(
            self,
            tnet: Any,
            mlp1: Any,
            mlp2: Any,
            head1: Any,
            drop: Any,
            head2: Any,
        ) -> None:
            super().__init__()
            self.tnet = tnet
            self.mlp1 = mlp1
            self.mlp2 = mlp2
            self.head1 = head1
            self.drop = drop
            self.head2 = head2

        def forward(self, points: Any, return_transform: bool = False) -> Any:
            trans = self.tnet(points) if self.tnet is not None else None
            x = (points @ trans) if trans is not None else points
            h = _th_relu(torch, self.mlp2(_th_relu(torch, self.mlp1(x))))
            pooled = _th_max(h, dim=1)
            logits = self.head2(self.drop(_th_relu(torch, self.head1(pooled))))
            return (logits, trans) if return_transform else logits

    class _TorchRotaryEmbedding(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, dim: int, base: float) -> None:
            super().__init__()
            self.dim = int(dim)
            self.base = float(base)

        def forward(self, x: Any, offset: int = 0) -> Any:
            length = int(x.shape[-2])
            half = self.dim // 2
            dev = getattr(x, "device", None)
            pos_np = np.arange(offset, offset + length, dtype=np.float64)
            pos = to_torch_tensor(
                pos_np,
                device=None if dev is None else str(dev),
                requires_grad=False,
                torch_module=torch,
            ).to(dtype=x.dtype)
            inv_f = self.inv_freq.to(dtype=x.dtype)
            freqs = pos.unsqueeze(1) * inv_f.unsqueeze(0)
            emb = torch.cat([freqs, freqs], dim=1)
            rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
            return x * emb.cos() + rotated * emb.sin()

    class _TorchGroupedQueryAttention(base_cls):  # type: ignore[valid-type, misc]
        def __init__(
            self,
            d_model: int,
            n_heads: int,
            n_kv_heads: int,
            q_proj: Any,
            k_proj: Any,
            v_proj: Any,
            o_proj: Any,
            rotary: Any,
            attn_dropout: Any,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.n_heads = int(n_heads)
            self.n_kv_heads = int(n_kv_heads)
            self.head_dim = self.d_model // self.n_heads
            self.q_proj = q_proj
            self.k_proj = k_proj
            self.v_proj = v_proj
            self.o_proj = o_proj
            self.rotary = rotary
            self.attn_dropout = attn_dropout

        def forward(self, x: Any, is_causal: bool = True) -> Any:
            n, t, _ = x.shape
            q = (
                self.q_proj(x)
                .reshape(n, t, self.n_heads, self.head_dim)
                .permute(0, 2, 1, 3)
            )
            k = (
                self.k_proj(x)
                .reshape(n, t, self.n_kv_heads, self.head_dim)
                .permute(0, 2, 1, 3)
            )
            v = (
                self.v_proj(x)
                .reshape(n, t, self.n_kv_heads, self.head_dim)
                .permute(0, 2, 1, 3)
            )
            if self.rotary is not None:
                q = self.rotary(q, 0)
                k = self.rotary(k, 0)
            rep = self.n_heads // self.n_kv_heads
            if rep > 1:
                s = int(k.shape[2])
                k = (
                    k.unsqueeze(2)
                    .expand(n, self.n_kv_heads, rep, s, self.head_dim)
                    .reshape(n, self.n_heads, s, self.head_dim)
                )
                v = (
                    v.unsqueeze(2)
                    .expand(n, self.n_kv_heads, rep, s, self.head_dim)
                    .reshape(n, self.n_heads, s, self.head_dim)
                )
            scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            if is_causal:
                mask = _th_causal_mask(
                    torch,
                    int(t),
                    int(k.shape[2]),
                    dtype=x.dtype,
                    device=getattr(x, "device", None),
                )
                scores = scores + mask
            attn = self.attn_dropout(_th_softmax(torch, scores, dim=-1))
            out = (attn @ v).permute(0, 2, 1, 3).reshape(n, t, self.d_model)
            return self.o_proj(out)

    class _TorchLMBlock(base_cls):  # type: ignore[valid-type, misc]
        def __init__(
            self,
            attn_norm: Any,
            attn: Any,
            mlp_norm: Any,
            mlp: Any,
            drop: Any,
        ) -> None:
            super().__init__()
            self.attn_norm = attn_norm
            self.attn = attn
            self.mlp_norm = mlp_norm
            self.mlp = mlp
            self.drop = drop

        def forward(self, x: Any) -> Any:
            x = x + self.drop(self.attn(self.attn_norm(x)))
            return x + self.drop(self.mlp(self.mlp_norm(x)))

    class _TorchTransformerLM(base_cls):  # type: ignore[valid-type, misc]
        def __init__(
            self,
            vocab_size: int,
            max_seq_len: int,
            tie_weights: bool,
            tok_emb: Any,
            blocks: Any,
            norm: Any,
            head: Any,
        ) -> None:
            super().__init__()
            self.vocab_size = int(vocab_size)
            self.max_seq_len = int(max_seq_len)
            self.tie_weights = bool(tie_weights)
            self.tok_emb = tok_emb
            self.blocks = blocks
            self.norm = norm
            self.head = head

        def forward(self, idx: Any) -> Any:
            x = self.tok_emb(idx)
            for block in self.blocks:
                x = block(x)
            x = self.norm(x)
            if self.tie_weights or self.head is None:
                return x @ self.tok_emb.weight.transpose(0, 1)
            return self.head(x)

    class _TorchTransformerEncoderLayer(base_cls):  # type: ignore[valid-type, misc]
        def __init__(
            self,
            self_attn: Any,
            linear1: Any,
            linear2: Any,
            norm1: Any,
            norm2: Any,
            dropout: Any,
            dropout1: Any,
            dropout2: Any,
            activation: str,
            norm_first: bool,
            batch_first: bool,
        ) -> None:
            super().__init__()
            self.self_attn = self_attn
            self.linear1 = linear1
            self.linear2 = linear2
            self.norm1 = norm1
            self.norm2 = norm2
            self.dropout = dropout
            self.dropout1 = dropout1
            self.dropout2 = dropout2
            self.activation = str(activation)
            self.norm_first = bool(norm_first)
            self.batch_first = bool(batch_first)

        def _sa(self, x: Any, mask: Any, kpm: Any, is_causal: bool) -> Any:
            if is_causal and mask is None:
                seq_len = int(x.shape[1] if self.batch_first else x.shape[0])
                mask = _th_causal_mask(
                    torch,
                    seq_len,
                    seq_len,
                    dtype=x.dtype,
                    device=getattr(x, "device", None),
                )
            out, _ = self.self_attn(
                x, x, x, key_padding_mask=kpm, need_weights=False, attn_mask=mask
            )
            return self.dropout1(out)

        def _ff(self, x: Any) -> Any:
            h = self.linear1(x)
            h = _th_relu(torch, h) if self.activation == "relu" else _th_gelu(torch, h)
            return self.dropout2(self.linear2(self.dropout(h)))

        def forward(
            self,
            src: Any,
            src_mask: Any = None,
            src_key_padding_mask: Any = None,
            is_causal: bool = False,
        ) -> Any:
            x = src
            if self.norm_first:
                x = x + self._sa(self.norm1(x), src_mask, src_key_padding_mask, is_causal)
                x = x + self._ff(self.norm2(x))
            else:
                x = self.norm1(
                    x + self._sa(x, src_mask, src_key_padding_mask, is_causal)
                )
                x = self.norm2(x + self._ff(x))
            return x

    class _TorchTransformerEncoder(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, layers: Any, norm: Any = None) -> None:
            super().__init__()
            self.layers = layers
            self.norm = norm

        def forward(
            self,
            src: Any,
            mask: Any = None,
            src_key_padding_mask: Any = None,
            is_causal: bool = False,
        ) -> Any:
            x = src
            for layer in self.layers:
                x = layer(x, mask, src_key_padding_mask, is_causal)
            return self.norm(x) if self.norm is not None else x

    class _TorchGPT(base_cls):  # type: ignore[valid-type, misc]
        def __init__(
            self,
            vocab_size: int,
            block_size: int,
            tok_emb: Any,
            pos_emb: Any,
            blocks: Any,
            ln_f: Any,
            head: Any,
        ) -> None:
            super().__init__()
            self.vocab_size = int(vocab_size)
            self.block_size = int(block_size)
            self.tok_emb = tok_emb
            self.pos_emb = pos_emb
            self.blocks = blocks
            self.ln_f = ln_f
            self.head = head

        @property
        def norm(self) -> Any:
            return self.ln_f

        def forward(self, idx: Any) -> Any:
            t = int(idx.shape[1])
            pos = _th_arange_int(torch, t, device=getattr(idx, "device", None))
            x = self.tok_emb(idx) + self.pos_emb(pos)
            for block in self.blocks:
                x = block(x, is_causal=True)
            return self.head(self.ln_f(x))

    class _TorchMLP(base_cls):  # type: ignore[valid-type, misc]
        def __init__(self, net: Any) -> None:
            super().__init__()
            self.net = net

        def forward(self, x: Any) -> Any:
            return self.net(x)

    registry: Dict[str, type] = {
        "RMSNorm": _TorchRMSNorm,
        "SwiGLU": _TorchSwiGLU,
        "LayerScale": _TorchLayerScale,
        "StochasticDepth": _TorchStochasticDepth,
        "SqueezeExcitation2d": _TorchSqueezeExcitation2d,
        "ChannelAttention2d": _TorchChannelAttention2d,
        "SpatialAttention2d": _TorchSpatialAttention2d,
        "CBAM2d": _TorchCBAM2d,
        "ConvNeXtBlock": _TorchConvNeXtBlock,
        "ConvNeXtTiny": _TorchConvNeXtTiny,
        "FeaturePyramidNeck": _TorchFeaturePyramidNeck,
        "RevIN": _TorchRevIN,
        "MovingAvgDecomposition": _TorchMovingAvgDecomposition,
        "NLinear": _TorchNLinear,
        "DLinear": _TorchDLinear,
        "DeepSets": _TorchDeepSets,
        "TNet": _TorchTNet,
        "PointNetClassifier": _TorchPointNetClassifier,
        "RotaryEmbedding": _TorchRotaryEmbedding,
        "GroupedQueryAttention": _TorchGroupedQueryAttention,
        "LMBlock": _TorchLMBlock,
        "TransformerLM": _TorchTransformerLM,
        "TransformerEncoderLayer": _TorchTransformerEncoderLayer,
        "TransformerEncoder": _TorchTransformerEncoder,
        "GPT": _TorchGPT,
        "MLP": _TorchMLP,
    }
    try:
        _WRAPPER_CACHE[base_cls] = registry
    except TypeError:
        pass
    return registry


def _convert_rnn_to_torch(
    module: Union[RNN, LSTM, GRU], *, device: Optional[str], torch: Any
) -> Any:
    cls = type(module)
    has_bias = module.cells[0].bias_ih is not None
    kwargs: Dict[str, Any] = {
        "num_layers": module.num_layers,
        "bias": has_bias,
        "batch_first": module.batch_first,
        "dropout": module.dropout if module.num_layers > 1 else 0.0,
        "bidirectional": module.bidirectional,
    }
    if cls is RNN:
        kwargs["nonlinearity"] = getattr(module.cells[0], "nonlinearity", "tanh")
        th_mod = torch.nn.RNN(module.input_size, module.hidden_size, **kwargs)
    elif cls is LSTM:
        th_mod = torch.nn.LSTM(module.input_size, module.hidden_size, **kwargs)
    else:
        th_mod = torch.nn.GRU(module.input_size, module.hidden_size, **kwargs)

    dirs = 2 if module.bidirectional else 1
    for layer in range(module.num_layers):
        for d in range(dirs):
            cell = module.cells[layer * dirs + d]
            suffix = f"l{layer}" if d == 0 else f"l{layer}_reverse"
            _assign_torch_param(
                th_mod,
                f"weight_ih_{suffix}",
                cell.weight_ih.data,
                torch,
                device=device,
                requires_grad=cell.weight_ih.requires_grad,
            )
            _assign_torch_param(
                th_mod,
                f"weight_hh_{suffix}",
                cell.weight_hh.data,
                torch,
                device=device,
                requires_grad=cell.weight_hh.requires_grad,
            )
            if has_bias and cell.bias_ih is not None and cell.bias_hh is not None:
                _assign_torch_param(
                    th_mod,
                    f"bias_ih_{suffix}",
                    cell.bias_ih.data,
                    torch,
                    device=device,
                    requires_grad=cell.bias_ih.requires_grad,
                )
                _assign_torch_param(
                    th_mod,
                    f"bias_hh_{suffix}",
                    cell.bias_hh.data,
                    torch,
                    device=device,
                    requires_grad=cell.bias_hh.requires_grad,
                )
    if hasattr(th_mod, "flatten_parameters"):
        try:
            th_mod.flatten_parameters()
        except Exception:
            pass
    return th_mod


def _convert_mha_to_torch(
    module: MultiheadAttention, *, device: Optional[str], torch: Any
) -> Any:
    has_bias = module.q_proj.bias is not None
    th_mod = torch.nn.MultiheadAttention(
        module.embed_dim,
        module.num_heads,
        dropout=module.dropout,
        bias=has_bias,
        batch_first=module.batch_first,
    )
    in_w = np.concatenate(
        [
            module.q_proj.weight.data,
            module.k_proj.weight.data,
            module.v_proj.weight.data,
        ],
        axis=0,
    )
    in_req = any(
        p.requires_grad
        for p in (module.q_proj.weight, module.k_proj.weight, module.v_proj.weight)
    )
    _assign_torch_param(
        th_mod, "in_proj_weight", in_w, torch, device=device, requires_grad=in_req
    )
    if has_bias:
        in_b = np.concatenate(
            [
                module.q_proj.bias.data,
                module.k_proj.bias.data,
                module.v_proj.bias.data,
            ],
            axis=0,
        )
        in_b_req = any(
            p.requires_grad
            for p in (module.q_proj.bias, module.k_proj.bias, module.v_proj.bias)
        )
        _assign_torch_param(
            th_mod, "in_proj_bias", in_b, torch, device=device, requires_grad=in_b_req
        )
    _assign_torch_param(
        th_mod.out_proj,
        "weight",
        module.out_proj.weight.data,
        torch,
        device=device,
        requires_grad=module.out_proj.weight.requires_grad,
    )
    if has_bias and module.out_proj.bias is not None:
        _assign_torch_param(
            th_mod.out_proj,
            "bias",
            module.out_proj.bias.data,
            torch,
            device=device,
            requires_grad=module.out_proj.bias.requires_grad,
        )
    return th_mod


def _convert_vision_and_ts_to_torch(
    module: Module,
    *,
    device: Optional[str],
    merge_peft: bool,
    torch: Any,
    wrappers: Dict[str, type],
) -> Any:
    cls = type(module)

    def _rec(sub: Module) -> Any:
        return convert_extended_module_to_torch(
            sub, device=device, merge_peft=merge_peft, torch_module=torch
        )

    if cls is StochasticDepth:
        return wrappers["StochasticDepth"](module.p)
    if cls is SqueezeExcitation2d:
        return wrappers["SqueezeExcitation2d"](_rec(module.fc1), _rec(module.fc2))
    if cls is ChannelAttention2d:
        return wrappers["ChannelAttention2d"](_rec(module.fc1), _rec(module.fc2))
    if cls is SpatialAttention2d:
        return wrappers["SpatialAttention2d"](_rec(module.conv))
    if cls is CBAM2d:
        return wrappers["CBAM2d"](_rec(module.channel), _rec(module.spatial))
    if cls is ConvNeXtBlock:
        dp = _rec(module.drop_path) if module.drop_path is not None else None
        th_mod = wrappers["ConvNeXtBlock"](
            _rec(module.dwconv),
            _rec(module.norm),
            _rec(module.pwconv1),
            _rec(module.pwconv2),
            drop_path=dp,
        )
        if module.gamma is not None:
            _assign_torch_param(
                th_mod,
                "gamma",
                module.gamma.data,
                torch,
                device=device,
                requires_grad=module.gamma.requires_grad,
            )
        return th_mod
    if cls is ConvNeXtTiny:
        return wrappers["ConvNeXtTiny"](
            _rec(module.stem_conv),
            _rec(module.stem_norm),
            _rec(module.downsamples),
            _rec(module.stages),
            _rec(module.head_norm),
            _rec(module.head),
        )
    if cls is FeaturePyramidNeck:
        return wrappers["FeaturePyramidNeck"](
            _rec(module.laterals), _rec(module.smooths)
        )
    if cls is RevIN:
        th_mod = wrappers["RevIN"](module.num_features, module.eps, module.affine)
        if module.affine:
            _assign_torch_param(
                th_mod,
                "affine_weight",
                module.affine_weight.data,
                torch,
                device=device,
                requires_grad=module.affine_weight.requires_grad,
            )
            _assign_torch_param(
                th_mod,
                "affine_bias",
                module.affine_bias.data,
                torch,
                device=device,
                requires_grad=module.affine_bias.requires_grad,
            )
        return th_mod
    if cls is MovingAvgDecomposition:
        return wrappers["MovingAvgDecomposition"](module.kernel_size)
    if cls is NLinear:
        return wrappers["NLinear"](
            module.seq_len,
            module.pred_len,
            module.channels,
            module.individual,
            linear=_rec(module.linear) if module.linear is not None else None,
            linears=_rec(module.linears) if module.linears is not None else None,
        )
    if cls is DLinear:
        return wrappers["DLinear"](
            module.seq_len,
            module.pred_len,
            module.channels,
            module.individual,
            _rec(module.decomposition),
            seasonal_linear=(
                _rec(module.seasonal_linear)
                if module.seasonal_linear is not None
                else None
            ),
            trend_linear=(
                _rec(module.trend_linear) if module.trend_linear is not None else None
            ),
            seasonal_linears=(
                _rec(module.seasonal_linears)
                if module.seasonal_linears is not None
                else None
            ),
            trend_linears=(
                _rec(module.trend_linears) if module.trend_linears is not None else None
            ),
        )
    return None


def _convert_geom_and_llm_to_torch(
    module: Module,
    *,
    device: Optional[str],
    merge_peft: bool,
    torch: Any,
    wrappers: Dict[str, type],
) -> Any:
    cls = type(module)

    def _rec(sub: Module) -> Any:
        return convert_extended_module_to_torch(
            sub, device=device, merge_peft=merge_peft, torch_module=torch
        )

    if cls is DeepSets:
        return wrappers["DeepSets"](
            module.pool,
            _rec(module.phi1),
            _rec(module.phi2),
            _rec(module.rho1),
            _rec(module.rho2),
        )
    if cls is TNet:
        th_mod = wrappers["TNet"](
            module.k, _rec(module.fc1), _rec(module.fc2), _rec(module.fc3)
        )
        _assign_torch_buffer(th_mod, "eye_k", module.eye_k, torch, device=device)
        return th_mod
    if cls is PointNetClassifier:
        return wrappers["PointNetClassifier"](
            _rec(module.tnet) if module.tnet is not None else None,
            _rec(module.mlp1),
            _rec(module.mlp2),
            _rec(module.head1),
            _rec(module.drop),
            _rec(module.head2),
        )
    if cls is RotaryEmbedding:
        th_mod = wrappers["RotaryEmbedding"](module.dim, module.base)
        _assign_torch_buffer(th_mod, "inv_freq", module.inv_freq, torch, device=device)
        return th_mod
    if cls is GroupedQueryAttention:
        return wrappers["GroupedQueryAttention"](
            module.d_model,
            module.n_heads,
            module.n_kv_heads,
            _rec(module.q_proj),
            _rec(module.k_proj),
            _rec(module.v_proj),
            _rec(module.o_proj),
            _rec(module.rotary) if module.rotary is not None else None,
            _rec(module.attn_dropout),
        )
    if cls is LMBlock:
        return wrappers["LMBlock"](
            _rec(module.attn_norm),
            _rec(module.attn),
            _rec(module.mlp_norm),
            _rec(module.mlp),
            _rec(module.drop),
        )
    if cls is TransformerLM:
        return wrappers["TransformerLM"](
            module.vocab_size,
            module.max_seq_len,
            module.tie_weights,
            _rec(module.tok_emb),
            _rec(module.blocks),
            _rec(module.norm),
            _rec(module.head) if module.head is not None else None,
        )
    if cls is TransformerEncoderLayer:
        return wrappers["TransformerEncoderLayer"](
            _rec(module.self_attn),
            _rec(module.linear1),
            _rec(module.linear2),
            _rec(module.norm1),
            _rec(module.norm2),
            _rec(module.dropout),
            _rec(module.dropout1),
            _rec(module.dropout2),
            module.activation,
            module.norm_first,
            module.self_attn.batch_first,
        )
    if cls is TransformerEncoder:
        return wrappers["TransformerEncoder"](
            _rec(module.layers),
            _rec(module.norm) if module.norm is not None else None,
        )
    if cls is GPT:
        return wrappers["GPT"](
            module.vocab_size,
            module.block_size,
            _rec(module.tok_emb),
            _rec(module.pos_emb),
            _rec(module.blocks),
            _rec(module.ln_f),
            _rec(module.head),
        )
    if cls is MLP:
        return wrappers["MLP"](_rec(module.net))
    return None


def convert_extended_module_to_torch(
    module: Module,
    *,
    device: Optional[str] = None,
    merge_peft: bool = True,
    torch_module: Any = None,
) -> Any:
    """Converte arquiteturas padrão e avançadas do MiniTorch em ``torch.nn.Module``.

    Estende :func:`minitorch.interop_torch.convert_module_to_torch` com suporte
    nativo para ``RNN``/``LSTM``/``GRU``, ``MultiheadAttention``, ``RMSNorm``,
    ``SwiGLU``, ``LayerScale``, blocos de visão (``SqueezeExcitation2d``,
    ``ChannelAttention2d``, ``SpatialAttention2d``, ``CBAM2d``, ``ConvNeXtBlock``,
    ``ConvNeXtTiny``, ``FeaturePyramidNeck``), séries temporais (``RevIN``,
    ``NLinear``, ``DLinear``), redes geométricas (``DeepSets``,
    ``PointNetClassifier``) e LLMs (``TransformerLM``, ``GPT``).
    """
    if not isinstance(module, Module):
        raise TypeError(
            "convert_extended_module_to_torch espera um minitorch.nn.Module; "
            f"recebeu {type(module).__name__}"
        )
    torch = _require_torch(torch_module)
    cls = type(module)

    # Contêineres recursivos delegam filhos a este tradutor estendido
    if cls is Sequential:
        items = list(module._modules.items())
        converted = [
            (
                name,
                convert_extended_module_to_torch(
                    child, device=device, merge_peft=merge_peft, torch_module=torch
                ),
            )
            for name, child in items
            if child is not None
        ]
        names = [name for name, _ in converted]
        seq_keys = [str(i) for i in range(len(converted))]
        if names == seq_keys:
            th_seq = torch.nn.Sequential(*[child for _, child in converted])
        else:
            th_seq = torch.nn.Sequential(OrderedDict(converted))
        th_seq.training = bool(module.training)
        return th_seq

    if cls is ModuleList:
        th_list = torch.nn.ModuleList(
            [
                convert_extended_module_to_torch(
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
                key: convert_extended_module_to_torch(
                    child, device=device, merge_peft=merge_peft, torch_module=torch
                )
                for key, child in module.items()
            }
        )
        th_dict.training = bool(module.training)
        return th_dict

    th_mod: Any = None
    if cls in (RNN, LSTM, GRU):
        th_mod = _convert_rnn_to_torch(module, device=device, torch=torch)
    elif cls is MultiheadAttention:
        th_mod = _convert_mha_to_torch(module, device=device, torch=torch)
    else:
        wrappers = _build_wrapper_classes(torch)
        if cls is RMSNorm:
            th_mod = wrappers["RMSNorm"](
                module.normalized_shape, module.eps, module.elementwise_affine
            )
            if module.weight is not None:
                _assign_torch_param(
                    th_mod,
                    "weight",
                    module.weight.data,
                    torch,
                    device=device,
                    requires_grad=module.weight.requires_grad,
                )
        elif cls is SwiGLU:
            th_mod = wrappers["SwiGLU"](
                convert_extended_module_to_torch(
                    module.w1, device=device, merge_peft=merge_peft, torch_module=torch
                ),
                convert_extended_module_to_torch(
                    module.w3, device=device, merge_peft=merge_peft, torch_module=torch
                ),
                convert_extended_module_to_torch(
                    module.w2, device=device, merge_peft=merge_peft, torch_module=torch
                ),
                module.d_model,
                module.hidden,
            )
        elif cls is LayerScale:
            th_mod = wrappers["LayerScale"](module.dim)
            _assign_torch_param(
                th_mod,
                "gamma",
                module.gamma.data,
                torch,
                device=device,
                requires_grad=module.gamma.requires_grad,
            )
        if th_mod is None:
            th_mod = _convert_vision_and_ts_to_torch(
                module,
                device=device,
                merge_peft=merge_peft,
                torch=torch,
                wrappers=wrappers,
            )
        if th_mod is None:
            th_mod = _convert_geom_and_llm_to_torch(
                module,
                device=device,
                merge_peft=merge_peft,
                torch=torch,
                wrappers=wrappers,
            )

    if th_mod is None:
        return convert_module_to_torch(
            module, device=device, merge_peft=merge_peft, torch_module=torch
        )

    _set_training_mode(th_mod, bool(module.training))
    return th_mod


def _extract_rl_network(agent_or_module: Any) -> Module:
    """Extrai o ``Module`` de política/ator/Q de um agente de RL ou devolve o módulo."""
    if isinstance(agent_or_module, Module):
        return agent_or_module
    if isinstance(agent_or_module, (PPO, A2C)):
        return agent_or_module.actor
    if isinstance(agent_or_module, REINFORCE):
        return agent_or_module.policy
    if isinstance(agent_or_module, DQN):
        return agent_or_module.q_net
    for attr in ("actor", "policy", "q_net"):
        candidate = getattr(agent_or_module, attr, None)
        if isinstance(candidate, Module):
            return candidate
    raise TypeError(
        "export_rl_policy_to_torch espera PPO, A2C, REINFORCE, DQN ou "
        f"minitorch.nn.Module; recebeu {type(agent_or_module).__name__}"
    )


def export_rl_policy_to_torch(
    agent_or_module: Any,
    *,
    device: Optional[str] = None,
    torch_module: Any = None,
) -> Any:
    """Extrai a rede de política/ator/Q de um agente RL e traduz para PyTorch.

    Suporta ``PPO`` (``.actor``), ``A2C`` (``.actor``), ``REINFORCE``
    (``.policy``), ``DQN`` (``.q_net``) ou qualquer ``minitorch.nn.Module``
    direto, retornando um módulo PyTorch pronto para inferência em modo ``eval()``.
    """
    net = _extract_rl_network(agent_or_module)
    th_mod = convert_extended_module_to_torch(
        net, device=device, merge_peft=True, torch_module=torch_module
    )
    if hasattr(th_mod, "eval"):
        th_mod.eval()
    else:
        th_mod.training = False
    return th_mod


# ============================================================ 4. TriadSession


def _is_discrete_target(df: Any, col: str) -> bool:
    series = df[col]
    raw = series.to_numpy() if hasattr(series, "to_numpy") else series
    arr = np.asarray(raw).reshape(-1)
    if arr.dtype.kind not in "f":
        return True
    finite = arr[np.isfinite(arr)]
    return int(np.unique(finite).size) <= 20


def _verify_extended_parity(
    mt_module: Module,
    th_mod: Any,
    inputs: Any,
    *,
    atol: float,
    rtol: float,
    device: str,
    torch: Any,
) -> Dict[str, Any]:
    """Audita paridade forward/backward para módulos com chaves ou saídas estendidas."""
    arrays = _normalize_inputs(inputs)
    mt_float_dtype = _infer_mt_floating_dtype(mt_module)
    th_float_dtype = _infer_torch_floating_dtype(th_mod)

    mt_module.zero_grad()
    if hasattr(th_mod, "zero_grad"):
        th_mod.zero_grad()

    mt_ins: List[Tensor] = []
    th_ins: List[Any] = []
    req_flags: List[bool] = []
    for arr in arrays:
        is_float = arr.dtype.kind == "f"
        mt_arr = (
            arr.astype(mt_float_dtype)
            if (is_float and mt_float_dtype is not None)
            else arr
        )
        th_arr = (
            arr.astype(th_float_dtype)
            if (is_float and th_float_dtype is not None)
            else arr
        )
        mt_ins.append(Tensor(mt_arr.copy(), requires_grad=is_float, dtype=mt_arr.dtype))
        th_ins.append(
            to_torch_tensor(
                th_arr.copy(),
                device=device,
                requires_grad=is_float,
                torch_module=torch,
            )
        )
        req_flags.append(is_float)

    mt_out = _extract_primary(mt_module(*mt_ins))
    th_out = _extract_primary(th_mod(*th_ins))
    mt_out_arr = np.asarray(_tensor_to_numpy(mt_out), dtype=np.float64)
    th_out_raw = _tensor_to_numpy(th_out)
    th_out_arr = np.asarray(th_out_raw, dtype=np.float64)

    out_diff = float(np.max(np.abs(mt_out_arr - th_out_arr))) if mt_out_arr.size else 0.0
    out_ok = bool(np.allclose(mt_out_arr, th_out_arr, atol=atol, rtol=rtol))

    input_grads_ok = True
    max_input_grad_diffs: List[float] = []
    can_backward = (
        isinstance(mt_out, Tensor)
        and mt_out.data.dtype.kind == "f"
        and hasattr(th_out, "backward")
        and bool(getattr(th_out, "requires_grad", False))
        and any(req_flags)
    )
    if can_backward:
        grad_out = (
            np.ones_like(mt_out_arr, dtype=np.float64)
            if mt_out_arr.size <= 1
            else np.linspace(0.5, 1.5, mt_out_arr.size, dtype=np.float64).reshape(
                mt_out_arr.shape
            )
        )
        mt_out.backward(grad_out.astype(mt_out.data.dtype, copy=False))
        th_grad = to_torch_tensor(
            grad_out.astype(th_out_raw.dtype, copy=False),
            device=device,
            requires_grad=False,
            torch_module=torch,
        )
        th_out.backward(th_grad)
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
                else np.asarray(_tensor_to_numpy(tg_raw), dtype=np.float64)
            )
            diff = float(np.max(np.abs(mg - tg))) if mg.size else 0.0
            max_input_grad_diffs.append(diff)
            if not np.allclose(mg, tg, atol=atol, rtol=rtol):
                input_grads_ok = False
    else:
        max_input_grad_diffs = [0.0 for _ in req_flags]

    return {
        "passed": bool(out_ok and input_grads_ok),
        "max_output_diff": out_diff,
        "max_param_grad_diffs": {},
        "max_input_grad_diffs": max_input_grad_diffs,
    }


class TriadSession:
    """Orquestrador unificado de fluxos NumPy ↔ Pandas ↔ PyTorch no MiniTorch.

    Centraliza pré-processamento tabular sem vazamento (``prepare_tabular``),
    conversão estendida para PyTorch (``to_torch``), auditoria de paridade
    numérica (``audit_parity``), benchmarks comparativos (``benchmark``),
    análise calibrada/conforme de predições (``analyze_predictions``) e
    exportação de trilha de auditoria em DataFrame (``summary_dataframe``).
    """

    def __init__(
        self,
        name: str = "triad-session",
        *,
        dtype: Optional[Any] = None,
        device: str = "cpu",
        seed: Optional[int] = None,
        pandas_module: Any = None,
        torch_module: Any = None,
    ) -> None:
        """Inicializa a sessão com nome, dtype, dispositivo, semente e backends opcionais."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name deve ser uma string não vazia")
        self.name: str = name
        self.dtype: Optional[Any] = dtype
        self.device: str = str(device)
        self.seed: Optional[int] = seed
        self._pandas_module: Any = pandas_module
        self._torch_module: Any = torch_module
        self.events: List[Dict[str, Any]] = []

    def _record_event(self, event_type: str, **payload: Any) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "step": len(self.events) + 1,
            "session": self.name,
            "event": event_type,
        }
        entry.update(payload)
        self.events.append(entry)
        return entry

    def capabilities(self) -> Dict[str, Any]:
        """Retorna as capacidades do ecossistema detectadas para esta sessão."""
        caps = ecosystem_capabilities()
        caps["session_name"] = self.name
        caps["device"] = self.device
        return caps

    def prepare_tabular(
        self,
        df: Any,
        *,
        num_cols: Sequence[str] = (),
        cat_cols: Sequence[str] = (),
        datetime_cols: Sequence[str] = (),
        target_col: Optional[str] = None,
        group_col: Optional[str] = None,
        time_col: Optional[str] = None,
        val_size: float = 0.15,
        test_size: float = 0.15,
        **prep_kwargs: Any,
    ) -> Dict[str, Any]:
        """Divide ``df`` e ajusta :class:`DataFramePreprocessor` apenas no treino.

        Garante ausência de vazamento entre treino, validação e teste e devolve
        os DataFrames particionados, o pré-processador ajustado, os respectivos
        :class:`DataFrameDataset`, ``cardinalities`` e ``feature_names``.
        """
        if time_col is not None and group_col is not None:
            raise ValueError("informe no máximo um entre time_col e group_col")

        split_seed = 42 if self.seed is None else int(self.seed)
        if time_col is not None:
            train_df, val_df, test_df = split_dataframe(
                df,
                time_col=time_col,
                val_size=val_size,
                test_size=test_size,
                seed=split_seed,
            )
        elif group_col is not None:
            train_df, val_df, test_df = split_dataframe(
                df,
                group_col=group_col,
                val_size=val_size,
                test_size=test_size,
                seed=split_seed,
            )
        elif target_col is not None and _is_discrete_target(df, target_col):
            train_df, val_df, test_df = split_dataframe(
                df,
                target_col=target_col,
                val_size=val_size,
                test_size=test_size,
                seed=split_seed,
            )
        else:
            train_df, val_df, test_df = split_dataframe(
                df, val_size=val_size, test_size=test_size, seed=split_seed
            )

        kwargs = dict(prep_kwargs)
        weight_col = kwargs.pop("weight_col", None)
        if "dtype" not in kwargs and self.dtype is not None:
            kwargs["dtype"] = self.dtype

        preprocessor = DataFramePreprocessor(
            num_cols=num_cols,
            cat_cols=cat_cols,
            datetime_cols=datetime_cols,
            target_col=target_col,
            **kwargs,
        )
        preprocessor.fit(train_df)

        def _build_ds(split_df: Any) -> Optional[DataFrameDataset]:
            if len(split_df) == 0:
                return None
            return DataFrameDataset(
                split_df,
                preprocessor=preprocessor,
                dtype=preprocessor.dtype,
                target_dtype=preprocessor.target_dtype,
                weight_col=weight_col,
            )

        train_ds = _build_ds(train_df)
        val_ds = _build_ds(val_df)
        test_ds = _build_ds(test_df)

        self._record_event(
            "prepare_tabular",
            module="DataFramePreprocessor",
            device=self.device,
            n_train=int(len(train_df)),
            n_val=int(len(val_df)),
            n_test=int(len(test_df)),
            n_features=len(preprocessor.feature_names),
        )
        return {
            "preprocessor": preprocessor,
            "train_df": train_df,
            "val_df": val_df,
            "test_df": test_df,
            "train_dataset": train_ds,
            "val_dataset": val_ds,
            "test_dataset": test_ds,
            "cardinalities": tuple(preprocessor.cardinalities),
            "feature_names": list(preprocessor.feature_names),
        }

    def to_torch(self, module: Module, *, merge_peft: bool = True) -> Any:
        """Converte um módulo MiniTorch (ou agente RL) em PyTorch no ``self.device``."""
        if isinstance(module, Module):
            th_mod = convert_extended_module_to_torch(
                module,
                device=self.device,
                merge_peft=merge_peft,
                torch_module=self._torch_module,
            )
        else:
            th_mod = export_rl_policy_to_torch(
                module, device=self.device, torch_module=self._torch_module
            )
        self._record_event(
            "export_torch",
            module=type(module).__name__,
            target_module=type(th_mod).__name__,
            device=self.device,
            merge_peft=bool(merge_peft),
        )
        return th_mod

    def audit_parity(
        self,
        mt_module: Module,
        inputs: Sequence[np.ndarray],
        *,
        atol: float = 1e-5,
        rtol: float = 1e-4,
    ) -> Dict[str, Any]:
        """Converte ``mt_module`` via :meth:`to_torch` e audita paridade com PyTorch."""
        torch = _require_torch(self._torch_module)
        th_mod = self.to_torch(mt_module)

        mt_keys = set(dict(mt_module.named_parameters()).keys())
        th_keys = (
            set(dict(th_mod.named_parameters()).keys())
            if hasattr(th_mod, "named_parameters")
            else set()
        )
        tuple_types = (RNN, LSTM, GRU, MultiheadAttention, FeaturePyramidNeck)
        if mt_keys == th_keys and not isinstance(mt_module, tuple_types):
            report = verify_module_parity(
                mt_module,
                th_mod,
                inputs,
                sync_weights=False,
                atol=atol,
                rtol=rtol,
                torch_module_lib=torch,
            )
        else:
            report = _verify_extended_parity(
                mt_module,
                th_mod,
                inputs,
                atol=atol,
                rtol=rtol,
                device=self.device,
                torch=torch,
            )

        max_pgrad = (
            max(report["max_param_grad_diffs"].values())
            if report["max_param_grad_diffs"]
            else 0.0
        )
        max_igrad = (
            max(report["max_input_grad_diffs"])
            if report["max_input_grad_diffs"]
            else 0.0
        )
        self._record_event(
            "parity_audit",
            module=type(mt_module).__name__,
            device=self.device,
            passed=bool(report["passed"]),
            max_output_diff=float(report["max_output_diff"]),
            max_param_grad_diff=float(max_pgrad),
            max_input_grad_diff=float(max_igrad),
            atol=float(atol),
            rtol=float(rtol),
        )
        return report

    def benchmark(
        self,
        mt_module: Module,
        inputs: Sequence[np.ndarray],
        *,
        repeats: int = 10,
    ) -> Dict[str, Any]:
        """Mede latência forward do MiniTorch vs PyTorch equivalente e registra evento."""
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError(f"repeats deve ser um inteiro >= 1; recebeu {repeats}")

        torch = _require_torch(self._torch_module)
        arrays = _normalize_inputs(inputs)
        th_mod = self.to_torch(mt_module)
        mt_float_dtype = _infer_mt_floating_dtype(mt_module)
        th_float_dtype = _infer_torch_floating_dtype(th_mod)

        mt_ins: List[Tensor] = []
        for arr in arrays:
            mt_arr = (
                arr.astype(mt_float_dtype)
                if (arr.dtype.kind == "f" and mt_float_dtype is not None)
                else arr
            )
            mt_ins.append(Tensor(mt_arr.copy(), requires_grad=False, dtype=mt_arr.dtype))

        th_ins = [
            to_torch_tensor(
                arr.copy(),
                device=self.device,
                dtype=th_float_dtype if arr.dtype.kind == "f" else None,
                requires_grad=False,
                torch_module=torch,
            )
            for arr in arrays
        ]

        th_ctx = (
            torch.no_grad() if hasattr(torch, "no_grad") else contextlib.nullcontext()
        )
        warmup = min(2, repeats)
        with no_grad():
            for _ in range(warmup):
                mt_module(*mt_ins)
        with th_ctx:
            for _ in range(warmup):
                th_mod(*th_ins)
        _sync_device(torch, self.device)

        mt_out: Any = None
        t0 = time.perf_counter()
        with no_grad():
            for _ in range(repeats):
                mt_out = mt_module(*mt_ins)
        mt_ms = (time.perf_counter() - t0) * 1000.0 / repeats

        th_out: Any = None
        _sync_device(torch, self.device)
        t1 = time.perf_counter()
        with th_ctx:
            for _ in range(repeats):
                th_out = th_mod(*th_ins)
        _sync_device(torch, self.device)
        th_ms = (time.perf_counter() - t1) * 1000.0 / repeats

        mt_arr = np.asarray(_tensor_to_numpy(_extract_primary(mt_out)), dtype=np.float64)
        th_arr = np.asarray(_tensor_to_numpy(_extract_primary(th_out)), dtype=np.float64)
        max_output_diff = float(np.max(np.abs(mt_arr - th_arr))) if mt_arr.size else 0.0
        ratio = float(mt_ms / th_ms) if th_ms > 0.0 else float("inf")

        result: Dict[str, Any] = {
            "minitorch_ms": float(mt_ms),
            "torch_ms": float(th_ms),
            "ratio_mt_over_torch": ratio,
            "max_output_diff": max_output_diff,
            "device": self.device,
            "repeats": int(repeats),
        }
        self._record_event(
            "benchmark",
            module=type(mt_module).__name__,
            device=self.device,
            minitorch_ms=result["minitorch_ms"],
            torch_ms=result["torch_ms"],
            ratio_mt_over_torch=result["ratio_mt_over_torch"],
            max_output_diff=result["max_output_diff"],
            repeats=int(repeats),
        )
        return result

    def analyze_predictions(
        self,
        mt_module: Module,
        x: Any,
        *,
        targets: Optional[Any] = None,
        conformal: Optional[Any] = None,
        scaler: Optional[Any] = None,
        class_names: Optional[Sequence[str]] = None,
    ) -> Any:
        """Avalia ``mt_module`` sob ``no_grad()`` e retorna DataFrame de predições."""
        if not isinstance(mt_module, Module):
            raise TypeError(
                "analyze_predictions espera um minitorch.nn.Module; "
                f"recebeu {type(mt_module).__name__}"
            )

        def _as_tensor(val: Any) -> Tensor:
            if isinstance(val, Tensor):
                return val
            arr = _tensor_to_numpy(val)
            if arr.dtype.kind == "f" and self.dtype is not None:
                arr = arr.astype(self.dtype, copy=False)
            return Tensor(np.array(arr, copy=True), requires_grad=False, dtype=arr.dtype)

        was_training = bool(mt_module.training)
        mt_module.eval()
        try:
            with no_grad():
                if isinstance(x, tuple):
                    logits = mt_module(*(_as_tensor(part) for part in x))
                else:
                    logits = mt_module(_as_tensor(x))
        finally:
            mt_module.train(was_training)

        primary = _extract_primary(logits)
        df = predictions_to_dataframe(
            primary,
            targets=targets,
            conformal=conformal,
            scaler=scaler,
            class_names=class_names,
            pandas_module=self._pandas_module,
        )
        self._record_event(
            "analyze_predictions",
            module=type(mt_module).__name__,
            device=self.device,
            n_samples=int(len(df)),
            calibrated=scaler is not None,
            conformal=conformal is not None,
        )
        return df

    def summary_dataframe(self) -> Any:
        """Exporta todos os eventos registrados em ``self.events`` como DataFrame."""
        pd = _require_pandas(self._pandas_module)
        if not self.events:
            return pd.DataFrame(
                {"step": [], "session": [], "event": [], "module": [], "device": []}
            )
        keys: List[str] = []
        seen: set[str] = set()
        for entry in self.events:
            for key in entry.keys():
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        columns = {key: [entry.get(key) for entry in self.events] for key in keys}
        return pd.DataFrame(columns)
