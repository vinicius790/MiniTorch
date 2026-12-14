"""Exporta modelos para **inferência em NumPy puro** (sem MiniTorch instalado).

``export_numpy(model, "modelo.py")`` gera um módulo Python legível com uma função
``forward(x)`` e grava os pesos em ``modelo.npz`` ao lado. Útil para implantar um
modelo pequeno em qualquer lugar que tenha NumPy, e didático: o código gerado
mostra exatamente as contas que a rede faz.

**Segurança:** ``load_exported`` importa e executa o arquivo Python gerado no
processo atual. Carregue somente arquivos que você mesmo gerou ou cuja origem e
conteúdo tenha revisado; um módulo de terceiros pode executar código arbitrário.

Camadas suportadas: ``Sequential``, ``Linear``, ``Conv2d`` (stride, padding,
dilation, groups), ``MaxPool2d``, ``AvgPool2d``, ``AdaptiveAvgPool2d(1)``,
``Flatten``, ``BatchNorm1d/2d`` (modo de avaliação), ``LayerNorm``, ``RMSNorm``,
``Dropout``/``Identity`` (identidade), as ativações ``ReLU``, ``LeakyReLU``,
``ELU``, ``GELU``, ``SiLU``, ``Tanh``, ``Sigmoid``, ``Softplus``, ``Softmax``,
``LogSoftmax``, e os modelos ``models.MLP`` e ``models.LeNet5``.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple, Union

import numpy as np

from minitorch import models as _models
from minitorch import nn
from minitorch.functional._utils import _pair
from minitorch.functional.conv import _resolve_padding
from minitorch.nn.normalization import _BatchNorm

__all__ = ["export_numpy", "load_exported", "UnsupportedLayerError"]


class UnsupportedLayerError(TypeError):
    """Camada sem tradução para NumPy."""


_RUNTIME = """
def _pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def linear(x, w, b):
    y = x @ w.T
    return y + b if b is not None else y


def conv2d(x, w, b, stride, padding, dilation, groups):
    (sh, sw), (ph, pw), (dh, dw) = stride, padding, dilation
    x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    o, cg, kh, kw = w.shape
    eh, ew = dh * (kh - 1) + 1, dw * (kw - 1) + 1
    win = np.lib.stride_tricks.sliding_window_view(x, (eh, ew), axis=(2, 3))
    win = win[:, :, ::sh, ::sw, ::dh, ::dw]  # (N, C, Ho, Wo, kh, kw)
    og = o // groups
    outs = [
        np.einsum("nchwij,ocij->nohw", win[:, g * cg:(g + 1) * cg], w[g * og:(g + 1) * og])
        for g in range(groups)
    ]
    y = np.concatenate(outs, axis=1)
    return y + b.reshape(1, -1, 1, 1) if b is not None else y


def _pool(x, k, s, p, fill, reduce):
    (kh, kw), (sh, sw), (ph, pw) = k, s, p
    x = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=fill)
    win = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(2, 3))[:, :, ::sh, ::sw]
    return reduce(win, axis=(-2, -1))


def max_pool2d(x, k, s, p):
    return _pool(x, k, s, p, -np.inf, np.max)


def avg_pool2d(x, k, s, p):
    return _pool(x, k, s, p, 0.0, np.mean)


def batch_norm(x, mean, var, w, b, eps):
    shape = (1, -1) + (1,) * (x.ndim - 2)
    y = (x - mean.reshape(shape)) / np.sqrt(var.reshape(shape) + eps)
    if w is not None:
        y = y * w.reshape(shape) + b.reshape(shape)
    return y


def layer_norm(x, n, w, b, eps):
    axes = tuple(range(x.ndim - n, x.ndim))
    mu = x.mean(axis=axes, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=axes, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps)
    if w is not None:
        y = y * w
    if b is not None:
        y = y + b
    return y


def rms_norm(x, n, w, eps):
    axes = tuple(range(x.ndim - n, x.ndim))
    y = x / np.sqrt((x * x).mean(axis=axes, keepdims=True) + eps)
    return y * w if w is not None else y


def sigmoid(x):
    return np.where(x >= 0, 1 / (1 + np.exp(-np.abs(x))), np.exp(-np.abs(x)) / (1 + np.exp(-np.abs(x))))


def softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(x, axis):
    z = x - x.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))


def _erf(x):
    # Abramowitz & Stegun 7.1.26 (mesma aproximação do MiniTorch)
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return s * (1.0 - poly * np.exp(-a * a))


def gelu(x, approximate):
    if approximate == "tanh":
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
    return 0.5 * x * (1 + _erf(x / np.sqrt(2.0)))
"""


class _Emitter:
    def __init__(self) -> None:
        self.lines: List[str] = []
        self.params: Dict[str, np.ndarray] = {}
        self.count = 0

    def param(self, name: str, arr: Any) -> str:
        if arr is None:
            return "None"
        key = f"p{len(self.params)}_{name}"
        self.params[key] = np.asarray(arr.data if hasattr(arr, "data") else arr)
        return f"P[{key!r}]"

    def emit(self, expr: str) -> None:
        self.lines.append(f"    x = {expr}")

    def module(self, m: Any) -> None:
        if isinstance(m, nn.Sequential):
            for child in m:
                self.module(child)
        elif isinstance(m, _models.MLP):
            self.module(m.net)
        elif isinstance(m, _models.LeNet5):
            c = m.in_channels
            self.lines.append(
                f"    if x.ndim == 2:\n        s = int(round((x.shape[1] / {c}) ** 0.5))\n        x = x.reshape(x.shape[0], {c}, s, s)"
            )
            self.module(m.features)
            self.module(m.classifier)
        elif isinstance(m, nn.Linear) and type(m) is nn.Linear:
            self.emit(f"linear(x, {self.param('w', m.weight)}, {self.param('b', m.bias)})")
        elif isinstance(m, nn.Conv2d):
            s, d = _pair(m.stride, "stride"), _pair(m.dilation, "dilation")
            k = (m.weight.shape[2], m.weight.shape[3])
            p = _resolve_padding(m.padding, k, s, d)
            self.emit(
                f"conv2d(x, {self.param('w', m.weight)}, {self.param('b', m.bias)}, {s}, {p}, {d}, {m.groups})"
            )
        elif isinstance(m, nn.MaxPool2d):
            self.emit(
                f"max_pool2d(x, {_pair(m.kernel_size)}, {_pair(m.stride)}, {_pair(m.padding)})"
            )
        elif isinstance(m, nn.AvgPool2d):
            self.emit(
                f"avg_pool2d(x, {_pair(m.kernel_size)}, {_pair(m.stride)}, {_pair(m.padding)})"
            )
        elif (
            isinstance(m, nn.AdaptiveAvgPool2d)
            and type(m) is nn.AdaptiveAvgPool2d
            and _pair(m.output_size) == (1, 1)
        ):
            self.emit("x.mean(axis=(2, 3), keepdims=True)")
        elif isinstance(m, nn.Flatten):
            if m.end_dim != -1:
                raise UnsupportedLayerError("Flatten com end_dim != -1 não é suportado")
            self.emit(f"x.reshape(x.shape[:{m.start_dim}] + (-1,))")
        elif isinstance(m, _BatchNorm):
            if not m.track_running_stats:
                raise UnsupportedLayerError("BatchNorm sem running stats não pode ser exportada")
            self.emit(
                f"batch_norm(x, {self.param('mean', m.running_mean)}, {self.param('var', m.running_var)}, "
                f"{self.param('w', m.weight)}, {self.param('b', m.bias)}, {m.eps!r})"
            )
        elif isinstance(m, nn.LayerNorm):
            self.emit(
                f"layer_norm(x, {len(m.normalized_shape)}, {self.param('w', m.weight)}, {self.param('b', m.bias)}, {m.eps!r})"
            )
        elif isinstance(m, nn.RMSNorm):
            self.emit(
                f"rms_norm(x, {len(m.normalized_shape)}, {self.param('w', m.weight)}, {m.eps!r})"
            )
        elif isinstance(m, (nn.Dropout, nn.Identity)):
            return
        elif isinstance(m, nn.ReLU):
            self.emit("np.maximum(x, 0.0)")
        elif isinstance(m, nn.LeakyReLU):
            self.emit(f"np.where(x > 0, x, {m.negative_slope!r} * x)")
        elif isinstance(m, nn.ELU):
            self.emit(f"np.where(x > 0, x, {m.alpha!r} * np.expm1(np.minimum(x, 0.0)))")
        elif isinstance(m, nn.GELU):
            self.emit(f"gelu(x, {getattr(m, 'approximate', 'none')!r})")
        elif isinstance(m, nn.SiLU):
            self.emit("x * sigmoid(x)")
        elif isinstance(m, nn.Tanh):
            self.emit("np.tanh(x)")
        elif isinstance(m, nn.Sigmoid):
            self.emit("sigmoid(x)")
        elif isinstance(m, nn.Softplus):
            beta = getattr(m, "beta", 1.0)
            self.emit(f"np.logaddexp(0.0, {beta!r} * x) / {beta!r}")
        elif isinstance(m, nn.LogSoftmax):
            self.emit(f"log_softmax(x, {getattr(m, 'axis', -1)})")
        elif isinstance(m, nn.Softmax):
            self.emit(f"softmax(x, {getattr(m, 'axis', -1)})")
        else:
            raise UnsupportedLayerError(f"export_numpy não sabe traduzir {type(m).__name__}")


def export_numpy(model: nn.Module, path: Union[str, os.PathLike]) -> Tuple[Path, Path]:
    """Gera ``path`` (.py) e ``path`` com sufixo .npz; devolve os dois caminhos.

    O modelo é exportado no estado atual (use ``eval()``: Dropout vira identidade e
    BatchNorm usa as médias móveis).
    """
    em = _Emitter()
    em.module(model)
    py = Path(path).with_suffix(".py")
    npz = py.with_suffix(".npz")
    header = (
        f'"""Inferência em NumPy de {type(model).__name__} exportado pelo MiniTorch.\n\n'
        f'Uso: from {py.stem} import forward; y = forward(x)  (pesos em {npz.name})\n"""\n\n'
        "from pathlib import Path\n\nimport numpy as np\n"
    )
    body = (
        header
        + _RUNTIME
        + f"\n\nP = dict(np.load(Path(__file__).with_name({npz.name!r})))\n\n\n"
        + "def forward(x):\n    x = np.asarray(x, dtype=np.float64)\n"
        + "\n".join(em.lines)
        + "\n    return x\n"
    )
    py.write_text(body, encoding="utf-8")
    np.savez(npz, **em.params)
    return py, npz


def load_exported(path: Union[str, os.PathLike]) -> Callable[[np.ndarray], np.ndarray]:
    """Importa e executa o módulo Python indicado; use somente arquivos confiáveis.

    A importação acontece no processo atual e pode executar qualquer código presente
    no arquivo. Não carregue exports recebidos de terceiros sem auditar seu conteúdo.
    """
    py = Path(path).with_suffix(".py")
    spec = importlib.util.spec_from_file_location(f"_mt_export_{py.stem}", py)
    # inalcançável: spec_from_file_location devolve um spec para qualquer caminho .py
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"não foi possível carregar {py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.forward  # type: ignore[no-any-return]
