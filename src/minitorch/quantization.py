"""Quantização int8: pós-treino (dinâmica), treino consciente de quantização (QAT)
e inferência com aritmética inteira.

Quantização **afim**: ``q = clip(round(x / s) + z, qmin, qmax)`` e
``x̂ = (q - z) · s``. A escala ``s`` e o ponto zero ``z`` vêm do intervalo
observado ``[min, max]`` (sempre estendido para conter o 0, que fica exato).
Na **simétrica** ``z = 0`` (int8) — o padrão para pesos, que permite acumular
``Σ q_x·q_w`` em inteiros e reescalar uma única vez no final.

Fluxos suportados:

* ``quantize_dynamic(model)`` — troca cada ``Linear`` por
  :class:`DynamicQuantizedLinear` (pesos int8 por canal; ativações quantizadas
  a cada chamada). Sem dados de calibração.
* ``prepare_qat(model)`` → treino → ``convert(model)`` — durante o treino,
  :class:`FakeQuantize` simula o arredondamento (gradiente pelo estimador
  *straight-through*); ``convert`` gera :class:`QuantizedLinear` com aritmética
  inteira cujo resultado coincide com o do modelo QAT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple, Union

import numpy as np

from minitorch import functional as F
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.tensor import Function, Tensor, _wrap

__all__ = [
    "qrange",
    "calculate_qparams",
    "quantize",
    "dequantize",
    "QuantizedTensor",
    "quantize_tensor",
    "MinMaxObserver",
    "MovingAverageMinMaxObserver",
    "PerChannelMinMaxObserver",
    "fake_quantize",
    "FakeQuantize",
    "QATLinear",
    "QuantizedLinear",
    "DynamicQuantizedLinear",
    "quantize_dynamic",
    "prepare_qat",
    "convert",
    "model_size_bytes",
]

ArrayOrFloat = Union[np.ndarray, float]
_DTYPES = {"int8": np.int8, "uint8": np.uint8}


def qrange(dtype: str = "int8", symmetric: bool = False) -> Tuple[int, int]:
    """Intervalo inteiro (qmin, qmax). Simétrica em int8 usa [-127, 127] (sem -128)."""
    if dtype == "int8":
        return (-127, 127) if symmetric else (-128, 127)
    if dtype == "uint8":
        return 0, 255
    raise ValueError(f"dtype deve ser 'int8' ou 'uint8'; recebeu {dtype!r}")


def calculate_qparams(
    min_val: ArrayOrFloat,
    max_val: ArrayOrFloat,
    dtype: str = "int8",
    symmetric: bool = False,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Escala e ponto zero para o intervalo ``[min_val, max_val]`` (escalar ou por canal)."""
    qmin, qmax = qrange(dtype, symmetric)
    lo = np.minimum(np.asarray(min_val, dtype=np.float64), 0.0)
    hi = np.maximum(np.asarray(max_val, dtype=np.float64), 0.0)
    if symmetric:
        amax = np.maximum(-lo, hi)
        scale = np.maximum(amax / ((qmax - qmin) / 2.0), eps)
        zero = np.full_like(scale, 0 if dtype == "int8" else 128, dtype=np.int64)
    else:
        scale = np.maximum((hi - lo) / (qmax - qmin), eps)
        zero = np.clip(qmin - np.round(lo / scale), qmin, qmax).astype(np.int64)
    return scale, zero


def _bcast(v: np.ndarray, ndim: int, axis: Optional[int]) -> np.ndarray:
    v = np.asarray(v)
    if axis is None or v.ndim == 0:
        return v
    shape = [1] * ndim
    shape[axis] = -1
    return v.reshape(shape)


def quantize(
    x: np.ndarray,
    scale: ArrayOrFloat,
    zero_point: ArrayOrFloat,
    dtype: str = "int8",
    axis: Optional[int] = None,
    symmetric: bool = False,
) -> np.ndarray:
    """``clip(round(x/s) + z, qmin, qmax)`` como array inteiro (por canal com ``axis``)."""
    qmin, qmax = qrange(dtype, symmetric)
    s = _bcast(scale, x.ndim, axis)
    z = _bcast(zero_point, x.ndim, axis)
    return np.clip(np.round(x / s) + z, qmin, qmax).astype(_DTYPES[dtype])


def dequantize(
    q: np.ndarray, scale: ArrayOrFloat, zero_point: ArrayOrFloat, axis: Optional[int] = None
) -> np.ndarray:
    """``(q - z) · s`` em float64."""
    s = _bcast(scale, q.ndim, axis)
    z = _bcast(zero_point, q.ndim, axis)
    return (q.astype(np.int64) - z) * s


@dataclass
class QuantizedTensor:
    """Representação inteira + parâmetros de quantização."""

    int_repr: np.ndarray
    scale: np.ndarray
    zero_point: np.ndarray
    dtype: str
    axis: Optional[int] = None

    def dequantize(self) -> np.ndarray:
        return dequantize(self.int_repr, self.scale, self.zero_point, self.axis)

    @property
    def nbytes(self) -> int:
        return int(
            self.int_repr.nbytes
            + np.asarray(self.scale).nbytes
            + np.asarray(self.zero_point).nbytes
        )

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.int_repr.shape


def quantize_tensor(
    x: Union[Tensor, np.ndarray],
    dtype: str = "int8",
    symmetric: bool = False,
    axis: Optional[int] = None,
) -> QuantizedTensor:
    """Quantiza com min/max do próprio tensor (por tensor ou por canal em ``axis``)."""
    arr = x.data if isinstance(x, Tensor) else np.asarray(x, dtype=np.float64)
    if axis is None:
        lo, hi = arr.min(), arr.max()
    else:
        red = tuple(i for i in range(arr.ndim) if i != axis % arr.ndim)
        lo, hi = arr.min(axis=red), arr.max(axis=red)
    scale, zero = calculate_qparams(lo, hi, dtype, symmetric)
    ax = None if axis is None else axis % arr.ndim
    return QuantizedTensor(quantize(arr, scale, zero, dtype, ax, symmetric), scale, zero, dtype, ax)


# ================================================================== observers
class MinMaxObserver:
    """Acompanha o mínimo e o máximo globais vistos."""

    def __init__(self, dtype: str = "int8", symmetric: bool = False) -> None:
        qrange(dtype, symmetric)
        self.dtype, self.symmetric = dtype, symmetric
        self.min_val: Optional[np.ndarray] = None
        self.max_val: Optional[np.ndarray] = None
        self.axis: Optional[int] = None

    def _reduce(self, arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return np.asarray(arr.min()), np.asarray(arr.max())

    def __call__(self, x: Union[Tensor, np.ndarray]) -> None:
        arr = x.data if isinstance(x, Tensor) else np.asarray(x)
        lo, hi = self._reduce(arr)
        self._update(lo, hi)

    def _update(self, lo: np.ndarray, hi: np.ndarray) -> None:
        if self.min_val is None or self.max_val is None:
            self.min_val, self.max_val = lo, hi
        else:
            self.min_val = np.minimum(self.min_val, lo)
            self.max_val = np.maximum(self.max_val, hi)

    @property
    def initialized(self) -> bool:
        return self.min_val is not None

    def calculate_qparams(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.min_val is None or self.max_val is None:
            raise RuntimeError("observer ainda não viu nenhum dado")
        return calculate_qparams(self.min_val, self.max_val, self.dtype, self.symmetric)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(dtype={self.dtype}, symmetric={self.symmetric}, min={self.min_val}, max={self.max_val})"
        )


class MovingAverageMinMaxObserver(MinMaxObserver):
    """Média móvel exponencial do min/max (estável para ativações durante o treino)."""

    def __init__(
        self, averaging_constant: float = 0.01, dtype: str = "int8", symmetric: bool = False
    ) -> None:
        if not 0.0 < averaging_constant <= 1.0:
            raise ValueError("averaging_constant deve estar em (0, 1]")
        super().__init__(dtype, symmetric)
        self.c = averaging_constant

    def _update(self, lo: np.ndarray, hi: np.ndarray) -> None:
        if self.min_val is None or self.max_val is None:
            self.min_val, self.max_val = lo, hi
        else:
            self.min_val = self.min_val + self.c * (lo - self.min_val)
            self.max_val = self.max_val + self.c * (hi - self.max_val)


class PerChannelMinMaxObserver(MinMaxObserver):
    """Min/max por canal ao longo de ``axis`` (padrão: canais de saída dos pesos)."""

    def __init__(self, axis: int = 0, dtype: str = "int8", symmetric: bool = True) -> None:
        super().__init__(dtype, symmetric)
        self.axis = axis

    def _reduce(self, arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        red = tuple(i for i in range(arr.ndim) if i != self.axis % arr.ndim)
        return arr.min(axis=red), arr.max(axis=red)


# ============================================================ fake quantize
class _FakeQuantize(Function):
    @classmethod
    def apply(
        cls,
        a: Tensor,
        scale: np.ndarray,
        zero: np.ndarray,
        qmin: int,
        qmax: int,
        axis: Optional[int],
    ) -> Tensor:  # type: ignore[override]
        ctx = cls(a)
        s = _bcast(scale, a.ndim, axis)
        z = _bcast(zero, a.ndim, axis)
        q = np.round(a.data / s) + z
        inside = (q >= qmin) & (q <= qmax)
        ctx.save_for_backward(inside)
        return _wrap((np.clip(q, qmin, qmax) - z) * s, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (inside,) = self.saved
        return (grad * inside,)


def fake_quantize(
    x: Tensor,
    scale: ArrayOrFloat,
    zero_point: ArrayOrFloat,
    dtype: str = "int8",
    axis: Optional[int] = None,
    symmetric: bool = False,
) -> Tensor:
    """Quantiza e desquantiza no forward; no backward deixa o gradiente passar onde o
    valor está dentro do intervalo representável (estimador *straight-through*)."""
    qmin, qmax = qrange(dtype, symmetric)
    return _FakeQuantize.apply(x, np.asarray(scale), np.asarray(zero_point), qmin, qmax, axis)


class FakeQuantize(Module):
    """Observer + fake quantize. Em treino observa e simula; em ``eval()`` só simula
    com os parâmetros congelados."""

    def __init__(self, observer: Optional[MinMaxObserver] = None) -> None:
        super().__init__()
        self.observer = observer if observer is not None else MovingAverageMinMaxObserver()
        self.observer_enabled = True
        self.fake_quant_enabled = True

    def forward(self, x: Tensor) -> Tensor:
        if self.training and self.observer_enabled:
            self.observer(x)
        if not self.fake_quant_enabled or not self.observer.initialized:
            return x
        scale, zero = self.observer.calculate_qparams()
        return fake_quantize(
            x, scale, zero, self.observer.dtype, self.observer.axis, self.observer.symmetric
        )

    def qparams(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.observer.calculate_qparams()

    def extra_repr(self) -> str:
        return repr(self.observer)


# ============================================================ módulos Linear
class QATLinear(Module):
    """``Linear`` com fake-quant da entrada (afim, por tensor) e dos pesos
    (simétrica int8 por canal de saída), para treino consciente de quantização."""

    def __init__(self, linear: Linear, act_dtype: str = "int8") -> None:
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight = Parameter(linear.weight.data.copy(), "weight")
        self.bias = Parameter(
            linear.bias.data.copy(), "bias"
        ) if linear.bias is not None else None  # type: ignore[assignment]
        self.act_fake_quant = FakeQuantize(MovingAverageMinMaxObserver(dtype=act_dtype))
        self.weight_fake_quant = FakeQuantize(PerChannelMinMaxObserver(axis=0, symmetric=True))
        self.weight_fake_quant.observer_enabled = False  # observado à mão abaixo

    def forward(self, x: Tensor) -> Tensor:
        obs = self.weight_fake_quant.observer
        obs.min_val = obs.max_val = None  # pesos: sempre o min/max atual
        obs(self.weight)
        w = self.weight_fake_quant(self.weight)
        return F.linear(self.act_fake_quant(x), w, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


def _int_linear(
    xq: np.ndarray,
    zx: np.ndarray,
    wq: np.ndarray,
    sx: np.ndarray,
    sw: np.ndarray,
    bias: Optional[np.ndarray],
) -> np.ndarray:
    acc = (xq.astype(np.int64) - zx) @ wq.astype(np.int64).T  # acumulação inteira
    out = acc * (sx * sw)
    return out + bias if bias is not None else out


class _QuantizedLinearBase(Module):
    def __init__(self, weight: np.ndarray, bias: Optional[np.ndarray]) -> None:
        super().__init__()
        self.out_features, self.in_features = weight.shape
        scale, _ = calculate_qparams(weight.min(axis=1), weight.max(axis=1), "int8", symmetric=True)
        self.register_buffer(
            "weight_int8", quantize(weight, scale, 0, "int8", axis=0, symmetric=True)
        )
        self.register_buffer("weight_scale", scale.astype(np.float32))
        self.register_buffer("bias", None if bias is None else np.asarray(bias, dtype=np.float32))

    def dequantized_weight(self) -> np.ndarray:
        return self.weight_int8.astype(np.float64) * self.weight_scale[:, None]

    def _forward(self, x: Tensor, sx: np.ndarray, zx: np.ndarray, dtype: str) -> Tensor:
        xq = quantize(x.data, sx, zx, dtype)
        out = _int_linear(
            xq, zx, self.weight_int8, sx, self.weight_scale.astype(np.float64), self.bias
        )
        return Tensor(out.astype(x.data.dtype if x.data.dtype.kind == "f" else np.float64))

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, dtype=int8"


class QuantizedLinear(_QuantizedLinearBase):
    """Linear int8 **estática**: escala/ponto zero da entrada fixados na calibração."""

    def __init__(
        self,
        weight: np.ndarray,
        bias: Optional[np.ndarray],
        input_scale: ArrayOrFloat,
        input_zero_point: ArrayOrFloat,
        input_dtype: str = "int8",
    ) -> None:
        super().__init__(weight, bias)
        self.input_dtype = input_dtype
        self.register_buffer("input_scale", np.asarray(input_scale, dtype=np.float64))
        self.register_buffer("input_zero_point", np.asarray(input_zero_point, dtype=np.int64))

    def forward(self, x: Tensor) -> Tensor:
        return self._forward(x, self.input_scale, self.input_zero_point, self.input_dtype)


class DynamicQuantizedLinear(_QuantizedLinearBase):
    """Linear int8 **dinâmica**: a entrada é quantizada (uint8 afim) a cada chamada."""

    def forward(self, x: Tensor) -> Tensor:
        sx, zx = calculate_qparams(x.data.min(), x.data.max(), "uint8")
        return self._forward(x, sx, zx, "uint8")


# ===================================================================== fluxos
def _replace(model: Module, predicate: Any, factory: Any) -> int:
    count = 0
    for _, module in list(model.named_modules()):
        for name, child in list(module.named_children()):
            if predicate(child):
                setattr(module, name, factory(child))
                count += 1
    return count


def quantize_dynamic(model: Module) -> Module:
    """Troca (no lugar) cada ``Linear`` por ``DynamicQuantizedLinear``; devolve o modelo."""
    if isinstance(model, Linear):
        raise TypeError("passe um modelo que contenha Linear (não a própria Linear)")
    n = _replace(
        model,
        lambda m: type(m) is Linear,
        lambda m: DynamicQuantizedLinear(m.weight.data, None if m.bias is None else m.bias.data),
    )
    if n == 0:
        raise ValueError("nenhuma Linear encontrada para quantizar")
    return model.eval()


def prepare_qat(model: Module, act_dtype: str = "int8") -> Module:
    """Troca (no lugar) cada ``Linear`` por ``QATLinear`` para treino com fake-quant."""
    n = _replace(model, lambda m: type(m) is Linear, lambda m: QATLinear(m, act_dtype))
    if n == 0:
        raise ValueError("nenhuma Linear encontrada para preparar")
    return model.train()


def convert(model: Module) -> Module:
    """Converte (no lugar) cada ``QATLinear`` em ``QuantizedLinear`` com aritmética inteira."""

    def factory(m: QATLinear) -> QuantizedLinear:
        if not m.act_fake_quant.observer.initialized:
            raise RuntimeError(
                "QATLinear sem calibração: rode ao menos um forward em treino antes de convert"
            )
        sx, zx = m.act_fake_quant.qparams()
        return QuantizedLinear(
            m.weight.data,
            None if m.bias is None else m.bias.data,
            sx,
            zx,
            m.act_fake_quant.observer.dtype,
        )

    n = _replace(model, lambda m: isinstance(m, QATLinear), factory)
    if n == 0:
        raise ValueError("nenhuma QATLinear encontrada (chame prepare_qat antes)")
    return model.eval()


def model_size_bytes(model: Module) -> int:
    """Tamanho do ``state_dict`` em bytes (parâmetros + buffers)."""
    return int(sum(np.asarray(v).nbytes for v in model.state_dict().values()))
