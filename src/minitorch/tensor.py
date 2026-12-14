"""
Tensor com fita de autograd (define-by-run).

Cada operação sobre tensores que exigem gradiente cria um nó ``Function`` na
fita. ``Tensor.backward()`` ordena o grafo topologicamente (DFS iterativa, sem
limite de recursão) e aplica a regra da cadeia de trás para frente, acumulando
``.grad`` nas folhas (parâmetros e entradas com ``requires_grad=True``).

Também ficam aqui o estado global (dtype padrão, gerador aleatório, modo de
gradiente) e as funções de criação (``zeros``, ``randn``, ``cat``...).
"""

from __future__ import annotations

import functools
import string
import traceback
from collections import Counter
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

Axis = Optional[Union[int, Tuple[int, ...]]]
DTypeLike = Any
ArrayLike = Union["Tensor", np.ndarray, float, int, bool, Sequence[Any]]

# ================================================================ estado global

_DEFAULT_DTYPE: np.dtype = np.dtype(np.float64)
_GRAD_ENABLED: bool = True
_RNG: np.random.Generator = np.random.default_rng()


def set_default_dtype(dtype: DTypeLike) -> None:
    """Define o dtype de ponto flutuante dos novos tensores (padrão: float64).

    float64 é o mais adequado para checagem numérica de gradientes; float32 é
    tipicamente ~2x mais rápido e usa metade da memória.
    """
    global _DEFAULT_DTYPE
    dt = np.dtype(dtype)
    if dt.kind != "f":
        raise TypeError(f"o dtype padrão deve ser de ponto flutuante; recebeu {dt}")
    _DEFAULT_DTYPE = dt


def get_default_dtype() -> np.dtype:
    """dtype de ponto flutuante usado por novos tensores."""
    return _DEFAULT_DTYPE


def manual_seed(seed: Optional[int]) -> np.random.Generator:
    """Reinicia o gerador global (``randn``, inicialização de camadas, Dropout...)."""
    global _RNG
    _RNG = np.random.default_rng(seed)
    return _RNG


def get_rng() -> np.random.Generator:
    """Gerador global usado quando nenhum ``rng`` explícito é informado."""
    return _RNG


def is_grad_enabled() -> bool:
    """True se novas operações estão sendo registradas na fita."""
    return _GRAD_ENABLED


def _set_grad_enabled(mode: bool) -> None:
    global _GRAD_ENABLED
    _GRAD_ENABLED = bool(mode)


# Detecção de anomalias (``autograd.detect_anomaly``): desligada por padrão; quando
# ligada, cada nó guarda a pilha do forward e o backward checa NaN/Inf.
_ANOMALY_ENABLED: bool = False
_ANOMALY_CHECK_FORWARD: bool = False


def is_anomaly_enabled() -> bool:
    """True dentro de ``autograd.detect_anomaly()``."""
    return _ANOMALY_ENABLED


def _get_anomaly_state() -> Tuple[bool, bool]:
    return _ANOMALY_ENABLED, _ANOMALY_CHECK_FORWARD


def _set_anomaly_enabled(mode: bool, check_forward: bool = False) -> None:
    global _ANOMALY_ENABLED, _ANOMALY_CHECK_FORWARD
    _ANOMALY_ENABLED = bool(mode)
    _ANOMALY_CHECK_FORWARD = bool(check_forward) and bool(mode)


def _forward_trace(ctx: Any) -> str:
    stack = getattr(ctx, "_forward_stack", None)
    if not stack:
        return "(pilha indisponível: o nó foi criado fora de detect_anomaly)"
    return "".join(stack)


def _check_backward_finite(ctx: Any, parent_grads: Tuple[Any, ...]) -> None:
    for i, pg in enumerate(parent_grads):
        if pg is None:
            continue
        arr = np.asarray(pg)
        if arr.dtype.kind in "fc" and not np.isfinite(arr).all():
            raise RuntimeError(
                f"detect_anomaly: {type(ctx).__name__}.backward produziu NaN/Inf no gradiente "
                f"da entrada {i}. A operação foi criada em:\n{_forward_trace(ctx)}"
            )


class _GradMode:
    """Base dos context managers de modo de gradiente (também usáveis como decorator)."""

    _mode: bool = True

    def __init__(self) -> None:
        self._prev: List[bool] = []

    def __enter__(self) -> _GradMode:
        self._prev.append(_GRAD_ENABLED)
        _set_grad_enabled(self._mode)
        return self

    def __exit__(self, *exc: Any) -> bool:
        _set_grad_enabled(self._prev.pop())
        return False

    def __call__(self, fn: Callable) -> Callable:
        mode = self._mode

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            prev = _GRAD_ENABLED
            _set_grad_enabled(mode)
            try:
                return fn(*args, **kwargs)
            finally:
                _set_grad_enabled(prev)

        return wrapper


class no_grad(_GradMode):
    """Dentro do bloco nenhuma operação entra na fita (inferência/avaliação)::

        with no_grad():
            logits = model(x)      # logits.requires_grad == False

    Aninhável, restaura o estado anterior mesmo com exceção e também funciona
    como decorator (``@no_grad()``).
    """

    _mode = False


class enable_grad(_GradMode):
    """Reativa a fita dentro de um bloco ``no_grad``."""

    _mode = True


class set_grad_enabled(_GradMode):
    """Liga/desliga a fita. ``set_grad_enabled(False)`` vale imediatamente; usado
    com ``with`` (ou como decorator) o estado anterior é restaurado na saída."""

    def __init__(self, mode: bool) -> None:
        super().__init__()
        self._mode = bool(mode)
        self._prev.append(_GRAD_ENABLED)
        _set_grad_enabled(self._mode)

    def __enter__(self) -> set_grad_enabled:
        return self

    def __call__(self, fn: Callable) -> Callable:
        # usado como decorator: desfaz o efeito imediato do __init__
        if self._prev:
            _set_grad_enabled(self._prev.pop())
        return super().__call__(fn)


# ===================================================================== helpers


def _resolve_dtype(dtype: DTypeLike) -> np.dtype:
    return _DEFAULT_DTYPE if dtype is None else np.dtype(dtype)


def _as_array(x: Any, dtype: DTypeLike = None) -> np.ndarray:
    """Converte para ndarray. Sem ``dtype`` explícito, dados que não são Tensor
    viram o dtype padrão (float); um Tensor mantém o dtype que já tem."""
    if isinstance(x, Tensor):
        arr = x.data
        if dtype is not None and arr.dtype != np.dtype(dtype):
            arr = arr.astype(dtype)
        return arr
    arr = np.asarray(x)
    target = _resolve_dtype(dtype)
    if arr.dtype != target:
        arr = arr.astype(target)
    return arr


def _cmp_operand(tensor: Tensor, other: Any) -> np.ndarray:
    """Operando de comparação. Um escalar float com tensor inteiro é comparado em float:
    convertê-lo para o dtype inteiro truncaria (``t < 2.5`` tratava 2.5 como 2)."""
    if tensor.data.dtype.kind in "iub":
        arr = other.data if isinstance(other, Tensor) else np.asarray(other)
        if arr.dtype.kind == "f":
            return arr
    return _as_array(other, tensor.data.dtype)


def _to_int_array(
    arr: np.ndarray, exc: type = ValueError, what: str = "índices/rótulos"
) -> np.ndarray:
    """``astype(int64)`` que recusa valores não inteiros.

    Truncar 0.7 para 0 daria um resultado errado sem aviso. Valores inteiros em
    dtype float (``1.0``) continuam válidos.
    """
    if arr.dtype.kind == "f" and arr.size:
        if not np.all(np.isfinite(arr) & (arr == np.floor(arr))):
            raise exc(f"{what} devem ser inteiros; valores como 0.7 seriam truncados em silêncio")
    return arr.astype(np.int64)


def _shape_arg(shape: Sequence[Any]) -> Tuple[int, ...]:
    """Aceita ``f(2, 3)`` e ``f((2, 3))``."""
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        return tuple(int(s) for s in shape[0])
    return tuple(int(s) for s in shape)


def _lift(x: Any, like: Optional[Tensor]) -> Tensor:
    """Escalares/arrays viram Tensor com o dtype do outro operando (evita promover
    float32 → float64 ao fazer ``t * 2.0``)."""
    if isinstance(x, Tensor):
        return x
    alvo = like.data.dtype if like is not None else None
    # escalar float com operando inteiro: usa o dtype padrão (float). Mantê-lo inteiro
    # truncaria em silêncio: int64 * 2.5 viraria int64 * 2.
    if alvo is not None and alvo.kind in "iub" and np.asarray(x).dtype.kind == "f":
        alvo = None
    return Tensor(x, dtype=alvo)


def _norm_axes(axis: Axis, ndim: int) -> Optional[Tuple[int, ...]]:
    """Normaliza eixos (inclusive negativos) para uma tupla de eixos positivos."""
    if axis is None:
        return None
    axes = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
    return tuple(int(ax) % ndim if ndim else int(ax) for ax in axes)


def _expand_reduced(
    grad: np.ndarray, shape: Tuple[int, ...], axes: Optional[Tuple[int, ...]], keepdims: bool
) -> np.ndarray:
    """Devolve ``grad`` de uma redução (sum/mean/...) ao shape original da entrada."""
    if not keepdims and axes is not None:
        for ax in sorted(axes):  # eixos positivos e crescentes: expand_dims é seguro
            grad = np.expand_dims(grad, ax)
    return np.broadcast_to(grad, shape)


def _unbroadcast(grad: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Reduz um gradiente ao ``shape`` original após broadcasting."""
    if grad.shape == shape:
        return grad
    while grad.ndim > len(shape):  # eixos extras à esquerda
        grad = grad.sum(axis=0)
    for i, (g, s) in enumerate(zip(grad.shape, shape)):
        if s == 1 and g != 1:  # eixos que eram 1 e foram expandidos
            grad = grad.sum(axis=i, keepdims=True)
    return grad.reshape(shape)


def _is_basic_index(key: Any) -> bool:
    """True se a indexação só usa int/slice/Ellipsis/None (sem índices repetidos)."""
    items = key if isinstance(key, tuple) else (key,)
    return all(k is None or k is Ellipsis or isinstance(k, (slice, int, np.integer)) for k in items)


def _normalize_key(key: Any) -> Any:
    """Converte Tensors usados como índice em ndarray (bool → máscara, resto → int)."""

    def conv(k: Any) -> Any:
        if isinstance(k, (Tensor, list)):
            arr = k.data if isinstance(k, Tensor) else np.asarray(k)
            if arr.dtype == bool or arr.dtype.kind in "iu":
                return arr
            if arr.dtype.kind == "f":
                return _to_int_array(arr, IndexError, "índices")
        return k

    if isinstance(key, tuple):
        return tuple(conv(k) for k in key)
    return conv(key)


class _HookHandle:
    """Devolvido por ``register_hook``: ``handle.remove()`` desfaz o registro."""

    def __init__(self, hooks: List[Callable], fn: Callable) -> None:
        self._hooks = hooks
        self._fn = fn

    def remove(self) -> None:
        if self._fn in self._hooks:
            self._hooks.remove(self._fn)


# ====================================================================== Tensor


class Tensor:
    """Array denso (NumPy) com rastreamento opcional de gradiente.

    Atributos principais:
        data: ``np.ndarray`` com os valores.
        grad: gradiente acumulado (``np.ndarray``), preenchido nas folhas por
            ``backward()`` (e em não-folhas que chamaram ``retain_grad()``).
        requires_grad: se True, operações sobre o tensor entram na fita.

    Observação: ``==`` mantém a semântica de identidade do Python (tensores são
    hasháveis); para comparação elemento a elemento use ``eq``/``ne``.
    """

    __slots__ = (
        "data",
        "grad",
        "requires_grad",
        "_ctx",
        "_name",
        "_retain_grad",
        "_hooks",
        "__weakref__",
    )

    # ``ndarray (op) Tensor`` delega ao Tensor: np.ones(3) * t devolve Tensor
    __array_ufunc__ = None

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        _ctx: Optional[Function] = None,
        name: str = "",
        dtype: DTypeLike = None,
    ) -> None:
        self.data: np.ndarray = _as_array(data, dtype)
        if requires_grad and self.data.dtype.kind != "f":
            raise TypeError(
                f"apenas tensores de ponto flutuante podem exigir gradiente (dtype={self.data.dtype})"
            )
        self.grad: Optional[np.ndarray] = None
        self.requires_grad: bool = bool(requires_grad)
        self._ctx = _ctx
        self._name = name
        self._retain_grad = False
        self._hooks: Optional[List[Callable]] = None

    # -------------------------------------------------------------- criação
    @staticmethod
    def zeros(*shape: Any, requires_grad: bool = False, dtype: DTypeLike = None) -> Tensor:
        return zeros(*shape, requires_grad=requires_grad, dtype=dtype)

    @staticmethod
    def ones(*shape: Any, requires_grad: bool = False, dtype: DTypeLike = None) -> Tensor:
        return ones(*shape, requires_grad=requires_grad, dtype=dtype)

    @staticmethod
    def randn(
        *shape: Any,
        requires_grad: bool = False,
        rng: Optional[np.random.Generator] = None,
        dtype: DTypeLike = None,
    ) -> Tensor:
        return randn(*shape, requires_grad=requires_grad, rng=rng, dtype=dtype)

    @staticmethod
    def from_numpy(arr: np.ndarray, requires_grad: bool = False) -> Tensor:
        return Tensor(np.asarray(arr), requires_grad=requires_grad)

    # ------------------------------------------------------------ atributos
    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def T(self) -> Tensor:
        return self.transpose()

    @property
    def is_leaf(self) -> bool:
        """True para tensores criados pelo usuário (sem operação de origem)."""
        return self._ctx is None

    @property
    def grad_fn(self) -> Optional[Function]:
        """Nó da fita que produziu este tensor (None para folhas)."""
        return self._ctx

    def size(self, dim: Optional[int] = None) -> Union[Tuple[int, ...], int]:
        """Shape (como ``torch.Tensor.size``) ou o tamanho de uma dimensão."""
        return self.data.shape if dim is None else self.data.shape[dim]

    def numel(self) -> int:
        return int(self.data.size)

    def numpy(self) -> np.ndarray:
        return self.data

    def tolist(self) -> Any:
        return self.data.tolist()

    def item(self) -> float:
        if self.data.size != 1:
            raise ValueError(f"item() só vale para tensores com 1 elemento; shape={self.shape}")
        return self.data.reshape(-1)[0].item()

    def detach(self) -> Tensor:
        """Cópia dos dados fora da fita."""
        return Tensor(self.data.copy(), requires_grad=False, dtype=self.data.dtype)

    def clone(self) -> Tensor:
        """Cópia dos dados que permanece conectada à fita (como no PyTorch)."""
        return Clone.apply(self)

    def astype(self, dtype: DTypeLike) -> Tensor:
        """Converte o dtype (o gradiente volta convertido para o dtype original)."""
        if np.dtype(dtype) == self.data.dtype:
            return self
        return Cast.apply(self, np.dtype(dtype))

    def float(self) -> Tensor:
        return self.astype(np.float32)

    def double(self) -> Tensor:
        return self.astype(np.float64)

    def zero_grad(self) -> None:
        self.grad = None

    def requires_grad_(self, requires_grad: bool = True) -> Tensor:
        """Liga/desliga ``requires_grad`` in-place (apenas em folhas)."""
        if not self.is_leaf:
            raise RuntimeError("requires_grad_ só pode ser alterado em tensores folha")
        if requires_grad and self.data.dtype.kind != "f":
            raise TypeError("apenas tensores de ponto flutuante podem exigir gradiente")
        self.requires_grad = bool(requires_grad)
        return self

    def retain_grad(self) -> Tensor:
        """Faz um tensor intermediário também guardar ``.grad`` no backward."""
        if not self.requires_grad:
            raise RuntimeError("retain_grad() exige requires_grad=True")
        self._retain_grad = True
        return self

    def register_hook(self, hook: Callable[[np.ndarray], Optional[ArrayLike]]) -> _HookHandle:
        """Registra ``hook(grad)`` chamado no backward; pode devolver um gradiente novo."""
        if not self.requires_grad:
            raise RuntimeError("register_hook exige requires_grad=True")
        if self._hooks is None:
            self._hooks = []
        self._hooks.append(hook)
        return _HookHandle(self._hooks, hook)

    # ------------------------------------------------------------- autograd
    def backward(self, grad: Optional[ArrayLike] = None) -> None:
        """Propagação reversa a partir deste tensor (escalar ou com ``grad`` externo).

        Os gradientes são **acumulados** em ``.grad``: zere-os entre passos de
        treino (``optimizer.zero_grad()``).
        """
        if not self.requires_grad:
            return
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError(
                    f"backward() sem grad só é válido para tensores escalares; shape={self.shape}"
                )
            grad_arr = np.ones_like(self.data)
        else:
            grad_arr = _as_array(grad, self.data.dtype)
            if grad_arr.shape != self.data.shape:
                if grad_arr.size != 1 or self.data.size != 1:
                    raise ValueError(
                        f"backward: grad com shape {grad_arr.shape} não bate com a saída "
                        f"{self.data.shape} (o broadcast não é feito em silêncio)"
                    )
                grad_arr = grad_arr.reshape(self.data.shape)
        _run_backward(self, grad_arr, accumulate=True)

    # ---------------------------------------------------------- python data
    def __repr__(self) -> str:
        extras = []
        if self._ctx is not None:
            extras.append(f"grad_fn=<{type(self._ctx).__name__}>")
        elif self.requires_grad:
            extras.append("requires_grad=True")
        if self.data.dtype != _DEFAULT_DTYPE:
            extras.append(f"dtype={self.data.dtype}")
        if self._name:
            extras.append(f"name={self._name!r}")
        body = np.array2string(self.data, precision=4, separator=", ", prefix="Tensor(")
        return "Tensor(" + body + "".join(", " + e for e in extras) + ")"

    def __format__(self, spec: str) -> str:
        if spec and self.data.size == 1:
            return format(self.item(), spec)
        return format(repr(self), spec)

    def __len__(self) -> int:
        if self.data.ndim == 0:
            raise TypeError("len() de tensor 0-d")
        return self.data.shape[0]

    def __iter__(self) -> Iterator[Tensor]:
        if self.data.ndim == 0:
            raise TypeError("iteração sobre tensor 0-d")
        return (self[i] for i in range(self.data.shape[0]))

    def __bool__(self) -> bool:
        if self.data.size != 1:
            raise ValueError(
                "o valor verdade de um tensor com mais de um elemento é ambíguo; "
                "use .any()/.all() em .data"
            )
        return bool(self.data.reshape(-1)[0])

    def __float__(self) -> float:
        return float(self.item())

    def __int__(self) -> int:
        return int(self.item())

    def __array__(self, dtype: Any = None, copy: Optional[bool] = None) -> np.ndarray:
        arr = self.data
        if dtype is not None and arr.dtype != np.dtype(dtype):
            return arr.astype(dtype)
        return arr.copy() if copy else arr

    # ------------------------------------------------------------ aritmética
    def __add__(self, other: ArrayLike) -> Tensor:
        return Add.apply(self, _lift(other, self))

    def __radd__(self, other: ArrayLike) -> Tensor:
        return Add.apply(self, _lift(other, self))

    def __sub__(self, other: ArrayLike) -> Tensor:
        return Sub.apply(self, _lift(other, self))

    def __rsub__(self, other: ArrayLike) -> Tensor:
        return Sub.apply(_lift(other, self), self)

    def __mul__(self, other: ArrayLike) -> Tensor:
        return Mul.apply(self, _lift(other, self))

    def __rmul__(self, other: ArrayLike) -> Tensor:
        return Mul.apply(self, _lift(other, self))

    def __truediv__(self, other: ArrayLike) -> Tensor:
        return Div.apply(self, _lift(other, self))

    def __rtruediv__(self, other: ArrayLike) -> Tensor:
        return Div.apply(_lift(other, self), self)

    def __neg__(self) -> Tensor:
        return Neg.apply(self)

    def __abs__(self) -> Tensor:
        return Abs.apply(self)

    def __pow__(self, other: ArrayLike) -> Tensor:
        return Pow.apply(self, _lift(other, self))

    def __rpow__(self, other: ArrayLike) -> Tensor:
        return Pow.apply(_lift(other, self), self)

    def __matmul__(self, other: ArrayLike) -> Tensor:
        return MatMul.apply(self, _lift(other, self))

    def __rmatmul__(self, other: ArrayLike) -> Tensor:
        return MatMul.apply(_lift(other, self), self)

    def __getitem__(self, key: Any) -> Tensor:
        return Slice.apply(self, _normalize_key(key))

    # ---------------------------------------------- comparações (sem gradiente)
    def __lt__(self, other: ArrayLike) -> Tensor:
        return Tensor(self.data < _cmp_operand(self, other), dtype=bool)

    def __le__(self, other: ArrayLike) -> Tensor:
        return Tensor(self.data <= _cmp_operand(self, other), dtype=bool)

    def __gt__(self, other: ArrayLike) -> Tensor:
        return Tensor(self.data > _cmp_operand(self, other), dtype=bool)

    def __ge__(self, other: ArrayLike) -> Tensor:
        return Tensor(self.data >= _cmp_operand(self, other), dtype=bool)

    def eq(self, other: ArrayLike) -> Tensor:
        """Igualdade elemento a elemento (tensor bool, sem gradiente)."""
        return Tensor(self.data == _cmp_operand(self, other), dtype=bool)

    def ne(self, other: ArrayLike) -> Tensor:
        """Diferença elemento a elemento (tensor bool, sem gradiente)."""
        return Tensor(self.data != _cmp_operand(self, other), dtype=bool)

    # -------------------------------------------------------------- reduções
    def sum(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        return Sum.apply(self, axis, keepdims)

    def mean(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        return Mean.apply(self, axis, keepdims)

    def max(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        return Max.apply(self, axis, keepdims)

    def min(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        return -Max.apply(-self, axis, keepdims)

    def var(self, axis: Axis = None, keepdims: bool = False, ddof: int = 0) -> Tensor:
        """Variância (``ddof=0``: populacional, como NumPy; ``ddof=1``: amostral)."""
        axes = _norm_axes(axis, self.ndim)
        n = self.data.size if axes is None else int(np.prod([self.shape[a] for a in axes]))
        if n - ddof <= 0:
            raise ValueError(f"var: ddof={ddof} >= número de elementos reduzidos ({n})")
        d = self - self.mean(axis=axis, keepdims=True)
        return (d * d).sum(axis=axis, keepdims=keepdims) / (n - ddof)

    def std(self, axis: Axis = None, keepdims: bool = False, ddof: int = 0) -> Tensor:
        return self.var(axis=axis, keepdims=keepdims, ddof=ddof).sqrt()

    def logsumexp(self, axis: Axis = None, keepdims: bool = False) -> Tensor:
        """log(sum(exp(x))) numericamente estável."""
        return LogSumExp.apply(self, axis, keepdims)

    def argmax(self, axis: Optional[int] = None, keepdims: bool = False) -> Tensor:
        return Tensor(np.argmax(self.data, axis=axis, keepdims=keepdims), dtype=np.int64)

    def argmin(self, axis: Optional[int] = None, keepdims: bool = False) -> Tensor:
        return Tensor(np.argmin(self.data, axis=axis, keepdims=keepdims), dtype=np.int64)

    def prod(self, axis: Optional[int] = None, keepdims: bool = False) -> Tensor:
        """Produto dos elementos (gradiente exato mesmo com zeros na entrada)."""
        return Prod.apply(self, axis, keepdims)

    def cumsum(self, axis: int = 0) -> Tensor:
        """Soma acumulada ao longo de ``axis``."""
        return CumSum.apply(self, axis)

    def norm(self, ord: float = 2, axis: Axis = None, keepdims: bool = False) -> Tensor:
        """Norma p ao longo de ``axis`` (todos os elementos por padrão): 1, 2, inf ou p > 0."""
        if ord == 2:
            s = (self * self).sum(axis=axis, keepdims=keepdims)
            pos = s.data > 0  # sqrt não é diferenciável em 0: gradiente zero nesse ponto
            return where(pos, where(pos, s, 1.0).sqrt(), 0.0)
        if ord == 1:
            return self.abs().sum(axis=axis, keepdims=keepdims)
        if ord == np.inf:
            return self.abs().max(axis=axis, keepdims=keepdims)
        if ord <= 0:
            raise ValueError(f"norm: ord deve ser > 0 (ou inf); recebeu {ord}")
        s = (self.abs() ** ord).sum(axis=axis, keepdims=keepdims)
        pos = s.data > 0
        return where(pos, where(pos, s, 1.0) ** (1.0 / ord), 0.0)

    # ----------------------------------------------------------------- shape
    def reshape(self, *shape: Any) -> Tensor:
        return Reshape.apply(self, _shape_arg(shape))

    def view(self, *shape: Any) -> Tensor:
        return self.reshape(*shape)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> Tensor:
        nd = self.ndim
        if nd == 0:
            return self.reshape(1)
        s, e = start_dim % nd, end_dim % nd
        if s > e:
            raise ValueError(f"flatten: start_dim ({start_dim}) depois de end_dim ({end_dim})")
        merged = int(np.prod(self.shape[s : e + 1]))
        return self.reshape(self.shape[:s] + (merged,) + self.shape[e + 1 :])

    def squeeze(self, axis: Axis = None) -> Tensor:
        """Remove eixos de tamanho 1 (todos, ou só os indicados se forem 1)."""
        if axis is None:
            new = tuple(d for d in self.shape if d != 1)
        else:
            axes = _norm_axes(axis, self.ndim) or ()
            new = tuple(d for i, d in enumerate(self.shape) if not (i in axes and d == 1))
        return self.reshape(new)

    def unsqueeze(self, axis: int) -> Tensor:
        ax = axis % (self.ndim + 1)
        return self.reshape(self.shape[:ax] + (1,) + self.shape[ax:])

    def transpose(self, *axes: Any) -> Tensor:
        """Permuta eixos (semântica NumPy). Sem argumentos inverte a ordem."""
        if len(axes) == 0 or (len(axes) == 1 and axes[0] is None):
            return Transpose.apply(self, None)
        return Transpose.apply(self, _shape_arg(axes))

    def permute(self, *axes: Any) -> Tensor:
        return Transpose.apply(self, _shape_arg(axes))

    def split(
        self, split_size_or_sections: Union[int, Sequence[int]], axis: int = 0
    ) -> List[Tensor]:
        """Divide em pedaços de tamanho fixo (int) ou com os tamanhos dados (lista)."""
        ax = axis % self.ndim
        n = self.shape[ax]
        if isinstance(split_size_or_sections, (int, np.integer)):
            size = int(split_size_or_sections)
            if size < 1:
                raise ValueError(f"split: tamanho deve ser >= 1; recebeu {size}")
            sizes = [size] * (n // size) + ([n % size] if n % size else [])
        else:
            sizes = [int(s) for s in split_size_or_sections]
            if sum(sizes) != n or any(s < 0 for s in sizes):
                raise ValueError(f"split: tamanhos {sizes} não somam {n}")
        out, start = [], 0
        for s in sizes:
            key = [slice(None)] * self.ndim
            key[ax] = slice(start, start + s)
            out.append(self[tuple(key)])
            start += s
        return out

    def chunk(self, chunks: int, axis: int = 0) -> List[Tensor]:
        """Divide em ``chunks`` pedaços (o último pode ser menor)."""
        if chunks < 1:
            raise ValueError(f"chunk: chunks deve ser >= 1; recebeu {chunks}")
        n = self.shape[axis % self.ndim]
        return self.split(max(1, -(-n // chunks)), axis)

    def tril(self, k: int = 0) -> Tensor:
        """Zera acima da k-ésima diagonal (nas duas últimas dimensões)."""
        mask = np.tril(np.ones(self.shape[-2:], dtype=bool), k)
        return where(mask, self, 0.0)

    def triu(self, k: int = 0) -> Tensor:
        """Zera abaixo da k-ésima diagonal (nas duas últimas dimensões)."""
        mask = np.triu(np.ones(self.shape[-2:], dtype=bool), k)
        return where(mask, self, 0.0)

    def masked_fill(self, mask: ArrayLike, value: float) -> Tensor:
        """Substitui por ``value`` onde ``mask`` é verdadeira (o gradiente ali é zero)."""
        m = mask.data if isinstance(mask, Tensor) else np.asarray(mask)
        return where(m.astype(bool, copy=False), value, self)

    def flip(self, axis: Axis = None) -> Tensor:
        """Inverte a ordem ao longo de ``axis`` (todos os eixos se ``None``)."""
        return Flip.apply(self, _norm_axes(axis, self.ndim))

    def roll(self, shift: Union[int, Sequence[int]], axis: Axis = None) -> Tensor:
        """Deslocamento circular (como ``np.roll``)."""
        return Roll.apply(self, shift, axis)

    def repeat(self, *reps: Any) -> Tensor:
        """Repete o tensor inteiro ao longo de cada eixo (``torch.repeat`` / ``np.tile``)."""
        return Tile.apply(self, _shape_arg(reps))

    def gather(self, axis: int, index: ArrayLike) -> Tensor:
        """``out[i][j] = x[i][index[i][j]]`` (para ``axis=1``), como ``torch.gather``."""
        idx = _index_array(index)
        if idx.ndim != self.ndim:
            raise ValueError(f"gather: index precisa ter {self.ndim} dimensões; tem {idx.ndim}")
        ax = axis % self.ndim
        for k, (si, sx) in enumerate(zip(idx.shape, self.shape)):
            if k != ax and si > sx:
                raise ValueError(f"gather: index maior que a entrada no eixo {k} ({si} > {sx})")
        if idx.size and (idx.min() < -self.shape[ax] or idx.max() >= self.shape[ax]):
            raise IndexError(f"gather: índices fora de [0, {self.shape[ax]}) no eixo {ax}")
        return Gather.apply(self, ax, idx % self.shape[ax] if self.shape[ax] else idx)

    def index_select(self, axis: int, index: ArrayLike) -> Tensor:
        """Seleciona fatias inteiras ao longo de ``axis`` (índices podem repetir)."""
        key: List[Any] = [slice(None)] * self.ndim
        key[axis % self.ndim] = _index_array(index).reshape(-1)
        return self[tuple(key)]

    def topk(self, k: int, axis: int = -1, largest: bool = True) -> Tuple[Tensor, Tensor]:
        """Os ``k`` maiores (ou menores) valores, ordenados, e seus índices (int64)."""
        ax = axis % self.ndim
        if not 1 <= k <= self.shape[ax]:
            raise ValueError(f"topk: k deve estar em [1, {self.shape[ax]}]; recebeu {k}")
        key = -self.data if largest else self.data
        order = np.argsort(key, axis=ax, kind="stable")
        idx = np.take(order, np.arange(k), axis=ax)
        return self.gather(ax, idx), Tensor(idx, dtype=np.int64)

    def sort(self, axis: int = -1, descending: bool = False) -> Tuple[Tensor, Tensor]:
        """Valores ordenados (diferenciáveis) e a permutação usada (int64). Estável."""
        ax = axis % self.ndim
        key = -self.data if descending else self.data
        idx = np.argsort(key, axis=ax, kind="stable")
        return self.gather(ax, idx), Tensor(idx, dtype=np.int64)

    def diagonal(self) -> Tensor:
        """Diagonal principal de uma matriz 2D."""
        if self.ndim != 2:
            raise ValueError("diagonal() exige um tensor 2D")
        d = np.arange(min(self.shape))
        return self[d, d]

    def trace(self) -> Tensor:
        """Soma da diagonal principal (2D)."""
        return self.diagonal().sum()

    # --------------------------------------------- arredondamentos (sem gradiente)
    def sign(self) -> Tensor:
        return Tensor(np.sign(self.data), dtype=self.data.dtype)

    def floor(self) -> Tensor:
        return Tensor(np.floor(self.data), dtype=self.data.dtype)

    def ceil(self) -> Tensor:
        return Tensor(np.ceil(self.data), dtype=self.data.dtype)

    def round(self, decimals: int = 0) -> Tensor:
        return Tensor(np.round(self.data, decimals), dtype=self.data.dtype)

    def swapaxes(self, axis1: int, axis2: int) -> Tensor:
        """Troca dois eixos (equivale ao ``torch.transpose(dim0, dim1)``)."""
        order = list(range(self.ndim))
        a, b = axis1 % self.ndim, axis2 % self.ndim
        order[a], order[b] = order[b], order[a]
        return Transpose.apply(self, tuple(order))

    def expand(self, *shape: Any) -> Tensor:
        """Broadcast para ``shape`` (``-1`` mantém a dimensão original)."""
        target = _shape_arg(shape)
        if len(target) < self.ndim:
            raise ValueError(f"expand: shape {target} tem menos dimensões que {self.shape}")
        lead = len(target) - self.ndim
        resolved = tuple(
            self.shape[i - lead] if (s == -1 and i >= lead) else s for i, s in enumerate(target)
        )
        return Expand.apply(self, resolved)

    # ------------------------------------------------------- elemento a elemento
    def relu(self) -> Tensor:
        return ReLU.apply(self)

    def exp(self) -> Tensor:
        return Exp.apply(self)

    def log(self) -> Tensor:
        return Log.apply(self)

    def tanh(self) -> Tensor:
        return Tanh.apply(self)

    def sigmoid(self) -> Tensor:
        return Sigmoid.apply(self)

    def sqrt(self) -> Tensor:
        return Sqrt.apply(self)

    def sin(self) -> Tensor:
        return Sin.apply(self)

    def cos(self) -> Tensor:
        return Cos.apply(self)

    def tan(self) -> Tensor:
        return Tan.apply(self)

    def log1p(self) -> Tensor:
        """log(1 + x), preciso para x pequeno."""
        return Log1p.apply(self)

    def expm1(self) -> Tensor:
        """exp(x) - 1, preciso para x pequeno."""
        return Expm1.apply(self)

    def square(self) -> Tensor:
        return self * self

    def abs(self) -> Tensor:
        return Abs.apply(self)

    def clamp(self, min: Optional[float] = None, max: Optional[float] = None) -> Tensor:
        if min is None and max is None:
            raise ValueError("clamp exige min e/ou max")
        return Clamp.apply(self, min, max)

    clip = clamp

    def softmax(self, axis: int = -1) -> Tensor:
        return Softmax.apply(self, axis)

    def log_softmax(self, axis: int = -1) -> Tensor:
        return LogSoftmax.apply(self, axis)

    def maximum(self, other: ArrayLike) -> Tensor:
        return Maximum.apply(self, _lift(other, self))

    def minimum(self, other: ArrayLike) -> Tensor:
        return Minimum.apply(self, _lift(other, self))

    def pow(self, exponent: ArrayLike) -> Tensor:
        return self**exponent

    def matmul(self, other: ArrayLike) -> Tensor:
        return self @ other


# =================================================================== engine


def _graph_parents(node: Tensor) -> List[Tensor]:
    ctx = node._ctx
    if ctx is None:
        return []
    return [p for p in ctx.parents if p.requires_grad]


def _topo_order(root: Tensor) -> List[Tensor]:
    """DFS pós-ordem **iterativa** (mesma ordem da versão recursiva, mas sem
    ``RecursionError`` em grafos profundos como RNNs longas)."""
    order: List[Tensor] = []
    visited: Set[int] = {id(root)}
    stack: List[Tuple[Tensor, Iterator[Tensor]]] = [(root, iter(_graph_parents(root)))]
    while stack:
        node, parents = stack[-1]
        for parent in parents:
            pid = id(parent)
            if pid not in visited:
                visited.add(pid)
                stack.append((parent, iter(_graph_parents(parent))))
                break
        else:
            stack.pop()
            order.append(node)
    return order


def _run_backward(
    root: Tensor,
    grad: np.ndarray,
    accumulate: bool = True,
    capture: Optional[Set[int]] = None,
) -> Dict[int, np.ndarray]:
    """Motor do autograd: propaga ``grad`` de ``root`` até as folhas.

    ``accumulate``: acumula em ``.grad`` (folhas e ``retain_grad``).
    ``capture``: ids de tensores cujo gradiente total deve ser devolvido.
    """
    grads: Dict[int, np.ndarray] = {id(root): grad}
    captured: Dict[int, np.ndarray] = {}
    for node in reversed(_topo_order(root)):
        nid = id(node)
        g = grads.pop(nid, None)
        if g is None:
            continue
        if node._hooks:
            for hook in list(node._hooks):
                res = hook(g)
                if res is not None:
                    g = _as_array(res, g.dtype)
        if capture is not None and nid in capture:
            captured[nid] = g
        if accumulate and (node._ctx is None or node._retain_grad):
            node.grad = g.copy() if node.grad is None else node.grad + g
        ctx = node._ctx
        if ctx is None:
            continue
        parent_grads = ctx.backward(g)
        if not isinstance(parent_grads, tuple):
            parent_grads = (parent_grads,)
        if len(parent_grads) != len(ctx.parents):
            raise RuntimeError(
                f"{type(ctx).__name__}.backward devolveu {len(parent_grads)} gradiente(s) "
                f"para {len(ctx.parents)} entrada(s)"
            )
        if _ANOMALY_ENABLED:
            _check_backward_finite(ctx, parent_grads)
        for parent, pg in zip(ctx.parents, parent_grads):
            if pg is None or not parent.requires_grad:
                continue
            pg = _unbroadcast(np.asarray(pg), parent.data.shape)
            if pg.dtype != parent.data.dtype:
                pg = pg.astype(parent.data.dtype)
            pid = id(parent)
            prev = grads.get(pid)
            grads[pid] = pg if prev is None else prev + pg
    return captured


# ================================================================= Function


class Function:
    """Nó da fita de autograd.

    Para criar uma operação nova, implemente:

    * ``apply`` (classmethod): calcula o forward com NumPy, cria o contexto
      ``ctx = cls(*tensores_de_entrada)``, guarda o necessário com
      ``ctx.save_for_backward(...)`` e devolve ``_wrap(saida, ctx, entradas)``;
    * ``backward(grad)``: recebe dL/dsaída e devolve uma tupla com dL/dentrada
      para cada tensor de entrada (``None`` quando não houver gradiente).

    ``ctx.needs_input_grad[i]`` diz se a i-ésima entrada precisa de gradiente
    (permite pular contas desnecessárias).
    """

    parents: Tuple[Tensor, ...]
    saved: Tuple[Any, ...]
    needs_input_grad: Tuple[bool, ...]

    def __init__(self, *parents: Tensor) -> None:
        self.parents = parents
        self.saved = ()
        self.needs_input_grad = tuple(p.requires_grad for p in parents)

    def save_for_backward(self, *values: Any) -> None:
        self.saved = values

    @classmethod
    def apply(cls, *args: Any, **kwargs: Any) -> Tensor:
        raise NotImplementedError

    def backward(self, grad: np.ndarray) -> Any:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{type(self).__name__}>"


def _requires(*tensors: Tensor) -> bool:
    return any(t.requires_grad for t in tensors)


def _wrap(data: Any, ctx: Optional[Function], parents: Sequence[Tensor]) -> Tensor:
    """Embrulha a saída de um forward: liga à fita se alguma entrada exigir grad."""
    rg = _GRAD_ENABLED and _requires(*parents)
    arr = np.asarray(data)
    dtype = arr.dtype if arr.dtype.kind == "f" else None
    if _ANOMALY_ENABLED and rg and ctx is not None:
        ctx._forward_stack = traceback.format_stack()[:-2]  # sem _wrap/apply
        if _ANOMALY_CHECK_FORWARD and arr.dtype.kind == "f" and not np.isfinite(arr).all():
            raise RuntimeError(
                f"detect_anomaly: {type(ctx).__name__} produziu NaN/Inf no forward. "
                f"A operação foi criada em:\n{_forward_trace(ctx)}"
            )
    return Tensor(arr, requires_grad=rg, _ctx=ctx if rg else None, dtype=dtype)


# ------------------------------------------------------------------ binárias


class Add(Function):
    @classmethod
    def apply(cls, a: Tensor, b: Tensor) -> Tensor:
        return _wrap(a.data + b.data, cls(a, b), (a, b))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return grad, grad


class Sub(Function):
    @classmethod
    def apply(cls, a: Tensor, b: Tensor) -> Tensor:
        return _wrap(a.data - b.data, cls(a, b), (a, b))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return grad, -grad


class Mul(Function):
    @classmethod
    def apply(cls, a: Tensor, b: Tensor) -> Tensor:
        ctx = cls(a, b)
        ctx.save_for_backward(a.data, b.data)
        return _wrap(a.data * b.data, ctx, (a, b))

    def backward(self, grad: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        a, b = self.saved
        ga = grad * b if self.needs_input_grad[0] else None
        gb = grad * a if self.needs_input_grad[1] else None
        return ga, gb


class Div(Function):
    @classmethod
    def apply(cls, a: Tensor, b: Tensor) -> Tensor:
        ctx = cls(a, b)
        ctx.save_for_backward(a.data, b.data)
        return _wrap(a.data / b.data, ctx, (a, b))

    def backward(self, grad: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        a, b = self.saved
        ga = grad / b if self.needs_input_grad[0] else None
        gb = -grad * a / (b**2) if self.needs_input_grad[1] else None
        return ga, gb


class Pow(Function):
    @classmethod
    def apply(cls, a: Tensor, b: Tensor) -> Tensor:
        ctx = cls(a, b)
        ctx.save_for_backward(a.data, b.data)
        return _wrap(a.data**b.data, ctx, (a, b))

    def backward(self, grad: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        a, b = self.saved
        ga = gb = None
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.needs_input_grad[0]:
                ga = grad * b * np.power(a, b - 1)
            if self.needs_input_grad[1]:
                # d(a^b)/db = a^b · ln(a). Como no PyTorch: 0 onde a = 0 e b >= 0; para a < 0
                # o logaritmo é indefinido e o gradiente é NaN (em vez de um 0 silencioso).
                gb = grad * np.where((a == 0) & (b >= 0), 0.0, np.power(a, b) * np.log(a))
        return ga, gb


class MatMul(Function):
    """Produto matricial com broadcasting de lote e vetores 1-D (como ``np.matmul``)."""

    @classmethod
    def apply(cls, a: Tensor, b: Tensor) -> Tensor:
        if a.data.ndim == 0 or b.data.ndim == 0:
            raise ValueError("matmul não aceita escalares (use *)")
        ctx = cls(a, b)
        ctx.save_for_backward(a.data, b.data)
        return _wrap(a.data @ b.data, ctx, (a, b))

    def backward(self, grad: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        a, b = self.saved
        a2 = a[None, :] if a.ndim == 1 else a
        b2 = b[:, None] if b.ndim == 1 else b
        if a.ndim == 1 and b.ndim == 1:
            g2 = np.reshape(grad, (1, 1))
        elif a.ndim == 1:
            g2 = np.expand_dims(grad, -2)
        elif b.ndim == 1:
            g2 = np.expand_dims(grad, -1)
        else:
            g2 = grad
        ga = gb = None
        if self.needs_input_grad[0]:
            ga = g2 @ np.swapaxes(b2, -1, -2)
            if a.ndim == 1:
                ga = ga[..., 0, :]
        if self.needs_input_grad[1]:
            gb = np.swapaxes(a2, -1, -2) @ g2
            if b.ndim == 1:
                gb = gb[..., 0]
        return ga, gb


class Maximum(Function):
    """max elemento a elemento; em empates o gradiente é dividido igualmente."""

    @classmethod
    def apply(cls, a: Tensor, b: Tensor) -> Tensor:
        ctx = cls(a, b)
        ctx.save_for_backward(a.data, b.data)
        return _wrap(np.maximum(a.data, b.data), ctx, (a, b))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a, b = self.saved
        tie = 0.5 * (a == b)
        return grad * ((a > b) + tie), grad * ((b > a) + tie)


class Minimum(Function):
    """min elemento a elemento; em empates o gradiente é dividido igualmente."""

    @classmethod
    def apply(cls, a: Tensor, b: Tensor) -> Tensor:
        ctx = cls(a, b)
        ctx.save_for_backward(a.data, b.data)
        return _wrap(np.minimum(a.data, b.data), ctx, (a, b))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a, b = self.saved
        tie = 0.5 * (a == b)
        return grad * ((a < b) + tie), grad * ((b < a) + tie)


class Where(Function):
    """``where(cond, a, b)``: o gradiente vai para ``a`` onde cond, senão para ``b``."""

    @classmethod
    def apply(cls, cond: np.ndarray, a: Tensor, b: Tensor) -> Tensor:
        ctx = cls(a, b)
        ctx.save_for_backward(cond)
        return _wrap(np.where(cond, a.data, b.data), ctx, (a, b))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        (cond,) = self.saved
        zero = np.zeros((), dtype=grad.dtype)
        return np.where(cond, grad, zero), np.where(cond, zero, grad)


# ------------------------------------------------------------------ unárias


class Neg(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        return _wrap(-a.data, cls(a), (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        return (-grad,)


class Clone(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        return _wrap(a.data.copy(), cls(a), (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        return (grad,)


class Cast(Function):
    @classmethod
    def apply(cls, a: Tensor, dtype: np.dtype) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(a.data.dtype)
        out = a.data.astype(dtype)
        rg = _GRAD_ENABLED and a.requires_grad and out.dtype.kind == "f"
        return Tensor(out, requires_grad=rg, _ctx=ctx if rg else None, dtype=out.dtype)

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (src,) = self.saved
        return (grad.astype(src),)


class ReLU(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(a.data)
        return _wrap(np.maximum(a.data, 0.0), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (x,) = self.saved
        return (grad * (x > 0),)


class Exp(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        ctx = cls(a)
        out = np.exp(a.data)
        ctx.save_for_backward(out)
        return _wrap(out, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (out,) = self.saved
        return (grad * out,)


class Log(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(a.data)
        return _wrap(np.log(a.data), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (x,) = self.saved
        return (grad / x,)


class Tanh(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        ctx = cls(a)
        out = np.tanh(a.data)
        ctx.save_for_backward(out)
        return _wrap(out, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (out,) = self.saved
        return (grad * (1.0 - out * out),)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Sigmoide estável (exp só de valores <= 0: sem overflow)."""
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


class Sigmoid(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        ctx = cls(a)
        out = _sigmoid(a.data).astype(a.data.dtype, copy=False)
        ctx.save_for_backward(out)
        return _wrap(out, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (out,) = self.saved
        return (grad * out * (1.0 - out),)


class Sqrt(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        ctx = cls(a)
        out = np.sqrt(a.data)
        ctx.save_for_backward(out)
        return _wrap(out, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (out,) = self.saved
        with np.errstate(divide="ignore", invalid="ignore"):
            return (grad / (2.0 * out),)


class Abs(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(a.data)
        return _wrap(np.abs(a.data), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (x,) = self.saved
        return (grad * np.sign(x),)


class Clamp(Function):
    """Satura em [min, max]; o gradiente passa onde min <= x <= max (como PyTorch)."""

    @classmethod
    def apply(cls, a: Tensor, lo: Optional[float], hi: Optional[float]) -> Tensor:
        ctx = cls(a)
        x = a.data
        mask = np.ones(x.shape, dtype=bool)
        if lo is not None:
            mask &= x >= lo
        if hi is not None:
            mask &= x <= hi
        ctx.save_for_backward(mask)
        return _wrap(np.clip(x, lo, hi), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (mask,) = self.saved
        return (grad * mask,)


# ---------------------------------------------------------------- reduções


class Sum(Function):
    @classmethod
    def apply(cls, a: Tensor, axis: Axis, keepdims: bool) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(a.data.shape, _norm_axes(axis, a.data.ndim), keepdims)
        return _wrap(a.data.sum(axis=axis, keepdims=keepdims), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        shape, axes, keepdims = self.saved
        return (_expand_reduced(grad, shape, axes, keepdims).copy(),)


class Mean(Function):
    @classmethod
    def apply(cls, a: Tensor, axis: Axis, keepdims: bool) -> Tensor:
        ctx = cls(a)
        axes = _norm_axes(axis, a.data.ndim)
        if axes is None:
            n = a.data.size
        else:
            n = 1
            for ax in axes:
                n *= a.data.shape[ax]
        ctx.save_for_backward(a.data.shape, axes, keepdims, n)
        return _wrap(a.data.mean(axis=axis, keepdims=keepdims), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        shape, axes, keepdims, n = self.saved
        return (_expand_reduced(grad, shape, axes, keepdims) / n,)


class Max(Function):
    """Máximo ao longo de eixos; empates dividem o gradiente igualmente."""

    @classmethod
    def apply(cls, a: Tensor, axis: Axis, keepdims: bool) -> Tensor:
        ctx = cls(a)
        axes = _norm_axes(axis, a.data.ndim)
        out = a.data.max(axis=axes, keepdims=True)
        ctx.save_for_backward(a.data, out, axes, keepdims)
        if not keepdims:
            # axis=None → escalar (shape ()), igual ao NumPy/PyTorch
            out = out.reshape(()) if axes is None else np.squeeze(out, axis=axes)
        return _wrap(out, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        x, out_keep, axes, keepdims = self.saved
        if not keepdims and axes is not None:
            grad = np.expand_dims(grad, axes)
        mask = (x == out_keep).astype(grad.dtype)
        mask = mask / np.maximum(mask.sum(axis=axes, keepdims=True), 1.0)
        return (grad * mask,)


class LogSumExp(Function):
    @classmethod
    def apply(cls, a: Tensor, axis: Axis, keepdims: bool) -> Tensor:
        ctx = cls(a)
        x = a.data
        axes = _norm_axes(axis, x.ndim)
        m = x.max(axis=axes, keepdims=True)
        m = np.where(np.isfinite(m), m, 0.0)
        out_keep = m + np.log(np.exp(x - m).sum(axis=axes, keepdims=True))
        ctx.save_for_backward(np.exp(x - out_keep), axes, keepdims)
        out = out_keep
        if not keepdims:
            out = out_keep.reshape(()) if axes is None else np.squeeze(out_keep, axis=axes)
        return _wrap(out, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        soft, axes, keepdims = self.saved
        return (_expand_reduced(grad, soft.shape, axes, keepdims) * soft,)


class Softmax(Function):
    @classmethod
    def apply(cls, a: Tensor, axis: int) -> Tensor:
        ctx = cls(a)
        x = a.data
        e = np.exp(x - x.max(axis=axis, keepdims=True))
        s = e / e.sum(axis=axis, keepdims=True)
        ctx.save_for_backward(s, axis)
        return _wrap(s, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        s, axis = self.saved
        # Jacobiano: diag(s) - s sᵀ  ⇒  s * (g - sum(g * s))
        dot = (grad * s).sum(axis=axis, keepdims=True)
        return (s * (grad - dot),)


class LogSoftmax(Function):
    @classmethod
    def apply(cls, a: Tensor, axis: int) -> Tensor:
        ctx = cls(a)
        x = a.data
        shift = x - x.max(axis=axis, keepdims=True)
        out = shift - np.log(np.exp(shift).sum(axis=axis, keepdims=True))
        ctx.save_for_backward(out, axis)
        return _wrap(out, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        out, axis = self.saved
        return (grad - np.exp(out) * grad.sum(axis=axis, keepdims=True),)


# -------------------------------------------------------------------- shape


class Reshape(Function):
    @classmethod
    def apply(cls, a: Tensor, shape: Tuple[int, ...]) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(a.data.shape)
        return _wrap(a.data.reshape(shape), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (orig,) = self.saved
        return (grad.reshape(orig),)


class Transpose(Function):
    @classmethod
    def apply(cls, a: Tensor, axes: Optional[Sequence[int]]) -> Tensor:
        ctx = cls(a)
        if axes is None:
            axes_t = tuple(range(a.ndim - 1, -1, -1))
        else:
            axes_t = tuple(int(ax) % a.ndim for ax in axes)
            if sorted(axes_t) != list(range(a.ndim)):
                raise ValueError(f"permutação de eixos inválida {tuple(axes)} para shape {a.shape}")
        ctx.save_for_backward(axes_t)
        return _wrap(a.data.transpose(axes_t), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (axes_t,) = self.saved
        inv = [0] * len(axes_t)
        for i, ax in enumerate(axes_t):
            inv[ax] = i
        return (grad.transpose(inv),)


class Expand(Function):
    @classmethod
    def apply(cls, a: Tensor, shape: Tuple[int, ...]) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(a.data.shape)
        return _wrap(np.broadcast_to(a.data, shape).copy(), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (orig,) = self.saved
        return (_unbroadcast(grad, orig),)


class Slice(Function):
    @classmethod
    def apply(cls, a: Tensor, key: Any) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(a.data.shape, key)
        return _wrap(a.data[key], ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        shape, key = self.saved
        out = np.zeros(shape, dtype=grad.dtype)
        if _is_basic_index(key):
            out[key] = grad  # índices básicos nunca se repetem: atribuição direta
        else:
            # add.at (e não out[key] = grad) soma índices repetidos, ex.: x[[0, 0]]
            np.add.at(out, key, grad)
        return (out,)


class Concat(Function):
    @classmethod
    def apply(cls, tensors: Sequence[Tensor], axis: int) -> Tensor:
        ctx = cls(*tensors)
        ctx.save_for_backward([t.data.shape[axis] for t in tensors], axis)
        return _wrap(np.concatenate([t.data for t in tensors], axis=axis), ctx, tuple(tensors))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray, ...]:
        sizes, axis = self.saved
        return tuple(np.split(grad, np.cumsum(sizes)[:-1], axis=axis))


class Stack(Function):
    @classmethod
    def apply(cls, tensors: Sequence[Tensor], axis: int) -> Tensor:
        ctx = cls(*tensors)
        ctx.save_for_backward(axis)
        return _wrap(np.stack([t.data for t in tensors], axis=axis), ctx, tuple(tensors))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray, ...]:
        (axis,) = self.saved
        return tuple(np.take(grad, i, axis=axis) for i in range(grad.shape[axis]))


def _prod_except_self(a: np.ndarray) -> np.ndarray:
    """Para cada posição do último eixo, o produto de todos os **outros** elementos
    (prefixo × sufixo exclusivos): sem divisão, logo exato mesmo com zeros."""
    ones = np.ones(a.shape[:-1] + (1,), dtype=a.dtype)
    left = np.concatenate([ones, np.cumprod(a, axis=-1)[..., :-1]], axis=-1)
    rev = a[..., ::-1]
    right = np.concatenate([ones, np.cumprod(rev, axis=-1)[..., :-1]], axis=-1)[..., ::-1]
    return left * right


class Prod(Function):
    @classmethod
    def apply(cls, a: Tensor, axis: Optional[int], keepdims: bool) -> Tensor:
        ctx = cls(a)
        x = a.data
        ax = None if axis is None else (int(axis) % x.ndim if x.ndim else int(axis))
        out = np.prod(x, axis=ax, keepdims=True)
        ctx.save_for_backward(x, ax, keepdims)
        if not keepdims:
            out = out.reshape(()) if ax is None else np.squeeze(out, axis=ax)
        return _wrap(out, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        x, ax, keepdims = self.saved
        if ax is None:
            others = _prod_except_self(x.reshape(1, -1))[0].reshape(x.shape)
            return (np.broadcast_to(grad, x.shape) * others,)
        others = np.moveaxis(_prod_except_self(np.moveaxis(x, ax, -1)), -1, ax)
        g = grad if keepdims else np.expand_dims(grad, ax)
        return (g * others,)


class CumSum(Function):
    @classmethod
    def apply(cls, a: Tensor, axis: int) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(axis)
        return _wrap(np.cumsum(a.data, axis=axis), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (axis,) = self.saved
        # cada x_i contribui para todas as somas a partir de i: soma acumulada reversa
        return (np.flip(np.cumsum(np.flip(grad, axis), axis=axis), axis),)


# --------------------------------------------------- trigonometria / log-exp


class Sin(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(a.data)
        return _wrap(np.sin(a.data), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (x,) = self.saved
        return (grad * np.cos(x),)


class Cos(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(a.data)
        return _wrap(np.cos(a.data), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (x,) = self.saved
        return (-grad * np.sin(x),)


class Tan(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        ctx = cls(a)
        out = np.tan(a.data)
        ctx.save_for_backward(out)
        return _wrap(out, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (out,) = self.saved
        return (grad * (1.0 + out * out),)


class Log1p(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(a.data)
        return _wrap(np.log1p(a.data), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (x,) = self.saved
        return (grad / (1.0 + x),)


class Expm1(Function):
    @classmethod
    def apply(cls, a: Tensor) -> Tensor:
        ctx = cls(a)
        out = np.expm1(a.data)
        ctx.save_for_backward(out)
        return _wrap(out, ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (out,) = self.saved
        return (grad * (out + 1.0),)


# ------------------------------------------------- reordenação e indexação


def _index_array(index: Any) -> np.ndarray:
    arr = index.data if isinstance(index, Tensor) else np.asarray(index)
    if arr.dtype.kind not in "iuf":
        raise TypeError(f"índices devem ser inteiros; recebeu dtype={arr.dtype}")
    return _to_int_array(arr, IndexError, "índices")


class Flip(Function):
    @classmethod
    def apply(cls, a: Tensor, axes: Optional[Tuple[int, ...]]) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(axes)
        return _wrap(np.flip(a.data, axis=axes).copy(), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        (axes,) = self.saved
        return (np.flip(grad, axis=axes).copy(),)


class Roll(Function):
    @classmethod
    def apply(cls, a: Tensor, shift: Union[int, Sequence[int]], axis: Axis) -> Tensor:
        ctx = cls(a)
        ctx.save_for_backward(shift, axis)
        return _wrap(np.roll(a.data, shift, axis=axis), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        shift, axis = self.saved
        back = tuple(-s for s in shift) if isinstance(shift, (tuple, list)) else -shift
        return (np.roll(grad, back, axis=axis),)


class Tile(Function):
    """``np.tile``: o gradiente soma as contribuições de todas as cópias."""

    @classmethod
    def apply(cls, a: Tensor, reps: Tuple[int, ...]) -> Tensor:
        ctx = cls(a)
        x = a.data
        nd = max(len(reps), x.ndim)
        reps_full = (1,) * (nd - len(reps)) + tuple(reps)
        shape_full = (1,) * (nd - x.ndim) + x.shape
        ctx.save_for_backward(x.shape, reps_full, shape_full)
        return _wrap(np.tile(x, reps_full), ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        orig, reps, shape = self.saved
        interleaved = [d for pair in zip(reps, shape) for d in pair]  # (r0, s0, r1, s1, ...)
        summed = grad.reshape(interleaved).sum(axis=tuple(range(0, 2 * len(reps), 2)))
        return (summed.reshape(orig),)


class Gather(Function):
    @classmethod
    def apply(cls, a: Tensor, axis: int, idx: np.ndarray) -> Tensor:
        ctx = cls(a)
        full = list(np.indices(idx.shape, sparse=True))
        full[axis] = idx
        key = tuple(full)
        ctx.save_for_backward(a.data.shape, key)
        return _wrap(a.data[key], ctx, (a,))

    def backward(self, grad: np.ndarray) -> Tuple[np.ndarray]:
        shape, key = self.saved
        out = np.zeros(shape, dtype=grad.dtype)
        np.add.at(out, key, grad)  # índices repetidos acumulam
        return (out,)


class Einsum(Function):
    """``np.einsum`` diferenciável, com índices repetidos num operando (traço e diagonal)."""

    @classmethod
    def apply(cls, in_subs: List[str], out_sub: str, tensors: Sequence[Tensor]) -> Tensor:
        ctx = cls(*tensors)
        arrays = [t.data for t in tensors]
        ctx.save_for_backward(in_subs, out_sub, arrays)
        out = np.einsum(",".join(in_subs) + "->" + out_sub, *arrays)
        return _wrap(out, ctx, tuple(tensors))

    def backward(self, grad: np.ndarray) -> Tuple[Optional[np.ndarray], ...]:
        in_subs, out_sub, arrays = self.saved
        grads: List[Optional[np.ndarray]] = []
        for i, (sub, arr) in enumerate(zip(in_subs, arrays)):
            if not self.needs_input_grad[i]:
                grads.append(None)
                continue
            others = [(s, a) for j, (s, a) in enumerate(zip(in_subs, arrays)) if j != i]
            available = set(out_sub).union(*(set(s) for s, _ in others))
            uniq = list(dict.fromkeys(sub))  # letras distintas, na ordem da 1ª aparição
            keep = [c for c in uniq if c in available]
            spec = ",".join([out_sub] + [s for s, _ in others]) + "->" + "".join(keep)
            g = np.einsum(spec, grad, *[a for _, a in others])
            size: Dict[str, int] = {}
            for pos, c in enumerate(sub):
                size.setdefault(c, arr.shape[pos])
            # letras que só aparecem neste operando: o gradiente é constante ao longo delas
            for k, c in enumerate(uniq):
                if c not in available:
                    g = np.expand_dims(g, k)
            g = np.broadcast_to(g, [size[c] for c in uniq]).copy()
            grads.append(_diag_embed(g, sub, uniq, arr.shape))
        return tuple(grads)


def _diag_embed(gu: np.ndarray, sub: str, uniq: List[str], shape: Tuple[int, ...]) -> np.ndarray:
    """Leva ``gu`` (dims na ordem de ``uniq``) ao formato do operando.

    Posições com o mesmo índice repetido recebem o mesmo valor; as demais ficam em 0.
    """
    if len(uniq) == len(sub):
        return gu
    ix = np.indices(shape)
    mask = np.ones(shape, dtype=bool)
    first: Dict[str, int] = {}
    for pos, c in enumerate(sub):
        if c in first:
            mask &= ix[pos] == ix[first[c]]
        else:
            first[c] = pos
    coords = tuple(ix[first[c]] for c in uniq)
    return np.where(mask, gu[coords], 0.0)


_EINSUM_LETTERS = frozenset(string.ascii_letters)


def _check_einsum_sub(s: str) -> str:
    core = s.replace("...", "", 1) if "..." in s else s
    if "." in core or any(c not in _EINSUM_LETTERS for c in core):
        raise ValueError(f"einsum: subscrito {s!r} inválido (use letras e no máximo um '...')")
    return core


def _parse_einsum(subscripts: str, ndims: Sequence[int]) -> Tuple[List[str], str]:
    """Normaliza os subscritos para letras puras.

    ``...`` vira letras extras alinhadas à direita entre os operandos (como o NumPy).
    Devolve (subscritos de entrada, subscrito de saída).
    """
    spec = subscripts.replace(" ", "")
    if spec.count("->") > 1:
        raise ValueError("einsum: '->' aparece mais de uma vez")
    if "->" in spec:
        ins, out = spec.split("->")
    else:
        ins, out = spec, None
    raw_in = ins.split(",")
    if len(raw_in) != len(ndims):
        raise ValueError(f"einsum: {len(raw_in)} subscritos para {len(ndims)} operandos")
    n_ell: List[Optional[int]] = []
    for sub, nd in zip(raw_in, ndims):
        _check_einsum_sub(sub)
        if "..." in sub:
            n = nd - (len(sub) - 3)
            if n < 0:
                raise ValueError(f"einsum: subscrito {sub!r} para tensor com {nd} dimensões")
            n_ell.append(n)
        else:
            if len(sub) != nd:
                raise ValueError(f"einsum: subscrito {sub!r} para tensor com {nd} dimensões")
            n_ell.append(None)
    big = max((n for n in n_ell if n is not None), default=0)
    pool = [c for c in string.ascii_letters if c not in set(ins)]
    if big > len(pool):
        raise ValueError("einsum: operandos com dimensões demais para as reticências")
    ell = pool[:big]
    in_subs = [
        sub if n is None else sub.replace("...", "".join(ell[big - n :]), 1)
        for sub, n in zip(raw_in, n_ell)
    ]
    if out is None:  # saída implícita: reticências, depois os índices que aparecem uma vez
        counts = Counter("".join(in_subs))
        once = sorted(c for c, k in counts.items() if k == 1 and c not in ell)
        out_sub = "".join(ell) + "".join(once)
    else:
        if out.count("...") > 1:
            raise ValueError("einsum: '...' aparece mais de uma vez na saída")
        out_sub = _check_einsum_sub(out.replace("...", "".join(ell), 1))
        if len(set(out_sub)) != len(out_sub):
            raise ValueError("einsum: índice repetido na saída")
        missing = set(out_sub) - set("".join(in_subs))
        if missing:
            raise ValueError(f"einsum: índice(s) de saída {sorted(missing)} ausentes nas entradas")
    return in_subs, out_sub


def einsum(subscripts: str, *operands: ArrayLike) -> Tensor:
    """Soma de Einstein diferenciável, ex.: ``einsum("bij,bjk->bik", a, b)``.

    Aceita saída explícita (``->``) ou implícita, reticências (``...``) com
    broadcasting e índices repetidos num operando (traço ``ii->``, diagonal ``ii->i``).
    """
    if not operands:
        raise ValueError("einsum exige ao menos um operando")
    like = next((t for t in operands if isinstance(t, Tensor)), None)
    tensors = [_lift(t, like) for t in operands]
    in_subs, out_sub = _parse_einsum(subscripts, [t.ndim for t in tensors])
    # tamanho de cada índice: iguais, ou 1 (broadcasting, como no NumPy)
    sizes: Dict[str, int] = {}
    for sub, t in zip(in_subs, tensors):
        local: Dict[str, int] = {}
        for pos, c in enumerate(sub):
            n = t.shape[pos]
            if c in local and local[c] != n:
                raise ValueError(f"einsum: índice {c!r} repetido com tamanhos {local[c]} e {n}")
            local[c] = n
        for c, n in local.items():
            if c not in sizes:
                sizes[c] = n
                continue
            cur = sizes[c]
            if n == cur or n == 1:
                continue
            if cur == 1:
                sizes[c] = n
                continue
            raise ValueError(f"einsum: tamanhos incompatíveis para o índice {c!r}: {cur} e {n}")
    expanded = []
    for sub, t in zip(in_subs, tensors):
        target = tuple(sizes[c] for c in sub)
        expanded.append(t if target == t.shape else t.expand(*target))
    return Einsum.apply(in_subs, out_sub, expanded)


# ======================================================= funções de criação


def tensor(data: ArrayLike, requires_grad: bool = False, dtype: DTypeLike = None) -> Tensor:
    """Cria um tensor **copiando** os dados (como ``torch.tensor``)."""
    arr = np.array(_as_array(data, dtype), copy=True)
    return Tensor(arr, requires_grad=requires_grad, dtype=arr.dtype)


def zeros(*shape: Any, requires_grad: bool = False, dtype: DTypeLike = None) -> Tensor:
    """Tensor de zeros com o shape dado (dtype padrão de ponto flutuante)."""
    dt = _resolve_dtype(dtype)
    return Tensor(np.zeros(_shape_arg(shape), dtype=dt), requires_grad=requires_grad, dtype=dt)


def ones(*shape: Any, requires_grad: bool = False, dtype: DTypeLike = None) -> Tensor:
    """Tensor de uns com o shape dado."""
    dt = _resolve_dtype(dtype)
    return Tensor(np.ones(_shape_arg(shape), dtype=dt), requires_grad=requires_grad, dtype=dt)


def full(
    shape: Union[int, Sequence[int]],
    fill_value: float,
    requires_grad: bool = False,
    dtype: DTypeLike = None,
) -> Tensor:
    """Tensor preenchido com ``fill_value``."""
    dt = _resolve_dtype(dtype)
    dims = (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(shape)
    arr = np.full(dims, fill_value, dtype=dt)
    return Tensor(arr, requires_grad=requires_grad, dtype=dt)


def zeros_like(t: Tensor, requires_grad: bool = False) -> Tensor:
    """Zeros com o shape (e o dtype) de ``t``."""
    return Tensor(np.zeros_like(t.data), requires_grad=requires_grad, dtype=t.data.dtype)


def ones_like(t: Tensor, requires_grad: bool = False) -> Tensor:
    """Uns com o shape (e o dtype) de ``t``."""
    return Tensor(np.ones_like(t.data), requires_grad=requires_grad, dtype=t.data.dtype)


def arange(
    start: float,
    stop: Optional[float] = None,
    step: float = 1,
    requires_grad: bool = False,
    dtype: DTypeLike = None,
) -> Tensor:
    """Valores espaçados de ``step`` em ``[start, stop)``, como ``np.arange``."""
    arr = np.arange(0, start, step) if stop is None else np.arange(start, stop, step)
    return Tensor(arr, requires_grad=requires_grad, dtype=dtype)


def linspace(
    start: float, stop: float, num: int, requires_grad: bool = False, dtype: DTypeLike = None
) -> Tensor:
    """``num`` valores igualmente espaçados em ``[start, stop]``."""
    return Tensor(np.linspace(start, stop, num), requires_grad=requires_grad, dtype=dtype)


def eye(
    n: int, m: Optional[int] = None, requires_grad: bool = False, dtype: DTypeLike = None
) -> Tensor:
    """Matriz identidade ``n × m`` (``m`` padrão = ``n``)."""
    return Tensor(np.eye(n, m), requires_grad=requires_grad, dtype=dtype)


def randn(
    *shape: Any,
    requires_grad: bool = False,
    rng: Optional[np.random.Generator] = None,
    dtype: DTypeLike = None,
) -> Tensor:
    """Normal padrão N(0, 1)."""
    g = rng if rng is not None else _RNG
    dt = _resolve_dtype(dtype)
    arr = g.standard_normal(_shape_arg(shape)).astype(dt, copy=False)
    return Tensor(arr, requires_grad=requires_grad, dtype=dt)


def rand(
    *shape: Any,
    requires_grad: bool = False,
    rng: Optional[np.random.Generator] = None,
    dtype: DTypeLike = None,
) -> Tensor:
    """Uniforme em [0, 1)."""
    g = rng if rng is not None else _RNG
    dt = _resolve_dtype(dtype)
    arr = g.random(_shape_arg(shape)).astype(dt, copy=False)
    return Tensor(arr, requires_grad=requires_grad, dtype=dt)


def randint(
    low: int,
    high: int,
    size: Union[int, Sequence[int]],
    rng: Optional[np.random.Generator] = None,
) -> Tensor:
    """Inteiros uniformes em [low, high) (tensor int64, sem gradiente)."""
    g = rng if rng is not None else _RNG
    dims = (int(size),) if isinstance(size, (int, np.integer)) else tuple(size)
    return Tensor(g.integers(low, high, size=dims), dtype=np.int64)


def cat(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Concatena ao longo de um eixo existente."""
    tensors = list(tensors)
    if not tensors:
        raise ValueError("cat exige ao menos um tensor")
    like = next((t for t in tensors if isinstance(t, Tensor)), None)
    lifted = [_lift(t, like) for t in tensors]
    return Concat.apply(lifted, axis % lifted[0].ndim if lifted[0].ndim else axis)


concatenate = cat


def stack(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Empilha ao longo de um eixo novo."""
    tensors = list(tensors)
    if not tensors:
        raise ValueError("stack exige ao menos um tensor")
    like = next((t for t in tensors if isinstance(t, Tensor)), None)
    lifted = [_lift(t, like) for t in tensors]
    return Stack.apply(lifted, axis)


def where(condition: ArrayLike, a: ArrayLike, b: ArrayLike) -> Tensor:
    """Escolhe ``a`` onde ``condition`` é verdadeira e ``b`` no resto."""
    cond = condition.data if isinstance(condition, Tensor) else np.asarray(condition)
    cond = cond.astype(bool, copy=False)
    like = a if isinstance(a, Tensor) else (b if isinstance(b, Tensor) else None)
    return Where.apply(cond, _lift(a, like), _lift(b, like))


def maximum(a: ArrayLike, b: ArrayLike) -> Tensor:
    """Máximo elemento a elemento (gradiente vai para o maior; empates dividem)."""
    like = a if isinstance(a, Tensor) else (b if isinstance(b, Tensor) else None)
    return Maximum.apply(_lift(a, like), _lift(b, like))


def minimum(a: ArrayLike, b: ArrayLike) -> Tensor:
    """Mínimo elemento a elemento (gradiente vai para o menor; empates dividem)."""
    like = a if isinstance(a, Tensor) else (b if isinstance(b, Tensor) else None)
    return Minimum.apply(_lift(a, like), _lift(b, like))


def outer(a: Tensor, b: Tensor) -> Tensor:
    """Produto externo de dois vetores: (n,) x (m,) → (n, m)."""
    return a.reshape(-1, 1) * b.reshape(1, -1)
