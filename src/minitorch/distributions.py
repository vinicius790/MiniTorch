"""Distribuições de probabilidade diferenciáveis (estilo ``torch.distributions``).

Cada distribuição recebe parâmetros como números, arrays ou ``Tensor`` (com
``requires_grad`` para aprendê-los) e oferece:

* ``sample(shape)`` — amostras sem gradiente;
* ``rsample(shape)`` — amostras **reparametrizadas** (truque de Kingma & Welling):
  o gradiente flui da amostra para os parâmetros. Disponível quando
  ``has_rsample`` é True;
* ``log_prob(x)``, ``entropy()``, ``mean``, ``variance``, ``stddev`` e ``cdf``
  — todos diferenciáveis em relação aos parâmetros (exceto ``cdf`` da Normal);
* ``kl_divergence(p, q)`` — KL analítica, com registro extensível via ``register_kl``.

Formas: ``batch_shape`` (distribuições independentes empilhadas) e
``event_shape`` (dimensão de um evento: ``()`` para escalares, ``(K,)`` para
``OneHotCategorical``). Uma amostra tem shape ``sample_shape + batch_shape + event_shape``.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Type, Union

import numpy as np

from minitorch.functional.activation import _erf, softplus
from minitorch.tensor import Tensor, _to_int_array, get_default_dtype, get_rng, no_grad, where

__all__ = [
    "Distribution",
    "Normal",
    "LogNormal",
    "Uniform",
    "Exponential",
    "Laplace",
    "Gumbel",
    "Bernoulli",
    "Categorical",
    "OneHotCategorical",
    "Independent",
    "kl_divergence",
    "register_kl",
]

ParamLike = Union[Tensor, np.ndarray, float, int, Sequence[float]]
ShapeLike = Union[int, Sequence[int]]
_EULER_GAMMA = 0.5772156649015329
_LOG_2PI = math.log(2.0 * math.pi)


def _param(x: ParamLike) -> Tensor:
    if isinstance(x, Tensor):
        if x.data.dtype.kind != "f":
            return Tensor(x.data.astype(get_default_dtype()))
        return x
    return Tensor(np.asarray(x, dtype=get_default_dtype()))


def _value(x: ParamLike, like: Tensor) -> Tensor:
    if isinstance(x, Tensor):
        return x
    return Tensor(np.asarray(x, dtype=like.data.dtype))


def _shape(sample_shape: ShapeLike) -> Tuple[int, ...]:
    if isinstance(sample_shape, (int, np.integer)):
        return (int(sample_shape),)
    return tuple(int(s) for s in sample_shape)


def _rng(rng: Optional[np.random.Generator]) -> np.random.Generator:
    return rng if rng is not None else get_rng()


def _require_positive(name: str, t: Tensor) -> None:
    if not np.all(t.data > 0):
        raise ValueError(f"{name} deve ser > 0")


class Distribution:
    """Base das distribuições."""

    has_rsample = False
    support = "real"

    def __init__(
        self, batch_shape: Tuple[int, ...] = (), event_shape: Tuple[int, ...] = ()
    ) -> None:
        self._batch_shape = tuple(batch_shape)
        self._event_shape = tuple(event_shape)

    @property
    def batch_shape(self) -> Tuple[int, ...]:
        return self._batch_shape

    @property
    def event_shape(self) -> Tuple[int, ...]:
        return self._event_shape

    def _extended_shape(self, sample_shape: ShapeLike = ()) -> Tuple[int, ...]:
        return _shape(sample_shape) + self._batch_shape + self._event_shape

    # -------------------------------------------------------------- amostras
    def sample(
        self, sample_shape: ShapeLike = (), rng: Optional[np.random.Generator] = None
    ) -> Tensor:
        """Amostra **sem** gradiente."""
        with no_grad():
            if self.has_rsample:
                out = self.rsample(sample_shape, rng)
            else:
                out = self._sample(_shape(sample_shape), _rng(rng))
        return Tensor(out.data, dtype=out.data.dtype)

    def rsample(
        self, sample_shape: ShapeLike = (), rng: Optional[np.random.Generator] = None
    ) -> Tensor:
        """Amostra reparametrizada (gradiente flui para os parâmetros)."""
        raise NotImplementedError(f"{type(self).__name__} não suporta rsample")

    def _sample(self, sample_shape: Tuple[int, ...], rng: np.random.Generator) -> Tensor:
        raise NotImplementedError

    # -------------------------------------------------------------- medidas
    def log_prob(self, value: ParamLike) -> Tensor:
        raise NotImplementedError

    def prob(self, value: ParamLike) -> Tensor:
        return self.log_prob(value).exp()

    def entropy(self) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__} não implementa entropy")

    def cdf(self, value: ParamLike) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__} não implementa cdf")

    @property
    def mean(self) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__} não implementa mean")

    @property
    def variance(self) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__} não implementa variance")

    @property
    def stddev(self) -> Tensor:
        return self.variance.sqrt()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(batch_shape={self._batch_shape}, "
            f"event_shape={self._event_shape})"
        )


# =================================================================== contínuas
class Normal(Distribution):
    """Normal (gaussiana) N(loc, scale²)."""

    has_rsample = True

    def __init__(self, loc: ParamLike, scale: ParamLike) -> None:
        self.loc, self.scale = _param(loc), _param(scale)
        _require_positive("scale", self.scale)
        super().__init__(np.broadcast_shapes(self.loc.shape, self.scale.shape))

    def rsample(
        self, sample_shape: ShapeLike = (), rng: Optional[np.random.Generator] = None
    ) -> Tensor:
        eps = _rng(rng).standard_normal(self._extended_shape(sample_shape))
        return self.loc + self.scale * _value(eps, self.loc)

    def log_prob(self, value: ParamLike) -> Tensor:
        v = _value(value, self.loc)
        z = (v - self.loc) / self.scale
        return -0.5 * z * z - self.scale.log() - 0.5 * _LOG_2PI

    def entropy(self) -> Tensor:
        return (0.5 + 0.5 * _LOG_2PI + self.scale.log()) + self.loc * 0.0

    def cdf(self, value: ParamLike) -> Tensor:
        """Φ((x - μ)/σ) — **sem** gradiente (erf aproximada, erro < 1.5e-7)."""
        v = value.data if isinstance(value, Tensor) else np.asarray(value)
        z = (v - self.loc.data) / (self.scale.data * math.sqrt(2.0))
        return Tensor(0.5 * (1.0 + _erf(z)))

    @property
    def mean(self) -> Tensor:
        return self.loc + self.scale * 0.0

    @property
    def variance(self) -> Tensor:
        return self.scale * self.scale + self.loc * 0.0


class LogNormal(Distribution):
    """exp(X) com X ~ N(loc, scale²)."""

    has_rsample = True
    support = "positive"

    def __init__(self, loc: ParamLike, scale: ParamLike) -> None:
        self.base = Normal(loc, scale)
        self.loc, self.scale = self.base.loc, self.base.scale
        super().__init__(self.base.batch_shape)

    def rsample(
        self, sample_shape: ShapeLike = (), rng: Optional[np.random.Generator] = None
    ) -> Tensor:
        return self.base.rsample(sample_shape, rng).exp()

    def log_prob(self, value: ParamLike) -> Tensor:
        v = _value(value, self.loc)
        logv = v.log()
        return self.base.log_prob(logv) - logv

    def entropy(self) -> Tensor:
        return self.base.entropy() + self.loc

    @property
    def mean(self) -> Tensor:
        return (self.loc + 0.5 * self.scale * self.scale).exp()

    @property
    def variance(self) -> Tensor:
        s2 = self.scale * self.scale
        return s2.expm1() * (2.0 * self.loc + s2).exp()


class Uniform(Distribution):
    """Uniforme contínua em [low, high)."""

    has_rsample = True

    def __init__(self, low: ParamLike, high: ParamLike) -> None:
        self.low, self.high = _param(low), _param(high)
        if not np.all(self.high.data > self.low.data):
            raise ValueError("Uniform exige high > low")
        super().__init__(np.broadcast_shapes(self.low.shape, self.high.shape))

    def rsample(
        self, sample_shape: ShapeLike = (), rng: Optional[np.random.Generator] = None
    ) -> Tensor:
        u = _rng(rng).random(self._extended_shape(sample_shape))
        return self.low + (self.high - self.low) * _value(u, self.low)

    def log_prob(self, value: ParamLike) -> Tensor:
        v = _value(value, self.low)
        inside = (v.data >= self.low.data) & (v.data < self.high.data)
        lp = -(self.high - self.low).log() + v * 0.0
        return where(inside, lp, -np.inf)

    def entropy(self) -> Tensor:
        return (self.high - self.low).log()

    def cdf(self, value: ParamLike) -> Tensor:
        v = _value(value, self.low)
        return ((v - self.low) / (self.high - self.low)).clamp(0.0, 1.0)

    @property
    def mean(self) -> Tensor:
        return 0.5 * (self.low + self.high)

    @property
    def variance(self) -> Tensor:
        width = self.high - self.low
        return width * width / 12.0


class Exponential(Distribution):
    """Exponencial com taxa ``rate`` (média 1/rate)."""

    has_rsample = True
    support = "positive"

    def __init__(self, rate: ParamLike) -> None:
        self.rate = _param(rate)
        _require_positive("rate", self.rate)
        super().__init__(self.rate.shape)

    def rsample(
        self, sample_shape: ShapeLike = (), rng: Optional[np.random.Generator] = None
    ) -> Tensor:
        e = _rng(rng).standard_exponential(self._extended_shape(sample_shape))
        return _value(e, self.rate) / self.rate

    def log_prob(self, value: ParamLike) -> Tensor:
        v = _value(value, self.rate)
        lp = self.rate.log() - self.rate * v
        return where(v.data >= 0, lp, -np.inf)

    def entropy(self) -> Tensor:
        return 1.0 - self.rate.log()

    def cdf(self, value: ParamLike) -> Tensor:
        v = _value(value, self.rate)
        return where(v.data >= 0, -(-(self.rate * v)).expm1(), 0.0)

    @property
    def mean(self) -> Tensor:
        return 1.0 / self.rate

    @property
    def variance(self) -> Tensor:
        return 1.0 / (self.rate * self.rate)


class Laplace(Distribution):
    """Laplace (exponencial dupla) com posição ``loc`` e escala ``scale``."""

    has_rsample = True

    def __init__(self, loc: ParamLike, scale: ParamLike) -> None:
        self.loc, self.scale = _param(loc), _param(scale)
        _require_positive("scale", self.scale)
        super().__init__(np.broadcast_shapes(self.loc.shape, self.scale.shape))

    def rsample(
        self, sample_shape: ShapeLike = (), rng: Optional[np.random.Generator] = None
    ) -> Tensor:
        e = _rng(rng).laplace(0.0, 1.0, self._extended_shape(sample_shape))
        return self.loc + self.scale * _value(e, self.loc)

    def log_prob(self, value: ParamLike) -> Tensor:
        v = _value(value, self.loc)
        return -(2.0 * self.scale).log() - (v - self.loc).abs() / self.scale

    def entropy(self) -> Tensor:
        return 1.0 + (2.0 * self.scale).log() + self.loc * 0.0

    def cdf(self, value: ParamLike) -> Tensor:
        v = _value(value, self.loc)
        d = v - self.loc
        return 0.5 - 0.5 * d.sign() * (-(d.abs() / self.scale)).expm1()

    @property
    def mean(self) -> Tensor:
        return self.loc + self.scale * 0.0

    @property
    def variance(self) -> Tensor:
        return 2.0 * self.scale * self.scale + self.loc * 0.0


class Gumbel(Distribution):
    """Gumbel (valor extremo tipo I) — base do truque Gumbel-max/softmax."""

    has_rsample = True

    def __init__(self, loc: ParamLike, scale: ParamLike) -> None:
        self.loc, self.scale = _param(loc), _param(scale)
        _require_positive("scale", self.scale)
        super().__init__(np.broadcast_shapes(self.loc.shape, self.scale.shape))

    def rsample(
        self, sample_shape: ShapeLike = (), rng: Optional[np.random.Generator] = None
    ) -> Tensor:
        g = _rng(rng).gumbel(0.0, 1.0, self._extended_shape(sample_shape))
        return self.loc + self.scale * _value(g, self.loc)

    def log_prob(self, value: ParamLike) -> Tensor:
        z = (_value(value, self.loc) - self.loc) / self.scale
        return -(z + (-z).exp()) - self.scale.log()

    def entropy(self) -> Tensor:
        return self.scale.log() + (1.0 + _EULER_GAMMA) + self.loc * 0.0

    def cdf(self, value: ParamLike) -> Tensor:
        z = (_value(value, self.loc) - self.loc) / self.scale
        return (-(-z).exp()).exp()

    @property
    def mean(self) -> Tensor:
        return self.loc + _EULER_GAMMA * self.scale

    @property
    def variance(self) -> Tensor:
        return (math.pi**2 / 6.0) * self.scale * self.scale + self.loc * 0.0


# ==================================================================== discretas
def _probs_or_logits(
    probs: Optional[ParamLike], logits: Optional[ParamLike]
) -> Tuple[Optional[Tensor], Optional[Tensor]]:
    if (probs is None) == (logits is None):
        raise ValueError("informe exatamente um de probs ou logits")
    return (None if probs is None else _param(probs)), (None if logits is None else _param(logits))


class Bernoulli(Distribution):
    """Bernoulli com ``probs`` (P(X=1)) **ou** ``logits`` (log-odds)."""

    support = "binary"

    def __init__(
        self, probs: Optional[ParamLike] = None, logits: Optional[ParamLike] = None
    ) -> None:
        p, lg = _probs_or_logits(probs, logits)
        if p is not None:
            if not np.all((p.data >= 0) & (p.data <= 1)):
                raise ValueError("probs deve estar em [0, 1]")
            eps = np.finfo(p.data.dtype).eps
            pc = p.clamp(eps, 1.0 - eps)
            self.probs, self.logits = p, pc.log() - (-pc).log1p()
        else:
            assert lg is not None
            self.logits, self.probs = lg, lg.sigmoid()
        super().__init__(self.logits.shape)

    def _sample(self, sample_shape: Tuple[int, ...], rng: np.random.Generator) -> Tensor:
        u = rng.random(sample_shape + self._batch_shape)
        return Tensor((u < self.probs.data).astype(self.probs.data.dtype))

    def log_prob(self, value: ParamLike) -> Tensor:
        v = _value(value, self.logits)
        return v * self.logits - softplus(self.logits)

    def entropy(self) -> Tensor:
        return softplus(self.logits) - self.probs * self.logits

    @property
    def mean(self) -> Tensor:
        return self.probs

    @property
    def variance(self) -> Tensor:
        return self.probs * (1.0 - self.probs)


class Categorical(Distribution):
    """Categórica sobre {0, …, K-1}; parâmetros na última dimensão."""

    support = "integer"

    def __init__(
        self, probs: Optional[ParamLike] = None, logits: Optional[ParamLike] = None
    ) -> None:
        p, lg = _probs_or_logits(probs, logits)
        if p is not None:
            if p.ndim < 1 or not np.all(p.data >= 0):
                raise ValueError("probs deve ter ao menos 1 dimensão e valores >= 0")
            p = p / p.sum(axis=-1, keepdims=True)
            tiny = np.finfo(p.data.dtype).tiny
            self.probs, self.logits = p, p.clamp(min=tiny).log()
        else:
            assert lg is not None
            if lg.ndim < 1:
                raise ValueError("logits deve ter ao menos 1 dimensão")
            self.logits = lg - lg.logsumexp(axis=-1, keepdims=True)
            self.probs = self.logits.exp()
        self.num_categories = self.logits.shape[-1]
        super().__init__(self.logits.shape[:-1])

    def _sample(self, sample_shape: Tuple[int, ...], rng: np.random.Generator) -> Tensor:
        cdf = np.cumsum(self.probs.data, axis=-1)
        u = rng.random(sample_shape + self._batch_shape)[..., None]
        idx = (u >= cdf).sum(axis=-1)
        return Tensor(np.minimum(idx, self.num_categories - 1), dtype=np.int64)

    def log_prob(self, value: ParamLike) -> Tensor:
        v = _to_int_array(np.asarray(value.data if isinstance(value, Tensor) else value))
        shape = np.broadcast_shapes(v.shape, self._batch_shape)
        logits = self.logits.expand(*shape, self.num_categories)
        index = np.broadcast_to(v, shape)[..., None]
        return logits.gather(-1, index).squeeze(-1)

    def entropy(self) -> Tensor:
        return -(self.probs * self.logits).sum(axis=-1)


class OneHotCategorical(Distribution):
    """Categórica com amostras em codificação one-hot (``event_shape = (K,)``)."""

    support = "one_hot"

    def __init__(
        self, probs: Optional[ParamLike] = None, logits: Optional[ParamLike] = None
    ) -> None:
        self._categorical = Categorical(probs, logits)
        self.probs, self.logits = self._categorical.probs, self._categorical.logits
        super().__init__(self._categorical.batch_shape, (self._categorical.num_categories,))

    def _sample(self, sample_shape: Tuple[int, ...], rng: np.random.Generator) -> Tensor:
        idx = self._categorical._sample(sample_shape, rng).data
        k = self._categorical.num_categories
        return Tensor(np.eye(k, dtype=self.probs.data.dtype)[idx])

    def log_prob(self, value: ParamLike) -> Tensor:
        v = _value(value, self.logits)
        return (v * self.logits).sum(axis=-1)

    def entropy(self) -> Tensor:
        return self._categorical.entropy()

    @property
    def mean(self) -> Tensor:
        return self.probs

    @property
    def variance(self) -> Tensor:
        return self.probs * (1.0 - self.probs)


# ================================================================= composições
class Independent(Distribution):
    """Reinterpreta as últimas ``reinterpreted_batch_ndims`` dimensões de lote como
    dimensões de evento: ``Independent(Normal(mu, sigma), 1)`` é uma gaussiana
    diagonal multivariada (``log_prob`` soma sobre a última dimensão)."""

    def __init__(self, base: Distribution, reinterpreted_batch_ndims: int) -> None:
        n = int(reinterpreted_batch_ndims)
        if not 0 <= n <= len(base.batch_shape):
            raise ValueError(
                f"reinterpreted_batch_ndims deve estar em [0, {len(base.batch_shape)}]; recebeu {n}"
            )
        self.base, self.reinterpreted_batch_ndims = base, n
        self.has_rsample = base.has_rsample  # type: ignore[misc]
        cut = len(base.batch_shape) - n
        super().__init__(base.batch_shape[:cut], base.batch_shape[cut:] + base.event_shape)

    def _sum(self, t: Tensor) -> Tensor:
        if self.reinterpreted_batch_ndims == 0:
            return t
        return t.sum(axis=tuple(range(-self.reinterpreted_batch_ndims, 0)))

    def rsample(
        self, sample_shape: ShapeLike = (), rng: Optional[np.random.Generator] = None
    ) -> Tensor:
        return self.base.rsample(sample_shape, rng)

    def _sample(self, sample_shape: Tuple[int, ...], rng: np.random.Generator) -> Tensor:
        return self.base.sample(sample_shape, rng)

    def log_prob(self, value: ParamLike) -> Tensor:
        return self._sum(self.base.log_prob(value))

    def entropy(self) -> Tensor:
        return self._sum(self.base.entropy())

    @property
    def mean(self) -> Tensor:
        return self.base.mean

    @property
    def variance(self) -> Tensor:
        return self.base.variance


# ========================================================================== KL
_KL_REGISTRY: Dict[Tuple[Type[Distribution], Type[Distribution]], Callable[..., Tensor]] = {}


def register_kl(type_p: Type[Distribution], type_q: Type[Distribution]) -> Callable:
    """Decorador que registra ``fn(p, q)`` como KL(p ‖ q) para o par de tipos."""

    def decorator(fn: Callable[[Any, Any], Tensor]) -> Callable[[Any, Any], Tensor]:
        _KL_REGISTRY[(type_p, type_q)] = fn
        return fn

    return decorator


def kl_divergence(p: Distribution, q: Distribution) -> Tensor:
    """KL(p ‖ q) analítica (diferenciável). Procura o par mais específico pela MRO."""
    for tp in type(p).__mro__:
        for tq in type(q).__mro__:
            fn = _KL_REGISTRY.get((tp, tq))  # type: ignore[arg-type]
            if fn is not None:
                return fn(p, q)
    raise NotImplementedError(
        f"KL({type(p).__name__} ‖ {type(q).__name__}) não registrada; use register_kl"
    )


@register_kl(Normal, Normal)
def _kl_normal_normal(p: Normal, q: Normal) -> Tensor:
    ratio = p.scale / q.scale
    diff = (p.loc - q.loc) / q.scale
    return 0.5 * (ratio * ratio + diff * diff - 1.0) - ratio.log()


@register_kl(LogNormal, LogNormal)
def _kl_lognormal_lognormal(p: LogNormal, q: LogNormal) -> Tensor:
    return _kl_normal_normal(p.base, q.base)


@register_kl(Bernoulli, Bernoulli)
def _kl_bernoulli_bernoulli(p: Bernoulli, q: Bernoulli) -> Tensor:
    lp, lq = p.logits, q.logits
    return p.probs * (softplus(-lq) - softplus(-lp)) + (1.0 - p.probs) * (
        softplus(lq) - softplus(lp)
    )


@register_kl(Categorical, Categorical)
def _kl_categorical_categorical(p: Categorical, q: Categorical) -> Tensor:
    return (p.probs * (p.logits - q.logits)).sum(axis=-1)


@register_kl(OneHotCategorical, OneHotCategorical)
def _kl_onehot_onehot(p: OneHotCategorical, q: OneHotCategorical) -> Tensor:
    return _kl_categorical_categorical(p._categorical, q._categorical)


@register_kl(Exponential, Exponential)
def _kl_exponential_exponential(p: Exponential, q: Exponential) -> Tensor:
    ratio = q.rate / p.rate
    return ratio - ratio.log() - 1.0


@register_kl(Laplace, Laplace)
def _kl_laplace_laplace(p: Laplace, q: Laplace) -> Tensor:
    ratio = p.scale / q.scale
    dist = (p.loc - q.loc).abs()
    return -ratio.log() + dist / q.scale + ratio * (-(dist / p.scale)).exp() - 1.0


@register_kl(Uniform, Uniform)
def _kl_uniform_uniform(p: Uniform, q: Uniform) -> Tensor:
    inside = (q.low.data <= p.low.data) & (p.high.data <= q.high.data)
    kl = ((q.high - q.low) / (p.high - p.low)).log()
    return where(inside, kl, np.inf)


@register_kl(Independent, Independent)
def _kl_independent_independent(p: Independent, q: Independent) -> Tensor:
    if p.reinterpreted_batch_ndims != q.reinterpreted_batch_ndims:
        raise NotImplementedError("KL entre Independent com números de dimensões diferentes")
    return p._sum(kl_divergence(p.base, q.base))
