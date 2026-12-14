"""Otimização bayesiana de hiperparâmetros com Processos Gaussianos em NumPy puro."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

__all__ = [
    "SearchDimension",
    "latin_hypercube_sample",
    "GaussianProcessSurrogate",
    "expected_improvement",
    "upper_confidence_bound",
    "probability_of_improvement",
    "BayesianOptimizer",
]

_SQRT_2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return _INV_SQRT_2PI * np.exp(-0.5 * np.clip(z, -35.0, 35.0) ** 2)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    arr = np.asarray(z, dtype=np.float64)
    flat = arr.ravel()
    out = np.fromiter(
        (0.5 * (1.0 + math.erf(v / _SQRT_2)) for v in flat),
        dtype=np.float64,
        count=flat.size,
    )
    return out.reshape(arr.shape)


@dataclass(frozen=True)
class SearchDimension:
    """Especificação de uma dimensão do espaço de busca (contínua, inteira ou categórica)."""

    kind: str
    low: Optional[float] = None
    high: Optional[float] = None
    log: bool = False
    choices: Optional[Tuple[Any, ...]] = None

    def __post_init__(self) -> None:
        if self.kind in ("float", "int"):
            if self.low is None or self.high is None or self.high <= self.low:
                raise ValueError("low e high devem satisfazer low < high")
            if self.log and self.low <= 0:
                raise ValueError("escala logarítmica exige low > 0")
        elif self.kind == "categorical":
            if not self.choices:
                raise ValueError("dimensão categórica precisa de ao menos uma opção")
        else:
            raise ValueError(f"tipo de dimensão inválido: {self.kind!r}")

    def decode(self, u: float) -> Any:
        """Converte coordenada normalizada ``u in [0, 1]`` para o domínio original."""
        u_clip = float(np.clip(u, 0.0, 1.0))
        if self.kind == "categorical":
            assert self.choices is not None
            idx = min(int(u_clip * len(self.choices)), len(self.choices) - 1)
            return self.choices[idx]
        assert self.low is not None and self.high is not None
        if self.log:
            val = math.exp(math.log(self.low) + u_clip * (math.log(self.high) - math.log(self.low)))
        else:
            val = self.low + u_clip * (self.high - self.low)
        if self.kind == "int":
            return int(np.clip(round(val), int(self.low), int(self.high)))
        return float(val)

    def encode(self, value: Any) -> float:
        """Converte um valor do domínio para ``[0, 1]``."""
        if self.kind == "categorical":
            assert self.choices is not None
            idx = self.choices.index(value)
            return (idx + 0.5) / len(self.choices)
        assert self.low is not None and self.high is not None
        val = float(value)
        if self.log:
            log_low, log_high = math.log(self.low), math.log(self.high)
            return float(np.clip((math.log(val) - log_low) / (log_high - log_low), 0.0, 1.0))
        return float(np.clip((val - self.low) / (self.high - self.low), 0.0, 1.0))


def _coerce_dimension(spec: Any) -> SearchDimension:
    if isinstance(spec, SearchDimension):
        return spec
    if isinstance(spec, list):
        return SearchDimension(kind="categorical", choices=tuple(spec))
    if isinstance(spec, tuple):
        if len(spec) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in spec
        ):
            return SearchDimension(kind="float", low=float(spec[0]), high=float(spec[1]))
        if len(spec) == 3 and spec[0] in ("float", "log", "int"):
            kind = "float" if spec[0] == "log" else str(spec[0])
            return SearchDimension(
                kind=kind, low=float(spec[1]), high=float(spec[2]), log=(spec[0] == "log")
            )
        return SearchDimension(kind="categorical", choices=tuple(spec))
    raise TypeError(f"especificação de dimensão não suportada: {spec!r}")


def latin_hypercube_sample(
    n_samples: int, n_dims: int, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Amostragem estratificada Latin Hypercube em ``[0, 1]^(n_samples, n_dims)``."""
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError("n_samples deve ser >= 1")
    if isinstance(n_dims, bool) or not isinstance(n_dims, int) or n_dims < 1:
        raise ValueError("n_dims deve ser >= 1")
    g = np.random.default_rng() if rng is None else rng
    samples = np.empty((n_samples, n_dims), dtype=np.float64)
    base = np.arange(n_samples, dtype=np.float64)
    for d in range(n_dims):
        u = (base + g.uniform(0.0, 1.0, size=n_samples)) / n_samples
        g.shuffle(u)
        samples[:, d] = u
    return samples


class GaussianProcessSurrogate:
    """Processo Gaussiano exato (kernels RBF e Matérn 5/2) via fatoração de Cholesky."""

    def __init__(
        self,
        length_scale: float = 0.25,
        noise: float = 1e-6,
        kernel: str = "matern52",
    ) -> None:
        if length_scale <= 0 or noise < 0:
            raise ValueError("length_scale deve ser > 0 e noise >= 0")
        if kernel not in ("rbf", "matern52"):
            raise ValueError(f"kernel inválido: {kernel!r}; use 'rbf' ou 'matern52'")
        self.length_scale = float(length_scale)
        self.noise = float(noise)
        self.kernel = kernel
        self._X: Optional[np.ndarray] = None
        self._y_norm: Optional[np.ndarray] = None
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._L: Optional[np.ndarray] = None
        self._alpha: Optional[np.ndarray] = None
        self._lml: float = -math.inf

    @staticmethod
    def _sq_dists(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        n1 = np.sum(x1 * x1, axis=1, keepdims=True)
        n2 = np.sum(x2 * x2, axis=1, keepdims=True).T
        return np.maximum(n1 + n2 - 2.0 * (x1 @ x2.T), 0.0)

    def _kernel_from_sq(self, sq: np.ndarray, length_scale: float) -> np.ndarray:
        if self.kernel == "rbf":
            return np.exp(-0.5 * sq / (length_scale * length_scale))
        r = np.sqrt(sq) / length_scale
        sqrt5_r = math.sqrt(5.0) * r
        return (1.0 + sqrt5_r + (5.0 / 3.0) * r * r) * np.exp(-sqrt5_r)

    def _cov(self, x1: np.ndarray, x2: np.ndarray, length_scale: float) -> np.ndarray:
        return self._kernel_from_sq(self._sq_dists(x1, x2), length_scale)

    def _fit_from_sq(
        self, sq: np.ndarray, y_norm: np.ndarray, length_scale: float, noise: float
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        n = sq.shape[0]
        K = self._kernel_from_sq(sq, length_scale)
        jitter = max(noise, 1e-9)
        L = None
        eye = np.eye(n, dtype=np.float64)
        for _ in range(8):
            try:
                L = np.linalg.cholesky(K + jitter * eye)
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        if L is None:
            raise np.linalg.LinAlgError("matriz de covariância não definida positiva")
        v = np.linalg.solve(L, y_norm)
        alpha = np.linalg.solve(L.T, v)
        log_det = 2.0 * float(np.sum(np.log(np.maximum(np.diag(L), 1e-18))))
        lml = -0.5 * float(y_norm @ alpha) - 0.5 * log_det - 0.5 * n * math.log(2.0 * math.pi)
        return L, alpha, lml

    def fit(self, X: np.ndarray, y: np.ndarray) -> GaussianProcessSurrogate:
        """Ajusta o GP aos pontos ``X`` ``(N, D)`` e alvos escalares ``y`` ``(N,)``."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0] or y_arr.size == 0:
            raise ValueError("X deve ser (N, D) e y deve ser (N,) com N >= 1")
        self._X = X_arr.copy()
        self._y_mean = float(np.mean(y_arr))
        std = float(np.std(y_arr))
        self._y_std = std if std > 1e-12 else 1.0
        self._y_norm = (y_arr - self._y_mean) / self._y_std
        sq = self._sq_dists(self._X, self._X)
        self._L, self._alpha, self._lml = self._fit_from_sq(
            sq, self._y_norm, self.length_scale, self.noise
        )
        return self

    def optimize_hyperparameters(self) -> float:
        """Seleciona ``(length_scale, noise)`` em grade maximizando a verossimilhança marginal."""
        if self._X is None or self._y_norm is None:
            raise RuntimeError("chame fit() antes de optimize_hyperparameters()")
        sq = self._sq_dists(self._X, self._X)
        best = (self._lml, self.length_scale, self.noise, self._L, self._alpha)
        for ls in (0.1, 0.25, 0.5, 1.0, 2.0):
            for ns in (max(self.noise, 1e-6), 1e-4, 1e-2):
                try:
                    L, alpha, lml = self._fit_from_sq(sq, self._y_norm, ls, ns)
                except np.linalg.LinAlgError:
                    continue
                if lml > best[0]:
                    best = (lml, ls, ns, L, alpha)
        self._lml, self.length_scale, self.noise, self._L, self._alpha = best
        return self._lml

    def log_marginal_likelihood(self) -> float:
        """Retorna a log-verossimilhança marginal do ajuste atual."""
        return self._lml

    def predict(self, X_cand: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Retorna ``(mean, std)`` previstos nos pontos candidatos ``X_cand`` ``(M, D)``."""
        if self._X is None or self._L is None or self._alpha is None:
            raise RuntimeError("GP não ajustado; chame fit() primeiro")
        Xc = np.asarray(X_cand, dtype=np.float64)
        if Xc.ndim != 2 or Xc.shape[1] != self._X.shape[1]:
            raise ValueError(f"esperado shape (M, {self._X.shape[1]}); recebeu {Xc.shape}")
        K_star = self._cov(self._X, Xc, self.length_scale)
        mean_norm = K_star.T @ self._alpha
        v = np.linalg.solve(self._L, K_star)
        var_norm = np.maximum(1.0 - np.sum(v * v, axis=0), 0.0)
        mean = mean_norm * self._y_std + self._y_mean
        std = np.sqrt(var_norm) * self._y_std
        return mean, std


def expected_improvement(
    mean: np.ndarray, std: np.ndarray, best_y: float, xi: float = 0.01
) -> np.ndarray:
    """Expected Improvement para maximização (0 seguro onde ``std == 0``)."""
    m = np.asarray(mean, dtype=np.float64)
    s = np.asarray(std, dtype=np.float64)
    imp = m - float(best_y) - float(xi)
    pos = s > 1e-12
    safe_s = np.where(pos, s, 1.0)
    z = np.where(pos, imp / safe_s, 0.0)
    ei = imp * _norm_cdf(z) + safe_s * _norm_pdf(z)
    return np.where(pos, np.maximum(ei, 0.0), 0.0)


def upper_confidence_bound(
    mean: np.ndarray, std: np.ndarray, kappa: float = 2.0
) -> np.ndarray:
    """Aquisição Upper Confidence Bound ``mean + kappa * std``."""
    return np.asarray(mean, dtype=np.float64) + float(kappa) * np.asarray(std, dtype=np.float64)


def probability_of_improvement(
    mean: np.ndarray, std: np.ndarray, best_y: float, xi: float = 0.01
) -> np.ndarray:
    """Probability of Improvement para maximização (0 seguro onde ``std == 0``)."""
    m = np.asarray(mean, dtype=np.float64)
    s = np.asarray(std, dtype=np.float64)
    pos = s > 1e-12
    safe_s = np.where(pos, s, 1.0)
    z = np.where(pos, (m - float(best_y) - float(xi)) / safe_s, 0.0)
    return np.where(pos, _norm_cdf(z), 0.0)


class BayesianOptimizer:
    """Otimizador bayesiano com interface ask-and-tell e ``optimize()`` em lote."""

    def __init__(
        self,
        space: Mapping[str, Any],
        mode: str = "min",
        acquisition: str = "ei",
        n_initial: int = 5,
        n_candidates: int = 256,
        fit_gp_hyperparams: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        if not space:
            raise ValueError("space não pode ser vazio")
        if mode not in ("min", "max"):
            raise ValueError("mode deve ser 'min' ou 'max'")
        if acquisition not in ("ei", "ucb", "pi"):
            raise ValueError("acquisition deve ser 'ei', 'ucb' ou 'pi'")
        if n_initial < 1 or n_candidates < 1:
            raise ValueError("n_initial e n_candidates devem ser >= 1")
        self.names: List[str] = list(space.keys())
        self.dims: Dict[str, SearchDimension] = {k: _coerce_dimension(v) for k, v in space.items()}
        self.mode = mode
        self.acquisition = acquisition
        self.n_initial = int(n_initial)
        self.n_candidates = int(n_candidates)
        self.fit_gp_hyperparams = bool(fit_gp_hyperparams)
        self.rng = np.random.default_rng(seed)
        self._init_queue = latin_hypercube_sample(self.n_initial, len(self.names), rng=self.rng)
        self._init_idx = 0
        self._X_obs: List[np.ndarray] = []
        self._y_obs: List[float] = []
        self.trials: List[Dict[str, Any]] = []

    def _decode_vec(self, u: np.ndarray) -> Dict[str, Any]:
        return {name: self.dims[name].decode(float(u[i])) for i, name in enumerate(self.names)}

    def _encode_params(self, params: Mapping[str, Any]) -> np.ndarray:
        return np.array(
            [self.dims[name].encode(params[name]) for name in self.names], dtype=np.float64
        )

    def suggest(self) -> Dict[str, Any]:
        """Sugere o próximo ponto de hiperparâmetros a avaliar."""
        if self._init_idx < self.n_initial:
            vec = self._init_queue[self._init_idx]
            self._init_idx += 1
            return self._decode_vec(vec)
        if not self._X_obs:
            return self._decode_vec(self.rng.uniform(0.0, 1.0, size=len(self.names)))
        X = np.vstack(self._X_obs)
        y_raw = np.asarray(self._y_obs, dtype=np.float64)
        y_max = y_raw if self.mode == "max" else -y_raw
        gp = GaussianProcessSurrogate(kernel="matern52", noise=1e-5).fit(X, y_max)
        if self.fit_gp_hyperparams and len(self._X_obs) >= 4:
            gp.optimize_hyperparameters()
        cands = self.rng.uniform(0.0, 1.0, size=(self.n_candidates, len(self.names)))
        mean, std = gp.predict(cands)
        best_y = float(np.max(y_max))
        if self.acquisition == "ei":
            acq = expected_improvement(mean, std, best_y)
        elif self.acquisition == "ucb":
            acq = upper_confidence_bound(mean, std)
        else:
            acq = probability_of_improvement(mean, std, best_y)
        best_idx = int(np.argmax(acq))
        return self._decode_vec(cands[best_idx])

    def observe(self, params: Mapping[str, Any], score: float) -> None:
        """Registra o resultado ``score`` observado para ``params``."""
        val = float(score)
        if not math.isfinite(val):
            raise ValueError("score observado deve ser finito")
        self._X_obs.append(self._encode_params(params))
        self._y_obs.append(val)
        self.trials.append({"params": dict(params), "score": val})

    def optimize(
        self, objective_fn: Callable[[Dict[str, Any]], float], n_trials: int = 20
    ) -> Dict[str, Any]:
        """Executa ``n_trials`` avaliações guiadas por GP e devolve o melhor resultado."""
        if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
            raise ValueError("n_trials deve ser >= 1")
        for _ in range(n_trials):
            params = self.suggest()
            score = float(objective_fn(params))
            self.observe(params, score)
        idx = int(np.argmin(self._y_obs) if self.mode == "min" else np.argmax(self._y_obs))
        return {
            "best_params": dict(self.trials[idx]["params"]),
            "best_score": float(self.trials[idx]["score"]),
            "trials": list(self.trials),
        }
