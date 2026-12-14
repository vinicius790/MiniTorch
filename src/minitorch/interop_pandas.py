"""Interoperabilidade opcional com Pandas para dados tabulares, séries e auditoria.

O Pandas nunca é importado no carregamento do pacote ``minitorch``: todas as
funções e classes carregam ``pandas`` sob demanda (extra ``minitorch[pandas]``),
preservando o núcleo 100% NumPy e permitindo operação completa com DataFrames
duck-typed em ambientes offline.
"""

from __future__ import annotations

import importlib
import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from minitorch.data import Dataset, TensorDataset
from minitorch.evaluation import (
    demographic_parity_difference,
    equalized_odds_difference,
    psi_score,
    wasserstein_1d,
)
from minitorch.tensor import get_default_dtype

__all__ = [
    "DataFramePreprocessor",
    "DataFrameDataset",
    "split_dataframe",
    "add_lag_rolling_features",
    "timeseries_from_dataframe",
    "evaluate_dataframe_drift",
    "fairness_dataframe_report",
    "experiment_runs_to_dataframe",
    "history_to_dataframe",
    "report_to_dataframe",
]

_UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_VALID_IMPUTE = frozenset({"median", "mean", "constant"})
_VALID_SCALE = frozenset({"standard", "minmax", "robust", "none"})
_VALID_CAT_ENCODING = frozenset({"ordinal", "onehot", "frequency"})


def _require_pandas(backend: Any = None) -> Any:
    """Importa ``pandas`` sob demanda ou devolve um módulo compatível injetado."""
    if backend is not None:
        return backend
    try:
        return importlib.import_module("pandas")
    except ImportError as exc:
        raise ImportError(
            "O adaptador de DataFrames requer 'pandas' instalado "
            '(ex.: pip install "minitorch[pandas]").'
        ) from exc


def _validate_dataframe(df: Any) -> List[Any]:
    """Valida interface mínima de DataFrame e devolve a lista de nomes de colunas."""
    if not hasattr(df, "columns") or not hasattr(df, "__getitem__"):
        raise TypeError("df deve ser um pandas.DataFrame compatível")
    return list(df.columns)


def _is_missing(val: Any) -> bool:
    """Detecta valores ausentes (None, NaN, NaT, pd.NA) sem importar pandas."""
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(math.isnan(float(val)))
    if isinstance(val, np.datetime64):
        return bool(np.isnat(val))
    tname = type(val).__name__
    return tname in ("NAType", "NaTType")


def _normalize_scalar(val: Any) -> Any:
    """Converte escalares NumPy em tipos nativos Python para chaves determinísticas/JSON."""
    if isinstance(val, np.generic):
        return val.item()
    return val


def _col_to_numpy(df: Any, col: Any) -> np.ndarray:
    """Extrai uma coluna de DataFrame como ``ndarray`` 1D."""
    series = df[col]
    raw = series.to_numpy() if hasattr(series, "to_numpy") else series
    return np.asarray(raw).reshape(-1)


def _datetime_col_values(df: Any, col: Any) -> List[Any]:
    """Extrai valores temporais preservando ``np.datetime64`` (evita perda em ns)."""
    arr = _col_to_numpy(df, col)
    if np.issubdtype(arr.dtype, np.datetime64):
        return [arr[i] for i in range(arr.size)]
    return arr.tolist()


def _df_len(df: Any) -> int:
    """Devolve o número de linhas de um DataFrame real ou duck-typed."""
    if hasattr(df, "__len__"):
        return int(len(df))
    cols = _validate_dataframe(df)
    if not cols:
        return 0
    return int(_col_to_numpy(df, cols[0]).shape[0])


def _extract_float_col(df: Any, col: Any) -> np.ndarray:
    """Extrai coluna numérica como ``float64`` 1D, convertendo ausentes em ``NaN``."""
    series = df[col]
    if hasattr(series, "to_numpy"):
        try:
            raw = series.to_numpy(dtype=np.float64, na_value=np.nan)
            return np.asarray(raw, dtype=np.float64).reshape(-1)
        except TypeError:
            raw = series.to_numpy()
    else:
        raw = series
    arr = np.asarray(raw)
    if arr.dtype == object:
        flat = arr.ravel()
        out = np.empty(flat.size, dtype=np.float64)
        for i, val in enumerate(flat):
            if _is_missing(val):
                out[i] = np.nan
            elif isinstance(val, (bool, np.bool_)):
                out[i] = float(int(val))
            else:
                out[i] = float(val)
        return out
    return arr.astype(np.float64, copy=False).reshape(-1)


def _extract_target_array(
    df: Any, target_col: str, dt: np.dtype, target_dtype: Optional[Any]
) -> np.ndarray:
    """Extrai coluna alvo preservando inteiros para classificação ou float para regressão."""
    raw_y = _col_to_numpy(df, target_col)
    if target_dtype is not None:
        if np.dtype(target_dtype).kind == "f":
            y_arr = _extract_float_col(df, target_col).astype(target_dtype, copy=False)
        else:
            y_arr = raw_y.astype(target_dtype)
    elif raw_y.dtype.kind in "iu":
        y_arr = raw_y.astype(np.int64)
    else:
        y_arr = _extract_float_col(df, target_col).astype(dt, copy=False)
    if y_arr.dtype.kind == "f" and not np.isfinite(y_arr).all():
        raise ValueError("target_col contém NaN ou infinito")
    return y_arr


def _make_dataframe_like(
    template_df: Any, data: Dict[str, Any], pandas_module: Any = None
) -> Any:
    """Cria um DataFrame usando ``pandas_module``, o tipo de ``template_df`` ou pandas."""
    if pandas_module is not None:
        return _require_pandas(pandas_module).DataFrame(data)
    if type(template_df).__module__.startswith("pandas"):
        return _require_pandas(None).DataFrame(data)
    try:
        return type(template_df)(data)
    except Exception:
        return _require_pandas(None).DataFrame(data)


def _parse_datetime_parts(val: Any) -> Optional[Dict[str, float]]:
    """Extrai componentes ``month``, ``dayofweek`` e ``hour`` de datas/timestamps."""
    if _is_missing(val):
        return None
    if isinstance(val, (bool, np.bool_)):
        raise TypeError("valores booleanos não são timestamps válidos")
    if isinstance(val, np.datetime64):
        secs = int(val.astype("datetime64[s]").astype(np.int64))
        dt_obj = _UNIX_EPOCH + timedelta(seconds=secs)
        return {
            "month": float(dt_obj.month),
            "dayofweek": float(dt_obj.weekday()),
            "hour": float(dt_obj.hour),
        }
    if isinstance(val, (int, float, np.integer, np.floating)):
        ts = float(val)
        if not math.isfinite(ts):
            return None
        dt_obj = _UNIX_EPOCH + timedelta(seconds=ts)
        return {
            "month": float(dt_obj.month),
            "dayofweek": float(dt_obj.weekday()),
            "hour": float(dt_obj.hour),
        }
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return None
        dt_obj = datetime.fromisoformat(text.replace("Z", "+00:00"))
        parts: Dict[str, float] = {
            "month": float(dt_obj.month),
            "dayofweek": float(dt_obj.weekday()),
        }
        if "T" in text or " " in text or ":" in text:
            parts["hour"] = float(dt_obj.hour)
        return parts
    parts = {}
    if hasattr(val, "month"):
        parts["month"] = float(val.month)
    if hasattr(val, "dayofweek"):
        dow = val.dayofweek
        parts["dayofweek"] = float(dow() if callable(dow) else dow)
    elif hasattr(val, "weekday"):
        wd = val.weekday
        parts["dayofweek"] = float(wd() if callable(wd) else wd)
    if hasattr(val, "hour"):
        parts["hour"] = float(val.hour)
    if not parts:
        raise TypeError(f"valor temporal não suportado: {val!r}")
    return parts


def _cyclical_pair(value: float, comp: str) -> Tuple[float, float]:
    """Calcula codificação cíclica ``(sin, cos)`` para um componente de calendário."""
    if comp == "month":
        angle = 2.0 * math.pi * ((value - 1.0) / 12.0)
    elif comp == "dayofweek":
        angle = 2.0 * math.pi * (value / 7.0)
    else:
        angle = 2.0 * math.pi * (value / 24.0)
    return math.sin(angle), math.cos(angle)


def _check_positive_int(value: Any, name: str) -> int:
    """Valida que ``value`` é inteiro estrito ``>= 1`` (rejeitando ``bool``)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} deve ser um inteiro >= 1")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} deve ser um inteiro >= 1")
    return out


def _check_no_missing_col(arr: np.ndarray, name: str) -> None:
    """Garante ausência de ``None``, ``NaN``, ``Inf`` ou ``NaT`` em uma coluna."""
    if arr.dtype.kind == "f":
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} não pode conter NaN ou infinito")
        return
    if np.issubdtype(arr.dtype, np.datetime64):
        if np.isnat(arr).any():
            raise ValueError(f"{name} não pode conter NaT")
        return
    if arr.dtype == object:
        for val in arr.ravel():
            if _is_missing(val):
                raise ValueError(f"{name} não pode conter valores ausentes")
            if isinstance(val, (float, np.floating)) and not math.isfinite(float(val)):
                raise ValueError(f"{name} não pode conter infinito")


def _sort_key_deterministic(val: Any) -> Tuple[str, str]:
    """Chave de ordenação determinística estável para categorias heterogêneas."""
    return (str(val), type(val).__name__)


class DataFramePreprocessor:
    """Pré-processador tabular com estado e zero vazamento entre treino e inferência.

    Suporta imputação numérica (``median``, ``mean``, ``constant``), recorte por
    quantis (``clip_quantiles``), escalonamento (``standard``, ``minmax``,
    ``robust``, ``none``), codificação categórica (``ordinal`` com índice ``0``
    reservado para ``<UNK>``, ``onehot`` e ``frequency``), decomposição cíclica
    ``sin``/``cos`` de colunas temporais e serialização determinística JSON via
    :meth:`state_dict` / :meth:`load_state_dict`.
    """

    schema_version = 1

    def __init__(
        self,
        num_cols: Sequence[str] = (),
        cat_cols: Sequence[str] = (),
        datetime_cols: Sequence[str] = (),
        target_col: Optional[str] = None,
        impute: str = "median",
        scale: str = "standard",
        clip_quantiles: Optional[Tuple[float, float]] = None,
        cat_encoding: str = "ordinal",
        fill_value: float = 0.0,
        dtype: Optional[Any] = None,
        target_dtype: Optional[Any] = None,
    ) -> None:
        if impute not in _VALID_IMPUTE:
            raise ValueError(f"impute inválido: {impute!r}; use {sorted(_VALID_IMPUTE)}")
        if scale not in _VALID_SCALE:
            raise ValueError(f"scale inválido: {scale!r}; use {sorted(_VALID_SCALE)}")
        if cat_encoding not in _VALID_CAT_ENCODING:
            raise ValueError(
                f"cat_encoding inválido: {cat_encoding!r}; use {sorted(_VALID_CAT_ENCODING)}"
            )
        if clip_quantiles is not None:
            if len(clip_quantiles) != 2:
                raise ValueError("clip_quantiles deve ser uma tupla (q_low, q_high)")
            q_lo, q_hi = float(clip_quantiles[0]), float(clip_quantiles[1])
            if not (0.0 <= q_lo < q_hi <= 1.0):
                raise ValueError("clip_quantiles deve satisfazer 0.0 <= q_low < q_high <= 1.0")
            clip_pair: Optional[Tuple[float, float]] = (q_lo, q_hi)
        else:
            clip_pair = None
        if isinstance(fill_value, bool) or not math.isfinite(float(fill_value)):
            raise ValueError("fill_value deve ser um número finito")

        num_t = tuple(num_cols)
        cat_t = tuple(cat_cols)
        dt_t = tuple(datetime_cols)
        self._validate_col_groups(num_t, cat_t, dt_t, target_col)

        self.num_cols: Tuple[str, ...] = num_t
        self.cat_cols: Tuple[str, ...] = cat_t
        self.datetime_cols: Tuple[str, ...] = dt_t
        self.target_col: Optional[str] = target_col
        self.impute: str = impute
        self.scale: str = scale
        self.clip_quantiles: Optional[Tuple[float, float]] = clip_pair
        self.cat_encoding: str = cat_encoding
        self.fill_value: float = float(fill_value)
        self.dtype: Optional[Any] = dtype
        self.target_dtype: Optional[Any] = target_dtype

        self._fitted: bool = False
        self._num_stats: Dict[str, Dict[str, Any]] = {}
        self._cat_categories: Dict[str, List[Any]] = {}
        self._cat_maps: Dict[str, Dict[Any, int]] = {}
        self._cat_frequencies: Dict[str, Dict[Any, float]] = {}
        self._datetime_components: Dict[str, List[str]] = {}
        self.feature_names: List[str] = []
        self.cardinalities: Tuple[int, ...] = ()

    @staticmethod
    def _validate_col_groups(
        num_t: Tuple[str, ...],
        cat_t: Tuple[str, ...],
        dt_t: Tuple[str, ...],
        target_col: Optional[str],
    ) -> None:
        all_groups = list(num_t) + list(cat_t) + list(dt_t)
        if target_col is not None:
            all_groups.append(target_col)
        if len(all_groups) != len(set(all_groups)):
            raise ValueError(
                "colunas não podem se repetir entre num_cols, cat_cols, datetime_cols e target_col"
            )

    @property
    def is_fitted(self) -> bool:
        """Indica se o pré-processador já foi ajustado com :meth:`fit` ou carregado."""
        return self._fitted

    @property
    def category_maps(self) -> Dict[str, Dict[Any, int]]:
        """Mapa ``{coluna: {categoria: indice}}`` (``1..K``; ``0`` reservado para ``<UNK>``)."""
        return {col: dict(mapping) for col, mapping in self._cat_maps.items()}

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("chame fit() ou load_state_dict() antes de transformar dados")

    def fit(self, df: Any) -> "DataFramePreprocessor":
        """Estima estatísticas de imputação, recorte, escala e vocabulários sem vazamento."""
        all_cols = _validate_dataframe(df)
        n_rows = _df_len(df)
        if n_rows < 1:
            raise ValueError("DataFrame de ajuste não pode estar vazio")
        if not (self.num_cols or self.cat_cols or self.datetime_cols):
            raise ValueError("informe ao menos uma coluna em num_cols, cat_cols ou datetime_cols")

        for col in (*self.num_cols, *self.cat_cols, *self.datetime_cols):
            if col not in all_cols:
                raise ValueError(f"coluna ausente no DataFrame: {col!r}")

        num_stats: Dict[str, Dict[str, Any]] = {}
        for col in self.num_cols:
            raw = _extract_float_col(df, col)
            finite_mask = np.isfinite(raw)
            finite_vals = raw[finite_mask]
            if self.impute == "constant" or finite_vals.size == 0:
                imp_val = float(self.fill_value)
            elif self.impute == "median":
                imp_val = float(np.median(finite_vals))
            else:
                imp_val = float(np.mean(finite_vals))

            imputed = np.where(finite_mask, raw, imp_val)
            clip_bounds: Optional[Tuple[float, float]] = None
            if self.clip_quantiles is not None:
                q_lo, q_hi = self.clip_quantiles
                if finite_vals.size > 0:
                    lo_val, hi_val = np.quantile(finite_vals, [q_lo, q_hi])
                    clip_bounds = (float(lo_val), float(hi_val))
                else:
                    clip_bounds = (imp_val, imp_val)
                imputed = np.clip(imputed, clip_bounds[0], clip_bounds[1])

            if self.scale == "none":
                center, sc = 0.0, 1.0
            elif self.scale == "standard":
                center = float(np.mean(imputed))
                std_val = float(np.std(imputed))
                sc = std_val if std_val > 1e-12 else 1.0
            elif self.scale == "minmax":
                mn = float(np.min(imputed))
                mx = float(np.max(imputed))
                span = mx - mn
                center = mn
                sc = span if span > 1e-12 else 1.0
            else:  # robust
                q25, med, q75 = np.quantile(imputed, [0.25, 0.5, 0.75])
                iqr = float(q75 - q25)
                center = float(med)
                sc = iqr if iqr > 1e-12 else 1.0

            num_stats[col] = {
                "impute": imp_val,
                "clip": list(clip_bounds) if clip_bounds is not None else None,
                "center": center,
                "scale": sc,
            }

        cat_categories: Dict[str, List[Any]] = {}
        cat_maps: Dict[str, Dict[Any, int]] = {}
        cat_frequencies: Dict[str, Dict[Any, float]] = {}
        for col in self.cat_cols:
            raw_vals = _col_to_numpy(df, col).tolist()
            counts: Dict[Any, int] = {}
            valid_total = 0
            for raw_v in raw_vals:
                if _is_missing(raw_v):
                    continue
                val = _normalize_scalar(raw_v)
                counts[val] = counts.get(val, 0) + 1
                valid_total += 1
            uniques = sorted(counts.keys(), key=_sort_key_deterministic)
            cat_categories[col] = uniques
            cat_maps[col] = {val: idx + 1 for idx, val in enumerate(uniques)}
            denom = float(max(valid_total, 1))
            cat_frequencies[col] = {val: counts[val] / denom for val in uniques}

        dt_components: Dict[str, List[str]] = {}
        for col in self.datetime_cols:
            raw_vals = _datetime_col_values(df, col)
            has_month = False
            has_dow = False
            has_hour = False
            any_valid = False
            for raw_v in raw_vals:
                parsed = _parse_datetime_parts(raw_v)
                if parsed is None:
                    continue
                any_valid = True
                has_month = has_month or ("month" in parsed)
                has_dow = has_dow or ("dayofweek" in parsed)
                has_hour = has_hour or ("hour" in parsed)
            if not any_valid:
                comps = ["month", "dayofweek", "hour"]
            else:
                comps = [
                    c
                    for c, flag in (
                        ("month", has_month),
                        ("dayofweek", has_dow),
                        ("hour", has_hour),
                    )
                    if flag
                ]
            dt_components[col] = comps

        self._num_stats = num_stats
        self._cat_categories = cat_categories
        self._cat_maps = cat_maps
        self._cat_frequencies = cat_frequencies
        self._datetime_components = dt_components
        self._rebuild_metadata()
        self._fitted = True
        return self

    def _rebuild_metadata(self) -> None:
        """Reconstrói ``feature_names`` (colunas de ``x_num``) e ``cardinalities``."""
        names: List[str] = list(self.num_cols)
        for col in self.datetime_cols:
            for comp in self._datetime_components[col]:
                names.append(f"{col}_{comp}_sin")
                names.append(f"{col}_{comp}_cos")
        if self.cat_encoding == "onehot":
            for col in self.cat_cols:
                for val in self._cat_categories[col]:
                    names.append(f"{col}={val}")
            cards: Tuple[int, ...] = ()
        elif self.cat_encoding == "frequency":
            for col in self.cat_cols:
                names.append(f"{col}_freq")
            cards = ()
        else:
            cards = tuple(len(self._cat_categories[col]) + 1 for col in self.cat_cols)
        self.feature_names = names
        self.cardinalities = cards

    def transform(self, df: Any) -> Dict[str, Any]:
        """Transforma um DataFrame usando apenas estatísticas ajustadas no treino.

        Retorna dicionário com ``x_num``, ``x_cat``, ``y``, ``feature_names`` e
        ``cardinalities``. Categorias não vistas no ajuste recebem índice ``0``
        (``<UNK>``) em modo ``ordinal``, vetor nulo em ``onehot`` e ``0.0`` em
        ``frequency``.
        """
        self._require_fitted()
        all_cols = _validate_dataframe(df)
        for col in (*self.num_cols, *self.cat_cols, *self.datetime_cols):
            if col not in all_cols:
                raise ValueError(f"coluna ausente no DataFrame: {col!r}")

        n_rows = _df_len(df)
        dt = np.dtype(get_default_dtype() if self.dtype is None else self.dtype)
        num_blocks: List[np.ndarray] = []

        if self.num_cols:
            cols_arr: List[np.ndarray] = []
            for col in self.num_cols:
                stats = self._num_stats[col]
                raw = _extract_float_col(df, col)
                vals = np.where(np.isfinite(raw), raw, float(stats["impute"]))
                if stats["clip"] is not None:
                    lo_v, hi_v = stats["clip"]
                    vals = np.clip(vals, float(lo_v), float(hi_v))
                vals = (vals - float(stats["center"])) / float(stats["scale"])
                cols_arr.append(vals.astype(dt, copy=False))
            num_blocks.append(np.column_stack(cols_arr))

        if self.datetime_cols:
            dt_cols_arr: List[np.ndarray] = []
            for col in self.datetime_cols:
                comps = self._datetime_components[col]
                raw_vals = _datetime_col_values(df, col)
                block = np.zeros((n_rows, len(comps) * 2), dtype=dt)
                for row_i, raw_v in enumerate(raw_vals):
                    parsed = _parse_datetime_parts(raw_v)
                    if parsed is None:
                        continue
                    for c_idx, comp in enumerate(comps):
                        if comp in parsed:
                            s_val, c_val = _cyclical_pair(parsed[comp], comp)
                            block[row_i, 2 * c_idx] = s_val
                            block[row_i, 2 * c_idx + 1] = c_val
                dt_cols_arr.append(block)
            num_blocks.append(np.concatenate(dt_cols_arr, axis=1))

        x_cat: Optional[np.ndarray] = None
        if self.cat_cols:
            if self.cat_encoding == "ordinal":
                cat_arrays: List[np.ndarray] = []
                for col in self.cat_cols:
                    mapping = self._cat_maps[col]
                    raw_vals = _col_to_numpy(df, col).tolist()
                    codes = [
                        0 if _is_missing(v) else mapping.get(_normalize_scalar(v), 0)
                        for v in raw_vals
                    ]
                    cat_arrays.append(np.asarray(codes, dtype=np.int64))
                x_cat = np.stack(cat_arrays, axis=1)
            elif self.cat_encoding == "onehot":
                oh_blocks: List[np.ndarray] = []
                for col in self.cat_cols:
                    uniques = self._cat_categories[col]
                    idx_map = {val: i for i, val in enumerate(uniques)}
                    raw_vals = _col_to_numpy(df, col).tolist()
                    mat = np.zeros((n_rows, len(uniques)), dtype=dt)
                    for row_i, raw_v in enumerate(raw_vals):
                        if _is_missing(raw_v):
                            continue
                        pos = idx_map.get(_normalize_scalar(raw_v))
                        if pos is not None:
                            mat[row_i, pos] = 1.0
                    oh_blocks.append(mat)
                if oh_blocks:
                    concat_oh = np.concatenate(oh_blocks, axis=1)
                    if concat_oh.shape[1] > 0:
                        num_blocks.append(concat_oh)
            else:  # frequency
                freq_cols: List[np.ndarray] = []
                for col in self.cat_cols:
                    fmap = self._cat_frequencies[col]
                    raw_vals = _col_to_numpy(df, col).tolist()
                    arr = np.asarray(
                        [
                            0.0 if _is_missing(v) else fmap.get(_normalize_scalar(v), 0.0)
                            for v in raw_vals
                        ],
                        dtype=dt,
                    )
                    freq_cols.append(arr)
                num_blocks.append(np.column_stack(freq_cols))

        x_num: Optional[np.ndarray] = (
            np.concatenate(num_blocks, axis=1).astype(dt, copy=False) if num_blocks else None
        )

        y: Optional[np.ndarray] = None
        if self.target_col is not None and self.target_col in all_cols:
            y = _extract_target_array(df, self.target_col, dt, self.target_dtype)

        return {
            "x_num": x_num,
            "x_cat": x_cat,
            "y": y,
            "feature_names": list(self.feature_names),
            "cardinalities": tuple(self.cardinalities),
        }

    def fit_transform(self, df: Any) -> Dict[str, Any]:
        """Ajusta no DataFrame de treino e devolve imediatamente o lote transformado."""
        return self.fit(df).transform(df)

    def inverse_transform_num(self, x_num: Any) -> np.ndarray:
        """Reverte o escalonamento das colunas em ``num_cols`` para a escala original."""
        self._require_fitted()
        if not self.num_cols:
            raise ValueError("nenhuma coluna numérica configurada em num_cols")
        raw = x_num.data if hasattr(x_num, "data") and not isinstance(x_num, np.ndarray) else x_num
        arr = np.asarray(raw, dtype=np.float64)
        n_num = len(self.num_cols)
        if arr.ndim == 1:
            if arr.shape[0] == n_num:
                sub = arr
            elif arr.shape[0] == len(self.feature_names):
                sub = arr[:n_num]
            else:
                raise ValueError(
                    f"esperado vetor de tamanho {n_num} ou {len(self.feature_names)}; "
                    f"recebeu {arr.shape}"
                )
        elif arr.ndim == 2:
            if arr.shape[1] == n_num:
                sub = arr
            elif arr.shape[1] == len(self.feature_names):
                sub = arr[:, :n_num]
            else:
                raise ValueError(
                    f"esperado {n_num} ou {len(self.feature_names)} colunas; recebeu {arr.shape}"
                )
        else:
            raise ValueError(f"x_num deve ser 1D ou 2D; recebeu shape {arr.shape}")

        centers = np.asarray(
            [self._num_stats[c]["center"] for c in self.num_cols], dtype=np.float64
        )
        scales = np.asarray(
            [self._num_stats[c]["scale"] for c in self.num_cols], dtype=np.float64
        )
        return sub * scales + centers

    def state_dict(self) -> Dict[str, Any]:
        """Exporta o estado completo em formato 100% serializável em JSON."""
        self._require_fitted()
        return {
            "schema_version": self.schema_version,
            "fitted": True,
            "num_cols": list(self.num_cols),
            "cat_cols": list(self.cat_cols),
            "datetime_cols": list(self.datetime_cols),
            "target_col": self.target_col,
            "impute": self.impute,
            "scale": self.scale,
            "clip_quantiles": (
                [float(self.clip_quantiles[0]), float(self.clip_quantiles[1])]
                if self.clip_quantiles is not None
                else None
            ),
            "cat_encoding": self.cat_encoding,
            "fill_value": float(self.fill_value),
            "dtype": np.dtype(self.dtype).name if self.dtype is not None else None,
            "target_dtype": (
                np.dtype(self.target_dtype).name if self.target_dtype is not None else None
            ),
            "num_stats": {
                col: {
                    "impute": float(st["impute"]),
                    "clip": [float(st["clip"][0]), float(st["clip"][1])]
                    if st["clip"] is not None
                    else None,
                    "center": float(st["center"]),
                    "scale": float(st["scale"]),
                }
                for col, st in self._num_stats.items()
            },
            "cat_categories": {col: list(vals) for col, vals in self._cat_categories.items()},
            "cat_frequencies": {
                col: [[k, float(v)] for k, v in fmap.items()]
                for col, fmap in self._cat_frequencies.items()
            },
            "datetime_components": {
                col: list(comps) for col, comps in self._datetime_components.items()
            },
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> "DataFramePreprocessor":
        """Restaura o pré-processador a partir de um dicionário gerado por :meth:`state_dict`."""
        if not isinstance(state, Mapping):
            raise ValueError("state deve ser um mapeamento válido")
        if state.get("schema_version") != self.schema_version or not state.get("fitted"):
            raise ValueError("estado incompatível ou não ajustado para DataFramePreprocessor")
        required = (
            "num_cols",
            "cat_cols",
            "datetime_cols",
            "impute",
            "scale",
            "cat_encoding",
            "fill_value",
            "num_stats",
            "cat_categories",
            "cat_frequencies",
            "datetime_components",
        )
        missing = [k for k in required if k not in state]
        if missing:
            raise ValueError(f"chaves obrigatórias ausentes no estado: {missing}")
        impute = str(state["impute"])
        scale = str(state["scale"])
        cat_encoding = str(state["cat_encoding"])
        if impute not in _VALID_IMPUTE or scale not in _VALID_SCALE:
            raise ValueError("parâmetros impute/scale inválidos no estado")
        if cat_encoding not in _VALID_CAT_ENCODING:
            raise ValueError("parâmetro cat_encoding inválido no estado")

        num_t = tuple(state["num_cols"])
        cat_t = tuple(state["cat_cols"])
        dt_t = tuple(state["datetime_cols"])
        target_col = state.get("target_col")
        self._validate_col_groups(num_t, cat_t, dt_t, target_col)

        clip_raw = state.get("clip_quantiles")
        clip_pair = (float(clip_raw[0]), float(clip_raw[1])) if clip_raw is not None else None

        self.num_cols = num_t
        self.cat_cols = cat_t
        self.datetime_cols = dt_t
        self.target_col = target_col
        self.impute = impute
        self.scale = scale
        self.clip_quantiles = clip_pair
        self.cat_encoding = cat_encoding
        self.fill_value = float(state["fill_value"])
        self.dtype = np.dtype(state["dtype"]) if state.get("dtype") is not None else None
        self.target_dtype = (
            np.dtype(state["target_dtype"]) if state.get("target_dtype") is not None else None
        )

        self._num_stats = {
            col: {
                "impute": float(st["impute"]),
                "clip": [float(st["clip"][0]), float(st["clip"][1])]
                if st.get("clip") is not None
                else None,
                "center": float(st["center"]),
                "scale": float(st["scale"]),
            }
            for col, st in state["num_stats"].items()
        }
        self._cat_categories = {
            col: [_normalize_scalar(v) for v in vals]
            for col, vals in state["cat_categories"].items()
        }
        self._cat_maps = {
            col: {val: idx + 1 for idx, val in enumerate(vals)}
            for col, vals in self._cat_categories.items()
        }
        self._cat_frequencies = {
            col: {_normalize_scalar(k): float(v) for k, v in pairs}
            for col, pairs in state["cat_frequencies"].items()
        }
        self._datetime_components = {
            col: list(comps) for col, comps in state["datetime_components"].items()
        }
        self._rebuild_metadata()
        self._fitted = True
        return self


class DataFrameDataset(Dataset):
    """Dataset vetorizado a partir de um ``pandas.DataFrame`` para ``DataLoader``.

    Aceita tanto um ``DataFrame`` bruto quanto um :class:`DataFramePreprocessor`
    já ajustado, além de colunas categóricas (com ``cardinalities`` e
    ``category_maps`` reutilizáveis sem vazamento), coluna alvo opcional e
    coluna de pesos por amostra (``weight_col``). Rejeita ``NaN``/``Inf`` a menos
    que o tratamento seja delegado a ``preprocessor``.
    """

    def __init__(
        self,
        df: Any,
        feature_cols: Optional[Sequence[str]] = None,
        target_col: Optional[str] = None,
        cat_cols: Sequence[str] = (),
        category_maps: Optional[Mapping[str, Mapping[Any, int]]] = None,
        dtype: Optional[Any] = None,
        target_dtype: Optional[Any] = None,
        weight_col: Optional[str] = None,
        preprocessor: Optional[DataFramePreprocessor] = None,
        allow_unknown_categories: bool = False,
    ) -> None:
        all_cols = _validate_dataframe(df)
        if weight_col is not None and weight_col not in all_cols:
            raise ValueError(f"weight_col ausente no DataFrame: {weight_col!r}")

        dt = np.dtype(get_default_dtype() if dtype is None else dtype)
        self.weight_col: Optional[str] = weight_col
        self.allow_unknown_categories: bool = bool(allow_unknown_categories)
        self.category_maps: Dict[str, Dict[Any, int]] = {}
        self.cardinalities: Tuple[int, ...] = ()
        self.x_num: Optional[np.ndarray] = None
        self.x_cat: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None
        self.weights: Optional[np.ndarray] = None

        if preprocessor is not None:
            if not isinstance(preprocessor, DataFramePreprocessor):
                raise TypeError("preprocessor deve ser uma instância de DataFramePreprocessor")
            if not preprocessor.is_fitted:
                raise RuntimeError(
                    "preprocessor deve ser ajustado com fit() antes de criar DataFrameDataset"
                )
            transformed = preprocessor.transform(df)
            self.x_num = (
                transformed["x_num"].astype(dt, copy=False)
                if transformed["x_num"] is not None
                else None
            )
            self.x_cat = transformed["x_cat"]
            self.cardinalities = tuple(transformed["cardinalities"])
            self.category_maps = preprocessor.category_maps
            self.feature_cols = tuple(transformed["feature_names"])
            self.cat_cols = tuple(preprocessor.cat_cols)
            if target_col is not None:
                if target_col not in all_cols:
                    raise ValueError(f"target_col ausente no DataFrame: {target_col!r}")
                self.target_col = target_col
                self.y = _extract_target_array(df, target_col, dt, target_dtype)
            else:
                self.target_col = preprocessor.target_col
                y_pre = transformed["y"]
                if y_pre is not None and target_dtype is not None:
                    y_pre = y_pre.astype(target_dtype)
                self.y = y_pre
        else:
            cat_list = list(cat_cols)
            if target_col is not None and target_col not in all_cols:
                raise ValueError(f"target_col ausente no DataFrame: {target_col!r}")
            for col in cat_list:
                if col not in all_cols:
                    raise ValueError(f"coluna categórica ausente no DataFrame: {col!r}")

            if feature_cols is None:
                excluded = set(cat_list)
                if target_col is not None:
                    excluded.add(target_col)
                if weight_col is not None:
                    excluded.add(weight_col)
                num_list = [c for c in all_cols if c not in excluded]
            else:
                num_list = list(feature_cols)
                for col in num_list:
                    if col not in all_cols:
                        raise ValueError(f"coluna numérica ausente no DataFrame: {col!r}")

            if not num_list and not cat_list:
                raise ValueError("informe ao menos uma coluna numérica ou categórica")

            self.feature_cols = tuple(num_list)
            self.cat_cols = tuple(cat_list)
            self.target_col = target_col

            if num_list:
                arr = np.column_stack([_extract_float_col(df, c) for c in num_list]).astype(
                    dt, copy=False
                )
                if not np.isfinite(arr).all():
                    raise ValueError("colunas numéricas contêm NaN ou infinito")
                self.x_num = arr

            if cat_list:
                cat_arrays: List[np.ndarray] = []
                cards: List[int] = []
                for col in cat_list:
                    raw_vals = _col_to_numpy(df, col).tolist()
                    if category_maps is not None and col in category_maps:
                        mapping = {
                            _normalize_scalar(k): int(v) for k, v in category_maps[col].items()
                        }
                        if self.allow_unknown_categories:
                            used_vals = set(mapping.values())
                            unk_idx = 0 if 0 not in used_vals else max(used_vals) + 1
                            codes = [
                                unk_idx
                                if _is_missing(v)
                                else mapping.get(_normalize_scalar(v), unk_idx)
                                for v in raw_vals
                            ]
                            card = max(max(used_vals, default=-1), unk_idx) + 1
                        else:
                            codes = []
                            for v in raw_vals:
                                nv = _normalize_scalar(v)
                                if _is_missing(v) or nv not in mapping:
                                    raise ValueError(f"categoria desconhecida em {col!r}: {v!r}")
                                codes.append(mapping[nv])
                            card = (max(mapping.values()) + 1) if mapping else 0
                    elif self.allow_unknown_categories:
                        uniques = sorted(
                            {_normalize_scalar(v) for v in raw_vals if not _is_missing(v)},
                            key=_sort_key_deterministic,
                        )
                        mapping = {v: i + 1 for i, v in enumerate(uniques)}
                        codes = [
                            0 if _is_missing(v) else mapping[_normalize_scalar(v)]
                            for v in raw_vals
                        ]
                        card = len(mapping) + 1
                    else:
                        norm_vals = []
                        for v in raw_vals:
                            if _is_missing(v):
                                raise ValueError(f"categoria ausente em {col!r}")
                            norm_vals.append(_normalize_scalar(v))
                        uniques = sorted(set(norm_vals), key=_sort_key_deterministic)
                        mapping = {v: i for i, v in enumerate(uniques)}
                        codes = [mapping[v] for v in norm_vals]
                        card = len(mapping)
                    self.category_maps[col] = mapping
                    cards.append(card)
                    cat_arrays.append(np.asarray(codes, dtype=np.int64))
                self.cardinalities = tuple(cards)
                self.x_cat = np.stack(cat_arrays, axis=1)

            if target_col is not None:
                self.y = _extract_target_array(df, target_col, dt, target_dtype)

        if weight_col is not None:
            w_arr = _extract_float_col(df, weight_col).astype(dt, copy=False)
            if not np.isfinite(w_arr).all() or (w_arr < 0).any():
                raise ValueError("weight_col deve conter apenas valores finitos e não negativos")
            self.weights = w_arr

        ref = self.x_num if self.x_num is not None else self.x_cat
        if ref is None:
            raise ValueError("dataset deve conter ao menos features numéricas ou categóricas")
        self._length = int(ref.shape[0])

    def _arrays(self) -> Tuple[np.ndarray, ...]:
        parts: List[np.ndarray] = []
        if self.x_num is not None:
            parts.append(self.x_num)
        if self.x_cat is not None:
            parts.append(self.x_cat)
        if self.y is not None:
            parts.append(self.y)
        if self.weights is not None:
            parts.append(self.weights)
        return tuple(parts)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, ...]:
        return tuple(arr[idx] for arr in self._arrays())

    def get_batch(self, indices: np.ndarray) -> Tuple[np.ndarray, ...]:
        """Indexação vetorizada em lote para ``DataLoader`` sem overhead de loop Python."""
        return tuple(arr[indices] for arr in self._arrays())


def split_dataframe(
    df: Any,
    *,
    target_col: Optional[str] = None,
    group_col: Optional[str] = None,
    time_col: Optional[str] = None,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> Tuple[Any, Any, Any]:
    """Divide um DataFrame em ``(train_df, val_df, test_df)`` sem vazamento via ``.iloc``.

    Suporta divisão cronológica (``time_col`` ordenado de forma crescente),
    disjunta por grupo (``group_col``), estratificada por classe (``target_col``)
    ou aleatória reprodutível (``seed``).
    """
    all_cols = _validate_dataframe(df)
    if not hasattr(df, "iloc"):
        raise TypeError("df deve suportar indexação .iloc")
    for name, val in (("val_size", val_size), ("test_size", test_size)):
        if isinstance(val, bool) or not math.isfinite(float(val)) or not (0.0 <= float(val) < 1.0):
            raise ValueError(f"{name} deve estar em [0.0, 1.0)")
    v_frac, t_frac = float(val_size), float(test_size)
    if v_frac + t_frac >= 1.0:
        raise ValueError("val_size + test_size deve ser estritamente menor que 1.0")
    strategies = [c for c in (time_col, group_col, target_col) if c is not None]
    if len(strategies) > 1:
        raise ValueError("informe no máximo um entre time_col, group_col e target_col")

    n = _df_len(df)
    if n < 1:
        raise ValueError("DataFrame não pode estar vazio")
    n_test = int(round(n * t_frac)) if t_frac > 0.0 else 0
    n_val = int(round(n * v_frac)) if v_frac > 0.0 else 0
    if t_frac > 0.0 and n_test == 0 and n >= 3:
        n_test = 1
    if v_frac > 0.0 and n_val == 0 and n - n_test >= 2:
        n_val = 1
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f"amostras insuficientes ({n}) para as frações solicitadas")

    rng = np.random.default_rng(seed)

    if time_col is not None:
        if time_col not in all_cols:
            raise ValueError(f"time_col ausente no DataFrame: {time_col!r}")
        t_vals = _col_to_numpy(df, time_col)
        _check_no_missing_col(t_vals, "time_col")
        order = np.argsort(t_vals, kind="stable")
        train_idx = order[:n_train]
        val_idx = order[n_train : n_train + n_val]
        test_idx = order[n_train + n_val :]
    elif group_col is not None:
        if group_col not in all_cols:
            raise ValueError(f"group_col ausente no DataFrame: {group_col!r}")
        g_arr = _col_to_numpy(df, group_col)
        _check_no_missing_col(g_arr, "group_col")
        groups_by_val: Dict[Any, List[int]] = {}
        for row_i, raw_g in enumerate(g_arr.tolist()):
            key = _normalize_scalar(raw_g)
            groups_by_val.setdefault(key, []).append(row_i)
        unique_groups = sorted(groups_by_val.keys(), key=_sort_key_deterministic)
        targets = [n_train, n_val, n_test]
        active = [s for s, tgt in enumerate(targets) if tgt > 0]
        if len(unique_groups) < len(active):
            raise ValueError(
                f"são necessários ao menos {len(active)} grupos distintos; "
                f"encontrados {len(unique_groups)}"
            )
        perm = rng.permutation(len(unique_groups))
        ordered_groups = [unique_groups[int(i)] for i in perm]
        buckets: List[List[int]] = [[], [], []]
        sizes = [0, 0, 0]
        total_g = len(ordered_groups)
        for pos, g_key in enumerate(ordered_groups):
            rem_groups = total_g - pos
            empty_active = [s for s in active if sizes[s] == 0]
            if rem_groups == len(empty_active):
                chosen = empty_active[0]
            else:
                chosen = max(
                    active,
                    key=lambda s: ((targets[s] - sizes[s]) / float(targets[s]), -s),
                )
            rows = groups_by_val[g_key]
            buckets[chosen].extend(rows)
            sizes[chosen] += len(rows)
        train_idx = np.sort(np.asarray(buckets[0], dtype=np.int64))
        val_idx = np.sort(np.asarray(buckets[1], dtype=np.int64))
        test_idx = np.sort(np.asarray(buckets[2], dtype=np.int64))
    elif target_col is not None:
        if target_col not in all_cols:
            raise ValueError(f"target_col ausente no DataFrame: {target_col!r}")
        y_arr = _col_to_numpy(df, target_col)
        _check_no_missing_col(y_arr, "target_col")
        by_class: Dict[Any, List[int]] = {}
        for row_i, raw_y in enumerate(y_arr.tolist()):
            key = _normalize_scalar(raw_y)
            by_class.setdefault(key, []).append(row_i)
        fracs = (1.0 - v_frac - t_frac, v_frac, t_frac)
        targets = [n_train, n_val, n_test]
        buckets = [[], [], []]
        counts_so_far = [0, 0, 0]
        for cls_key in sorted(by_class.keys(), key=_sort_key_deterministic):
            cls_idx = np.asarray(by_class[cls_key], dtype=np.int64)
            rng.shuffle(cls_idx)
            m = cls_idx.size
            alloc = [int(math.floor(m * f)) if f > 0.0 else 0 for f in fracs]
            rem = m - sum(alloc)
            if rem > 0:
                rems = [m * fracs[s] - alloc[s] for s in range(3)]
                active_s = [s for s in range(3) if fracs[s] > 0.0]
                for _ in range(rem):
                    pick = max(
                        active_s,
                        key=lambda s: (rems[s], targets[s] - counts_so_far[s] - alloc[s], -s),
                    )
                    alloc[pick] += 1
                    rems[pick] = -1.0
            cursor = 0
            for s in range(3):
                take = alloc[s]
                if take > 0:
                    buckets[s].extend(cls_idx[cursor : cursor + take].tolist())
                    counts_so_far[s] += take
                    cursor += take
        for s in range(3):
            arr_s = np.asarray(buckets[s], dtype=np.int64)
            rng.shuffle(arr_s)
            buckets[s] = arr_s.tolist()
        train_idx = np.asarray(buckets[0], dtype=np.int64)
        val_idx = np.asarray(buckets[1], dtype=np.int64)
        test_idx = np.asarray(buckets[2], dtype=np.int64)
    else:
        perm = rng.permutation(n)
        train_idx = perm[:n_train]
        val_idx = perm[n_train : n_train + n_val]
        test_idx = perm[n_train + n_val :]

    return (
        df.iloc[train_idx.tolist()],
        df.iloc[val_idx.tolist()],
        df.iloc[test_idx.tolist()],
    )


def add_lag_rolling_features(
    df: Any,
    target_col: str,
    *,
    lags: Sequence[int] = (1, 2, 3),
    windows: Sequence[int] = (3, 7),
    entity_col: Optional[str] = None,
    time_col: Optional[str] = None,
    dropna: bool = True,
    pandas_module: Any = None,
) -> Any:
    """Cria atributos estritamente causais de defasagem e janelas móveis sem vazamento futuro.

    Para cada ``lag`` gera ``{target_col}_lag_{lag}`` equivalente a ``.shift(lag)``.
    Para cada janela ``w`` gera ``{target_col}_roll_mean_{w}`` e
    ``{target_col}_roll_std_{w}`` sobre os ``w`` valores estritamente anteriores
    (``.shift(1).rolling(w)``, ``ddof=0``), isolados por ``entity_col`` quando
    fornecido.
    """
    all_cols = _validate_dataframe(df)
    if target_col not in all_cols:
        raise ValueError(f"target_col ausente no DataFrame: {target_col!r}")
    if entity_col is not None and entity_col not in all_cols:
        raise ValueError(f"entity_col ausente no DataFrame: {entity_col!r}")
    if time_col is not None and time_col not in all_cols:
        raise ValueError(f"time_col ausente no DataFrame: {time_col!r}")

    lag_list = [_check_positive_int(k, "lag") for k in lags]
    win_list = [_check_positive_int(w, "window") for w in windows]

    n = _df_len(df)
    y_all = _extract_float_col(df, target_col)
    t_vals = _col_to_numpy(df, time_col) if time_col is not None else None
    if t_vals is not None:
        _check_no_missing_col(t_vals, "time_col")

    groups_order: List[np.ndarray] = []
    if entity_col is not None:
        ent_arr = _col_to_numpy(df, entity_col)
        _check_no_missing_col(ent_arr, "entity_col")
        grouped: Dict[Any, List[int]] = {}
        for idx, raw_e in enumerate(ent_arr.tolist()):
            grouped.setdefault(_normalize_scalar(raw_e), []).append(idx)
        for rows in grouped.values():
            idx_arr = np.asarray(rows, dtype=np.int64)
            if t_vals is not None:
                idx_arr = idx_arr[np.argsort(t_vals[idx_arr], kind="stable")]
            groups_order.append(idx_arr)
        row_order = (
            np.concatenate(groups_order) if groups_order else np.empty(0, dtype=np.int64)
        )
    else:
        row_order = (
            np.argsort(t_vals, kind="stable")
            if t_vals is not None
            else np.arange(n, dtype=np.int64)
        )
        groups_order = [row_order]

    out_arrays: Dict[str, np.ndarray] = {
        col: _col_to_numpy(df, col)[row_order] for col in all_cols
    }

    new_arrays: Dict[str, np.ndarray] = {}
    for k in lag_list:
        new_arrays[f"{target_col}_lag_{k}"] = np.full(n, np.nan, dtype=np.float64)
    for w in win_list:
        new_arrays[f"{target_col}_roll_mean_{w}"] = np.full(n, np.nan, dtype=np.float64)
        new_arrays[f"{target_col}_roll_std_{w}"] = np.full(n, np.nan, dtype=np.float64)

    offset = 0
    for grp_idx in groups_order:
        length = int(grp_idx.size)
        if length == 0:
            continue
        y_grp = y_all[grp_idx]
        for k in lag_list:
            if k < length:
                new_arrays[f"{target_col}_lag_{k}"][offset + k : offset + length] = y_grp[:-k]
        for w in win_list:
            if length > w:
                win_view = np.lib.stride_tricks.sliding_window_view(y_grp[:-1], window_shape=w)
                valid = np.isfinite(win_view).all(axis=1)
                if valid.any():
                    mean_slice = new_arrays[f"{target_col}_roll_mean_{w}"][
                        offset + w : offset + length
                    ]
                    std_slice = new_arrays[f"{target_col}_roll_std_{w}"][
                        offset + w : offset + length
                    ]
                    mean_slice[valid] = np.mean(win_view[valid], axis=1)
                    std_slice[valid] = np.std(win_view[valid], axis=1, ddof=0)
        offset += length

    def _export_col(arr: np.ndarray) -> Any:
        if np.issubdtype(arr.dtype, np.datetime64):
            return arr
        return arr.tolist()

    if dropna and new_arrays:
        keep = np.ones(n, dtype=bool)
        for arr in new_arrays.values():
            keep &= np.isfinite(arr)
        filtered: Dict[str, Any] = {
            col: _export_col(arr[keep]) for col, arr in out_arrays.items()
        }
        for name, arr in new_arrays.items():
            filtered[name] = arr[keep].tolist()
        return _make_dataframe_like(df, filtered, pandas_module=pandas_module)

    combined: Dict[str, Any] = {col: _export_col(arr) for col, arr in out_arrays.items()}
    for name, arr in new_arrays.items():
        combined[name] = arr.tolist()
    return _make_dataframe_like(df, combined, pandas_module=pandas_module)


def timeseries_from_dataframe(
    df: Any,
    value_cols: Sequence[str],
    seq_len: int,
    pred_len: int,
    stride: int = 1,
    time_col: Optional[str] = None,
    entity_col: Optional[str] = None,
    exog_cols: Sequence[str] = (),
    dtype: Optional[Any] = None,
) -> TensorDataset:
    """Constrói janelas deslizantes ``(X, Y)`` de séries temporais a partir de um DataFrame.

    Suporta painéis multi-entidade via ``entity_col`` (garantindo que nenhuma
    janela cruze fronteiras entre entidades) e covariáveis exógenas via
    ``exog_cols``, produzindo ``TensorDataset`` com ``X`` de shape
    ``(N, seq_len, C + E)`` e ``Y`` de shape ``(N, pred_len, C)``.
    """
    _check_positive_int(seq_len, "seq_len")
    _check_positive_int(pred_len, "pred_len")
    _check_positive_int(stride, "stride")

    all_cols = _validate_dataframe(df)
    cols = list(value_cols)
    if not cols:
        raise ValueError("value_cols não pode ser vazio")
    for col in cols:
        if col not in all_cols:
            raise ValueError(f"coluna de valor ausente no DataFrame: {col!r}")

    exog = list(exog_cols)
    for col in exog:
        if col not in all_cols:
            raise ValueError(f"coluna exógena ausente no DataFrame: {col!r}")
    if set(cols) & set(exog):
        raise ValueError("exog_cols não pode repetir colunas de value_cols")
    if time_col is not None and time_col not in all_cols:
        raise ValueError(f"time_col ausente no DataFrame: {time_col!r}")
    if entity_col is not None and entity_col not in all_cols:
        raise ValueError(f"entity_col ausente no DataFrame: {entity_col!r}")

    dt = np.dtype(get_default_dtype() if dtype is None else dtype)
    values = np.column_stack([_extract_float_col(df, c) for c in cols]).astype(dt, copy=False)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("colunas temporais devem ser 2D e conter apenas valores finitos")

    if exog:
        exog_vals = np.column_stack([_extract_float_col(df, c) for c in exog]).astype(
            dt, copy=False
        )
        if not np.isfinite(exog_vals).all():
            raise ValueError("exog_cols devem conter apenas valores finitos")
        x_source = np.concatenate([values, exog_vals], axis=1)
    else:
        x_source = values

    t_vals = _col_to_numpy(df, time_col) if time_col is not None else None
    if t_vals is not None:
        _check_no_missing_col(t_vals, "time_col")

    window = seq_len + pred_len
    step_x = np.arange(seq_len, dtype=np.int64)[None, :]
    step_y = seq_len + np.arange(pred_len, dtype=np.int64)[None, :]

    def _slice_entity(indices: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if t_vals is not None:
            indices = indices[np.argsort(t_vals[indices], kind="stable")]
        total = int(indices.size)
        if total < window:
            return None
        starts = np.arange(0, total - window + 1, stride, dtype=np.int64)
        x_block = x_source[indices]
        y_block = values[indices]
        return x_block[starts[:, None] + step_x], y_block[starts[:, None] + step_y]

    if entity_col is None:
        n_rows = values.shape[0]
        if n_rows < window:
            raise ValueError(f"série tem {n_rows} linhas; mínimo necessário é {window}")
        res = _slice_entity(np.arange(n_rows, dtype=np.int64))
        assert res is not None
        return TensorDataset(res[0], res[1])

    ent_arr = _col_to_numpy(df, entity_col)
    _check_no_missing_col(ent_arr, "entity_col")
    grouped: Dict[Any, List[int]] = {}
    for idx, raw_e in enumerate(ent_arr.tolist()):
        grouped.setdefault(_normalize_scalar(raw_e), []).append(idx)

    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    for rows in grouped.values():
        built = _slice_entity(np.asarray(rows, dtype=np.int64))
        if built is not None:
            x_parts.append(built[0])
            y_parts.append(built[1])

    if not x_parts:
        raise ValueError(f"nenhuma entidade possui ao menos {window} linhas para formar janelas")
    return TensorDataset(np.concatenate(x_parts, axis=0), np.concatenate(y_parts, axis=0))


def _ks_2samp_stat(u: np.ndarray, v: np.ndarray) -> float:
    """Estatística exata de Kolmogorov-Smirnov de duas amostras em ``[0, 1]``."""
    a = np.sort(np.asarray(u, dtype=np.float64).ravel())
    b = np.sort(np.asarray(v, dtype=np.float64).ravel())
    if a.size == 0 or b.size == 0:
        raise ValueError("amostras vazias para estatística KS")
    combined = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, combined, side="right") / float(a.size)
    cdf_b = np.searchsorted(b, combined, side="right") / float(b.size)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _categorical_psi(ref_vals: Sequence[Any], cur_vals: Sequence[Any], eps: float = 1e-6) -> float:
    """Calcula PSI discreto entre duas distribuições categóricas."""
    if not ref_vals or not cur_vals:
        raise ValueError("amostras categóricas não podem ser vazias")
    r_counts: Dict[Any, int] = {}
    c_counts: Dict[Any, int] = {}
    sentinel = "__MISSING__"
    for v in ref_vals:
        k = sentinel if _is_missing(v) else _normalize_scalar(v)
        r_counts[k] = r_counts.get(k, 0) + 1
    for v in cur_vals:
        k = sentinel if _is_missing(v) else _normalize_scalar(v)
        c_counts[k] = c_counts.get(k, 0) + 1
    all_keys = sorted(set(r_counts) | set(c_counts), key=_sort_key_deterministic)
    n_r = float(len(ref_vals))
    n_c = float(len(cur_vals))
    pr = np.maximum(np.asarray([r_counts.get(k, 0) / n_r for k in all_keys]), eps)
    pc = np.maximum(np.asarray([c_counts.get(k, 0) / n_c for k in all_keys]), eps)
    return float(np.sum((pc - pr) * np.log(pc / pr)))


def _is_numeric_column(df: Any, col: Any) -> bool:
    """Heurística para inferir se uma coluna é numérica sem importar pandas."""
    arr = _col_to_numpy(df, col)
    if arr.dtype.kind in "iuf":
        return True
    if arr.dtype.kind == "b":
        return False
    if arr.dtype == object:
        found = False
        for v in arr.ravel():
            if _is_missing(v):
                continue
            found = True
            if isinstance(v, (bool, np.bool_)) or not isinstance(
                v, (int, float, np.integer, np.floating)
            ):
                return False
        return found
    return False


def evaluate_dataframe_drift(
    ref_df: Any,
    cur_df: Any,
    *,
    num_cols: Optional[Sequence[str]] = None,
    cat_cols: Optional[Sequence[str]] = None,
    bins: int = 10,
    warn_psi: float = 0.1,
    drift_psi: float = 0.25,
    pandas_module: Any = None,
) -> Any:
    """Produz um painel de deriva de dados por coluna entre referência e produção.

    Combina :func:`minitorch.evaluation.psi_score`,
    :func:`minitorch.evaluation.wasserstein_1d` e a estatística exata de
    Kolmogorov-Smirnov de duas amostras, classificando cada coluna em
    ``"ok"``, ``"warning"`` ou ``"drift"``.
    """
    ref_cols = _validate_dataframe(ref_df)
    cur_cols = _validate_dataframe(cur_df)
    _check_positive_int(bins, "bins")
    if isinstance(warn_psi, bool) or isinstance(drift_psi, bool):
        raise ValueError("limiares warn_psi e drift_psi devem ser numéricos")
    w_thr, d_thr = float(warn_psi), float(drift_psi)
    if not (0.0 <= w_thr <= d_thr) or not math.isfinite(d_thr):
        raise ValueError("limiares devem satisfazer 0.0 <= warn_psi <= drift_psi")

    cur_set = set(cur_cols)
    if num_cols is None and cat_cols is None:
        common = [c for c in ref_cols if c in cur_set]
        num_list = [c for c in common if _is_numeric_column(ref_df, c)]
        cat_list = [c for c in common if c not in set(num_list)]
    else:
        num_list = list(num_cols) if num_cols is not None else []
        cat_list = list(cat_cols) if cat_cols is not None else []
        ref_set = set(ref_cols)
        for col in (*num_list, *cat_list):
            if col not in ref_set or col not in cur_set:
                raise ValueError(f"coluna ausente em ref_df ou cur_df: {col!r}")

    if not num_list and not cat_list:
        raise ValueError("nenhuma coluna válida encontrada para avaliação de deriva")

    out: Dict[str, List[Any]] = {
        "column": [],
        "kind": [],
        "psi": [],
        "ks_stat": [],
        "wasserstein_1d": [],
        "mean_shift": [],
        "status": [],
    }

    for col in num_list:
        r_raw = _extract_float_col(ref_df, col)
        c_raw = _extract_float_col(cur_df, col)
        r = r_raw[np.isfinite(r_raw)]
        c = c_raw[np.isfinite(c_raw)]
        if r.size == 0 or c.size == 0:
            raise ValueError(f"coluna numérica {col!r} não possui amostras finitas suficientes")
        psi_val = float(psi_score(r, c, bins=bins))
        ks_val = _ks_2samp_stat(r, c)
        w1_val = float(wasserstein_1d(r, c))
        m_shift = float(np.mean(c) - np.mean(r))
        status = "drift" if psi_val >= d_thr else ("warning" if psi_val >= w_thr else "ok")
        out["column"].append(col)
        out["kind"].append("numeric")
        out["psi"].append(psi_val)
        out["ks_stat"].append(ks_val)
        out["wasserstein_1d"].append(w1_val)
        out["mean_shift"].append(m_shift)
        out["status"].append(status)

    for col in cat_list:
        r_vals = _col_to_numpy(ref_df, col).tolist()
        c_vals = _col_to_numpy(cur_df, col).tolist()
        psi_val = _categorical_psi(r_vals, c_vals)
        status = "drift" if psi_val >= d_thr else ("warning" if psi_val >= w_thr else "ok")
        out["column"].append(col)
        out["kind"].append("categorical")
        out["psi"].append(psi_val)
        out["ks_stat"].append(float("nan"))
        out["wasserstein_1d"].append(float("nan"))
        out["mean_shift"].append(float("nan"))
        out["status"].append(status)

    return _make_dataframe_like(ref_df, out, pandas_module=pandas_module)


def fairness_dataframe_report(
    df: Any,
    y_true_col: str,
    y_pred_col: str,
    sensitive_col: str,
    *,
    pandas_module: Any = None,
) -> Any:
    """Gera relatório tabular de auditoria de justiça algorítmica por grupo sensível.

    Calcula contagem, acurácia, taxa de seleção positiva, TPR, FPR por grupo e
    integra :func:`minitorch.evaluation.demographic_parity_difference` e
    :func:`minitorch.evaluation.equalized_odds_difference`.
    """
    all_cols = _validate_dataframe(df)
    for name, col in (
        ("y_true_col", y_true_col),
        ("y_pred_col", y_pred_col),
        ("sensitive_col", sensitive_col),
    ):
        if col not in all_cols:
            raise ValueError(f"{name} ausente no DataFrame: {col!r}")

    y_true = _extract_float_col(df, y_true_col)
    y_pred = _extract_float_col(df, y_pred_col)
    if y_true.size == 0 or not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("y_true_col e y_pred_col devem ser não vazios e finitos")

    s_arr = _col_to_numpy(df, sensitive_col)
    _check_no_missing_col(s_arr, "sensitive_col")
    s_norm = [_normalize_scalar(v) for v in s_arr.tolist()]
    groups = sorted(set(s_norm), key=_sort_key_deterministic)
    g_to_id = {g: i for i, g in enumerate(groups)}
    s_codes = np.asarray([g_to_id[v] for v in s_norm], dtype=np.int64)

    t_pos = y_true > 0
    p_pos = y_pred > 0
    dp_diff = float(demographic_parity_difference(p_pos.astype(np.float64), s_codes))
    eo_diff = float(
        equalized_odds_difference(t_pos.astype(np.float64), p_pos.astype(np.float64), s_codes)
    )

    out: Dict[str, List[Any]] = {
        "group": [],
        "count": [],
        "accuracy": [],
        "selection_rate": [],
        "tpr": [],
        "fpr": [],
        "dp_diff": [],
        "eo_diff": [],
    }
    for gid, g_label in enumerate(groups):
        mask = s_codes == gid
        t_g = t_pos[mask]
        p_g = p_pos[mask]
        pos_mask = t_g
        neg_mask = ~t_g
        out["group"].append(g_label)
        out["count"].append(int(np.sum(mask)))
        out["accuracy"].append(float(np.mean(t_g == p_g)))
        out["selection_rate"].append(float(np.mean(p_g)))
        out["tpr"].append(float(np.mean(p_g[pos_mask])) if pos_mask.any() else float("nan"))
        out["fpr"].append(float(np.mean(p_g[neg_mask])) if neg_mask.any() else float("nan"))
        out["dp_diff"].append(dp_diff)
        out["eo_diff"].append(eo_diff)

    return _make_dataframe_like(df, out, pandas_module=pandas_module)


def _flatten_mapping(mapping: Mapping[str, Any], prefix: str) -> Dict[str, Any]:
    """Achata dicionários aninhados com separador ``.`` sob ``prefix``."""
    flat: Dict[str, Any] = {}
    for key, val in mapping.items():
        full_key = f"{prefix}.{key}"
        if isinstance(val, Mapping):
            flat.update(_flatten_mapping(val, full_key))
        else:
            flat[full_key] = val
    return flat


def _read_json_dict(path: Path) -> Dict[str, Any]:
    """Lê um arquivo JSON validando que o topo é um objeto JSON."""
    try:
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"JSON inválido em {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"esperado objeto JSON em {path}")
    return payload


def experiment_runs_to_dataframe(
    runs_root: Union[str, os.PathLike], *, pandas_module: Any = None
) -> Any:
    """Compila subdiretórios do :class:`minitorch.experiment.ExperimentRun` em um leaderboard.

    Varre subdiretórios sob ``runs_root`` contendo ``config.json``, ``metrics.json``
    ou ``manifest.json``, achatando hiperparâmetros em ``cfg.*`` e métricas em
    ``metric.*`` junto a ``status``, ``run_dir`` e ``n_artifacts``.
    """
    pd = _require_pandas(pandas_module)
    root = Path(runs_root)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"diretório de experimentos não encontrado: {root}")

    run_dirs: List[Path] = []
    markers = ("config.json", "metrics.json", "manifest.json")
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        current = Path(dirpath)
        if current == root:
            continue
        if any(m in filenames for m in markers):
            run_dirs.append(current)

    run_dirs.sort(key=lambda p: p.relative_to(root).as_posix())
    base_cols = ["run_dir", "run_id", "name", "status", "seed", "n_artifacts"]
    if not run_dirs:
        return pd.DataFrame({col: [] for col in base_cols})

    rows: List[Dict[str, Any]] = []
    cfg_keys: set[str] = set()
    metric_keys: set[str] = set()

    for rdir in run_dirs:
        manifest_path = rdir / "manifest.json"
        config_path = rdir / "config.json"
        metrics_path = rdir / "metrics.json"
        manifest = _read_json_dict(manifest_path) if manifest_path.is_file() else {}
        config = _read_json_dict(config_path) if config_path.is_file() else {}
        metrics = _read_json_dict(metrics_path) if metrics_path.is_file() else {}

        artifacts = manifest.get("artifacts", [])
        n_artifacts = len(artifacts) if isinstance(artifacts, list) else 0
        row: Dict[str, Any] = {
            "run_dir": rdir.relative_to(root).as_posix(),
            "run_id": manifest.get("run_id", rdir.name),
            "name": manifest.get("name", rdir.name),
            "status": manifest.get("status", "unknown"),
            "seed": manifest.get("seed", None),
            "n_artifacts": n_artifacts,
        }
        flat_cfg = _flatten_mapping(config, "cfg")
        flat_met = _flatten_mapping(metrics, "metric")
        cfg_keys.update(flat_cfg.keys())
        metric_keys.update(flat_met.keys())
        row.update(flat_cfg)
        row.update(flat_met)
        rows.append(row)

    ordered_cols = base_cols + sorted(cfg_keys) + sorted(metric_keys)
    table = {col: [row.get(col, None) for row in rows] for col in ordered_cols}
    return pd.DataFrame(table)


def history_to_dataframe(
    history: Mapping[str, Sequence[float]],
    *,
    smooth_alpha: Optional[float] = None,
    pandas_module: Any = None,
) -> Any:
    """Converte o histórico de treino do ``Trainer`` em um ``DataFrame`` com ``epoch``.

    Quando ``smooth_alpha`` em ``(0, 1]`` é informado, adiciona colunas suavizadas
    por média móvel exponencial ``{metrica}_ema``.
    """
    pd = _require_pandas(pandas_module)
    if smooth_alpha is not None:
        if (
            isinstance(smooth_alpha, bool)
            or not isinstance(smooth_alpha, (int, float))
            or not math.isfinite(float(smooth_alpha))
            or not (0.0 < float(smooth_alpha) <= 1.0)
        ):
            raise ValueError("smooth_alpha deve estar no intervalo (0, 1]")
    if not history:
        return pd.DataFrame()
    lengths = {len(v) for v in history.values()}
    if len(lengths) != 1:
        raise ValueError("todas as séries do histórico devem ter o mesmo comprimento")
    n = next(iter(lengths))
    data: Dict[str, Any] = {"epoch": list(range(1, n + 1))}
    alpha = float(smooth_alpha) if smooth_alpha is not None else None
    for key, vals in history.items():
        k_str = str(key)
        series_list = list(vals)
        data[k_str] = series_list
        if alpha is not None:
            ema: List[float] = []
            for v in series_list:
                fv = float(v)
                if not ema:
                    ema.append(fv)
                else:
                    ema.append(alpha * fv + (1.0 - alpha) * ema[-1])
            data[f"{k_str}_ema"] = ema
    return pd.DataFrame(data)


def report_to_dataframe(
    records: Union[Sequence[Mapping[str, Any]], Mapping[str, Any]],
    *,
    pandas_module: Any = None,
) -> Any:
    """Converte relatórios do MiniTorch (diagnóstico, fairness, BayesOpt) em ``DataFrame``."""
    pd = _require_pandas(pandas_module)
    if isinstance(records, Mapping):
        if "trials" in records and isinstance(records["trials"], Sequence):
            rows = [{**dict(t.get("params", {})), "score": t["score"]} for t in records["trials"]]
            return pd.DataFrame(rows)
        if "groups" in records and isinstance(records["groups"], Mapping):
            rows = [{"group": g, **dict(stats)} for g, stats in records["groups"].items()]
            return pd.DataFrame(rows)
        return pd.DataFrame([dict(records)])
    rows = [dict(r) for r in records]
    if not rows:
        return pd.DataFrame()
    keys: List[Any] = []
    seen: set[Any] = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    return pd.DataFrame({k: [r.get(k, None) for r in rows] for k in keys})
