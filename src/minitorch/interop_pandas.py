"""Interoperabilidade opcional com Pandas (DataFrames tabulares, séries e relatórios).

O Pandas nunca é importado no carregamento do pacote ``minitorch``: todas as
funções e classes carregam ``pandas`` sob demanda (extra ``minitorch[pandas]``),
preservando o núcleo 100% NumPy.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from minitorch.data import Dataset, TensorDataset
from minitorch.tensor import get_default_dtype

__all__ = [
    "DataFrameDataset",
    "timeseries_from_dataframe",
    "history_to_dataframe",
    "report_to_dataframe",
]


def _require_pandas(backend: Any = None) -> Any:
    if backend is not None:
        return backend
    try:
        return importlib.import_module("pandas")
    except ImportError as exc:
        raise ImportError(
            "O adaptador de DataFrames requer 'pandas' instalado "
            "(ex.: pip install \"minitorch[pandas]\")."
        ) from exc


class DataFrameDataset(Dataset):
    """Dataset vetorizado a partir de um ``pandas.DataFrame`` para ``DataLoader``.

    Suporta colunas numéricas, colunas categóricas opcionais (codificadas como
    inteiros consecutivos com ``cardinalities`` e ``category_maps`` reutilizáveis
    entre treino e validação sem vazamento, prontos para ``FTTransformer``) e
    coluna alvo opcional.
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
    ) -> None:
        if not hasattr(df, "columns") or not hasattr(df, "__getitem__"):
            raise TypeError("df deve ser um pandas.DataFrame compatível")
        all_cols = list(df.columns)
        cat_list = list(cat_cols)
        if target_col is not None and target_col not in all_cols:
            raise ValueError(f"target_col ausente no DataFrame: {target_col!r}")
        for col in cat_list:
            if col not in all_cols:
                raise ValueError(f"coluna categórica ausente no DataFrame: {col!r}")

        if feature_cols is None:
            excluded = set(cat_list) | ({target_col} if target_col is not None else set())
            num_list = [c for c in all_cols if c not in excluded]
        else:
            num_list = list(feature_cols)
            for col in num_list:
                if col not in all_cols:
                    raise ValueError(f"coluna numérica ausente no DataFrame: {col!r}")

        if not num_list and not cat_list:
            raise ValueError("informe ao menos uma coluna numérica ou categórica")

        dt = np.dtype(get_default_dtype() if dtype is None else dtype)
        self.feature_cols = tuple(num_list)
        self.cat_cols = tuple(cat_list)
        self.target_col = target_col
        self.category_maps: Dict[str, Dict[Any, int]] = {}
        self.cardinalities: Tuple[int, ...] = ()

        self.x_num: Optional[np.ndarray] = None
        if num_list:
            arr = np.asarray(df[num_list].to_numpy(), dtype=dt)
            if not np.isfinite(arr).all():
                raise ValueError("colunas numéricas contêm NaN ou infinito")
            self.x_num = arr

        self.x_cat: Optional[np.ndarray] = None
        if cat_list:
            cat_arrays: List[np.ndarray] = []
            cards: List[int] = []
            for col in cat_list:
                vals = list(df[col].to_numpy())
                if category_maps is not None and col in category_maps:
                    mapping = dict(category_maps[col])
                    codes = []
                    for v in vals:
                        if v not in mapping:
                            raise ValueError(f"categoria desconhecida em {col!r}: {v!r}")
                        codes.append(mapping[v])
                else:
                    uniques = sorted(set(vals), key=str)
                    mapping = {v: i for i, v in enumerate(uniques)}
                    codes = [mapping[v] for v in vals]
                self.category_maps[col] = mapping
                cards.append(len(mapping))
                cat_arrays.append(np.asarray(codes, dtype=np.int64))
            self.cardinalities = tuple(cards)
            self.x_cat = np.stack(cat_arrays, axis=1)

        self.y: Optional[np.ndarray] = None
        if target_col is not None:
            raw_y = np.asarray(df[target_col].to_numpy())
            if target_dtype is not None:
                y_arr = raw_y.astype(target_dtype)
            elif raw_y.dtype.kind in "iu":
                y_arr = raw_y.astype(np.int64)
            else:
                y_arr = raw_y.astype(dt)
            if y_arr.dtype.kind == "f" and not np.isfinite(y_arr).all():
                raise ValueError("target_col contém NaN ou infinito")
            self.y = y_arr

        ref = self.x_num if self.x_num is not None else self.x_cat
        assert ref is not None
        self._length = int(ref.shape[0])

    def _arrays(self) -> Tuple[np.ndarray, ...]:
        parts: List[np.ndarray] = []
        if self.x_num is not None:
            parts.append(self.x_num)
        if self.x_cat is not None:
            parts.append(self.x_cat)
        if self.y is not None:
            parts.append(self.y)
        return tuple(parts)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, ...]:
        return tuple(arr[idx] for arr in self._arrays())

    def get_batch(self, indices: np.ndarray) -> Tuple[np.ndarray, ...]:
        """Indexação vetorizada em lote para ``DataLoader`` sem overhead de loop Python."""
        return tuple(arr[indices] for arr in self._arrays())


def timeseries_from_dataframe(
    df: Any,
    value_cols: Sequence[str],
    seq_len: int,
    pred_len: int,
    stride: int = 1,
    time_col: Optional[str] = None,
    dtype: Optional[Any] = None,
) -> TensorDataset:
    """Constrói janelas deslizantes ``(X, Y)`` de séries temporais a partir de um DataFrame.

    Retorna ``TensorDataset`` com ``X`` de shape ``(N, seq_len, C)`` e ``Y`` de
    shape ``(N, pred_len, C)``, prontos para ``RevIN``, ``NLinear``, ``DLinear``,
    ``PatchTST`` e ``LSTM``.
    """
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 1:
        raise ValueError("seq_len deve ser um inteiro >= 1")
    if isinstance(pred_len, bool) or not isinstance(pred_len, int) or pred_len < 1:
        raise ValueError("pred_len deve ser um inteiro >= 1")
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError("stride deve ser um inteiro >= 1")
    cols = list(value_cols)
    if not cols:
        raise ValueError("value_cols não pode ser vazio")

    frame = df.sort_values(time_col) if time_col is not None else df
    dt = np.dtype(get_default_dtype() if dtype is None else dtype)
    values = np.asarray(frame[cols].to_numpy(), dtype=dt)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("colunas temporais devem ser 2D e conter apenas valores finitos")

    total = values.shape[0]
    window = seq_len + pred_len
    if total < window:
        raise ValueError(f"série tem {total} linhas; mínimo necessário é {window}")

    starts = np.arange(0, total - window + 1, stride, dtype=np.int64)
    x_idx = starts[:, None] + np.arange(seq_len, dtype=np.int64)[None, :]
    y_idx = starts[:, None] + seq_len + np.arange(pred_len, dtype=np.int64)[None, :]
    return TensorDataset(values[x_idx], values[y_idx])


def history_to_dataframe(
    history: Mapping[str, Sequence[float]], *, pandas_module: Any = None
) -> Any:
    """Converte o histórico de treino do ``Trainer`` em um ``pandas.DataFrame`` com ``epoch``."""
    pd = _require_pandas(pandas_module)
    if not history:
        return pd.DataFrame()
    lengths = {len(v) for v in history.values()}
    if len(lengths) != 1:
        raise ValueError("todas as séries do histórico devem ter o mesmo comprimento")
    n = next(iter(lengths))
    data: Dict[str, Any] = {"epoch": list(range(1, n + 1))}
    for key, vals in history.items():
        data[str(key)] = list(vals)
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
    return pd.DataFrame([dict(r) for r in records])
