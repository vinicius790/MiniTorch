#!/usr/bin/env python3
"""Interoperabilidade Pandas no MiniTorch: tabular, séries e auditoria.

Demonstra o fluxo completo de ``minitorch.interop_pandas`` 100% offline:
1. ``DataFramePreprocessor`` (imputação por mediana, padronização, atributos
   cíclicos de datas e codificação ordinal com ``<UNK>`` no índice ``0``),
   ``split_dataframe`` estratificado, ``DataFrameDataset`` e ``DataLoader``
   treinando um ``FTTransformer``.
2. ``timeseries_from_dataframe`` em painel multi-entidade (``entity_col``)
   sem vazamento entre sensores, alimentando ``RevIN`` + ``DLinear``.
3. ``evaluate_dataframe_drift``, ``fairness_dataframe_report`` e
   ``history_to_dataframe`` (com suavização exponencial ``smooth_alpha``).

Quando ``pandas`` está instalado, usa o Pandas real; caso contrário, executa o
mesmo fluxo com um dublê leve compatível com a interface duck-typed.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import Tensor, functional as F, optim  # noqa: E402
from minitorch.data import DataLoader  # noqa: E402
from minitorch.interop_pandas import (  # noqa: E402
    DataFrameDataset,
    DataFramePreprocessor,
    evaluate_dataframe_drift,
    fairness_dataframe_report,
    history_to_dataframe,
    split_dataframe,
    timeseries_from_dataframe,
)
from minitorch.nn.tabular import FTTransformer  # noqa: E402
from minitorch.timeseries import DLinear, RevIN  # noqa: E402


class _MiniSeries:
    """Série duck-typed mínima compatível com ``pandas.Series``."""

    def __init__(self, values: Sequence[Any]) -> None:
        self._values = list(values)

    def __len__(self) -> int:
        return len(self._values)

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
    """Módulo Pandas mínimo para executar o exemplo sem ``pandas`` instalado."""

    DataFrame = _MiniDataFrame


def _load_pandas() -> Tuple[Any, bool]:
    if importlib.util.find_spec("pandas") is not None:
        import pandas as pd  # type: ignore[import-not-found]

        return pd, True
    return _MiniPandas(), False


def _build_tabular_dataframe(pd_mod: Any, rng: np.random.Generator, n_rows: int = 96) -> Any:
    idade = rng.normal(38.0, 9.0, size=n_rows)
    renda = rng.normal(5.5, 1.8, size=n_rows)
    regioes = ["norte", "sul", "leste"]
    regiao = [regioes[i % len(regioes)] for i in range(n_rows)]
    regiao_bonus = np.array(
        [0.8 if r == "sul" else (-0.5 if r == "norte" else 0.1) for r in regiao]
    )
    timestamps = [f"2026-01-{(i // 24) + 1:02d}T{i % 24:02d}:00:00" for i in range(n_rows)]
    hora_sinal = np.sin(2.0 * np.pi * (np.arange(n_rows) % 24) / 24.0)

    logits = 0.9 * (renda - 5.5) - 0.12 * (idade - 38.0) + regiao_bonus + 0.5 * hora_sinal
    alvo = (logits > 0.0).astype(np.int64)

    # Injeta valores ausentes para exercitar imputação por mediana sem vazamento
    idade_list = idade.tolist()
    renda_list = renda.tolist()
    for idx in (3, 17, 45, 72):
        idade_list[idx] = float("nan")
    for idx in (5, 28, 61):
        renda_list[idx] = float("nan")

    return pd_mod.DataFrame(
        {
            "idade": idade_list,
            "renda": renda_list,
            "regiao": regiao,
            "timestamp": timestamps,
            "alvo": alvo.tolist(),
        }
    )


def _build_panel_dataframe(pd_mod: Any, rng: np.random.Generator) -> Any:
    rows_sensor: List[str] = []
    rows_step: List[int] = []
    rows_carga: List[float] = []
    rows_temp: List[float] = []

    specs = [("sensor_a", 100.0, 22.0, 0.0), ("sensor_b", 12.0, 35.0, 1.2)]
    for sensor, base_carga, base_temp, phase in specs:
        steps = np.arange(24, dtype=np.int64)
        carga = base_carga + 4.0 * np.sin(2.0 * np.pi * steps / 12.0 + phase) + 0.15 * steps
        temp = base_temp + 1.5 * np.cos(2.0 * np.pi * steps / 12.0 + phase)
        rows_sensor.extend([sensor] * len(steps))
        rows_step.extend(steps.tolist())
        rows_carga.extend(carga.tolist())
        rows_temp.extend(temp.tolist())

    order = rng.permutation(len(rows_step))
    return pd_mod.DataFrame(
        {
            "sensor": [rows_sensor[i] for i in order],
            "step": [rows_step[i] for i in order],
            "carga": [rows_carga[i] for i in order],
            "temp": [rows_temp[i] for i in order],
        }
    )


def main() -> None:
    mt.manual_seed(42)
    rng = np.random.default_rng(42)
    pd_mod, is_real_pandas = _load_pandas()
    backend_label = "pandas real" if is_real_pandas else "duble offline (pandas nao instalado)"
    print(f"=== Interoperabilidade Pandas no MiniTorch ({backend_label}) ===")

    # 1. Pipeline tabular: split -> DataFramePreprocessor -> DataFrameDataset -> FTTransformer
    raw_df = _build_tabular_dataframe(pd_mod, rng, n_rows=96)
    train_df, val_df, test_df = split_dataframe(
        raw_df, target_col="alvo", val_size=0.2, test_size=0.2, seed=42
    )
    prep = DataFramePreprocessor(
        num_cols=["idade", "renda"],
        cat_cols=["regiao"],
        datetime_cols=["timestamp"],
        target_col="alvo",
        impute="median",
        scale="standard",
        cat_encoding="ordinal",
    )
    train_out = prep.fit_transform(train_df)
    assert np.isfinite(train_out["x_num"]).all()
    assert train_out["x_num"].shape[1] > 2

    # Verifica recorte de categoria desconhecida (<UNK> -> 0) e serialização state_dict
    unseen_df = pd_mod.DataFrame(
        {
            "idade": [float("nan"), 40.0],
            "renda": [6.0, float("nan")],
            "regiao": ["oeste", "centro"],
            "timestamp": ["2026-01-06T09:00:00", "2026-01-06T21:00:00"],
            "alvo": [1, 0],
        }
    )
    unseen_out = prep.transform(unseen_df)
    assert np.isfinite(unseen_out["x_num"]).all()
    assert unseen_out["x_cat"].ravel().tolist() == [0, 0]

    prep_restored = DataFramePreprocessor().load_state_dict(prep.state_dict())
    assert np.allclose(prep_restored.transform(val_df)["x_num"], prep.transform(val_df)["x_num"])
    inv_num = prep.inverse_transform_num(train_out["x_num"])
    assert inv_num.shape == (len(train_df), 2)

    train_ds = DataFrameDataset(train_df, preprocessor=prep)
    val_ds = DataFrameDataset(val_df, preprocessor=prep)
    test_ds = DataFrameDataset(test_df, preprocessor=prep)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, seed=42)

    n_num = int(train_out["x_num"].shape[1])
    model = FTTransformer(
        n_num_features=n_num,
        d_token=8,
        n_heads=2,
        n_layers=1,
        n_classes=2,
        cardinalities=train_ds.cardinalities,
        ff_mult=2,
        dropout=0.0,
        rng=np.random.default_rng(42),
    )
    opt = optim.AdamW(model.parameters(), lr=3e-2, weight_decay=1e-4)

    history: Dict[str, List[float]] = {"train_loss": [], "val_acc": []}
    x_val_num = Tensor(val_ds.x_num)
    x_val_cat = val_ds.x_cat
    y_val = val_ds.y
    assert x_val_cat is not None and y_val is not None

    for _ in range(8):
        losses: List[float] = []
        for xb_num, xb_cat, yb in train_loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb_num, xb_cat), yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        with mt.no_grad():
            val_preds = np.argmax(model(x_val_num, x_val_cat).data, axis=1)
            val_acc = float(np.mean(val_preds == y_val))
        history["train_loss"].append(float(np.mean(losses)))
        history["val_acc"].append(val_acc)

    assert history["train_loss"][-1] < history["train_loss"][0]
    print(
        f"[1/3] Tabular FTTransformer ({len(train_df)}/{len(val_df)}/{len(test_df)} linhas, "
        f"{n_num} features num+ciclicas, card={train_ds.cardinalities}): "
        f"loss {history['train_loss'][0]:.3f} -> {history['train_loss'][-1]:.3f}, "
        f"val_acc={history['val_acc'][-1]:.2f}"
    )

    # 2. Séries temporais multi-entidade com timeseries_from_dataframe + RevIN + DLinear
    panel_df = _build_panel_dataframe(pd_mod, np.random.default_rng(7))
    ts_ds = timeseries_from_dataframe(
        panel_df,
        value_cols=["carga", "temp"],
        seq_len=8,
        pred_len=4,
        stride=2,
        time_col="step",
        entity_col="sensor",
    )
    assert len(ts_ds) == 14
    ts_loader = DataLoader(ts_ds, batch_size=7, shuffle=False)
    revin = RevIN(num_features=2)
    dlinear = DLinear(
        seq_len=8, pred_len=4, kernel_size=3, channels=2, rng=np.random.default_rng(7)
    )
    opt_ts = optim.Adam(list(revin.parameters()) + list(dlinear.parameters()), lr=3e-2)

    ts_losses: List[float] = []
    for _ in range(15):
        ep_losses: List[float] = []
        for xb_ts, yb_ts in ts_loader:
            opt_ts.zero_grad()
            x_norm = revin(xb_ts, mode="norm")
            pred = revin(dlinear(x_norm), mode="denorm")
            loss_ts = F.mse_loss(pred, yb_ts)
            loss_ts.backward()
            opt_ts.step()
            ep_losses.append(loss_ts.item())
        ts_losses.append(float(np.mean(ep_losses)))

    assert ts_losses[-1] < ts_losses[0]
    print(
        f"[2/3] Series multi-entidade ({len(ts_ds)} janelas isoladas por sensor): "
        f"RevIN+DLinear MSE {ts_losses[0]:.3f} -> {ts_losses[-1]:.3f}"
    )

    # 3. Deriva de dados, equidade por grupo e histórico suavizado em DataFrame
    cur_rng = np.random.default_rng(99)
    drifted_df = pd_mod.DataFrame(
        {
            "idade": cur_rng.normal(38.5, 9.0, size=60).tolist(),
            "renda": cur_rng.normal(12.5, 1.8, size=60).tolist(),
            "regiao": (["norte"] * 45) + (["sul"] * 10) + (["leste"] * 5),
        }
    )
    drift_df = evaluate_dataframe_drift(
        train_df,
        drifted_df,
        num_cols=["idade", "renda"],
        cat_cols=["regiao"],
        bins=8,
        warn_psi=0.1,
        drift_psi=0.25,
        pandas_module=pd_mod,
    )
    drift_cols = drift_df["column"].to_numpy().tolist()
    drift_status = drift_df["status"].to_numpy().tolist()
    drift_psi = drift_df["psi"].to_numpy().tolist()
    assert len(drift_df) == 3 and "drift" in drift_status

    with mt.no_grad():
        test_preds = np.argmax(model(Tensor(test_ds.x_num), test_ds.x_cat).data, axis=1)
    eval_df = pd_mod.DataFrame(
        {
            "alvo": test_df["alvo"].to_numpy().tolist(),
            "pred": test_preds.tolist(),
            "regiao": test_df["regiao"].to_numpy().tolist(),
        }
    )
    fair_df = fairness_dataframe_report(
        eval_df,
        y_true_col="alvo",
        y_pred_col="pred",
        sensitive_col="regiao",
        pandas_module=pd_mod,
    )
    dp_diff = float(fair_df["dp_diff"].to_numpy()[0])
    eo_diff = float(fair_df["eo_diff"].to_numpy()[0])
    assert len(fair_df) >= 2 and np.isfinite(dp_diff) and np.isfinite(eo_diff)

    hist_df = history_to_dataframe(history, smooth_alpha=0.5, pandas_module=pd_mod)
    assert len(hist_df) == 8 and "train_loss_ema" in list(hist_df.columns)
    drift_summary = ", ".join(
        f"{c}={s}(PSI={p:.2f})" for c, s, p in zip(drift_cols, drift_status, drift_psi)
    )
    print(
        f"[3/3] Drift: {drift_summary} | "
        f"Fairness ({len(fair_df)} grupos): DP={dp_diff:.2f}, EO={eo_diff:.2f} | "
        f"Historico: {len(hist_df)} epocas ({len(hist_df.columns)} colunas)"
    )


if __name__ == "__main__":
    main()
