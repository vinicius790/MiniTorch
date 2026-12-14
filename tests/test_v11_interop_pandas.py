"""Testes abrangentes do módulo de interoperabilidade com Pandas (offline e real)."""

from __future__ import annotations

import importlib.util
import json
import math
import warnings
from datetime import date, datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pytest

from minitorch import data
from minitorch.evaluation import (
    demographic_parity_difference,
    equalized_odds_difference,
)
from minitorch.experiment import ExperimentRun
from minitorch.interop_pandas import (
    DataFrameDataset,
    DataFramePreprocessor,
    add_lag_rolling_features,
    evaluate_dataframe_drift,
    experiment_runs_to_dataframe,
    fairness_dataframe_report,
    history_to_dataframe,
    report_to_dataframe,
    split_dataframe,
    timeseries_from_dataframe,
)


class _FakeSeries:
    """Série mínima compatível com ``pandas.Series`` para testes offline."""

    def __init__(self, values: List[Any]) -> None:
        self._values = list(values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, idx: Any) -> Any:
        return self._values[idx]

    def to_numpy(self) -> np.ndarray:
        return np.asarray(self._values)

    def tolist(self) -> List[Any]:
        return list(self._values)


class _FakeILoc:
    """Indexador posicional ``.iloc`` mínimo compatível com ``pandas.DataFrame``."""

    def __init__(self, frame: "_FakeDataFrame") -> None:
        self._frame = frame

    def __getitem__(self, key: Any) -> "_FakeDataFrame":
        n = len(self._frame)
        if isinstance(key, slice):
            indices = list(range(*key.indices(n)))
        elif isinstance(key, (int, np.integer)):
            indices = [int(key)]
        elif isinstance(key, np.ndarray) and key.dtype == bool:
            indices = np.flatnonzero(key).tolist()
        else:
            indices = [int(i) for i in key]
        return _FakeDataFrame(
            {col: [self._frame._data[col][i] for i in indices] for col in self._frame.columns}
        )


class _FakeDataFrame:
    """DataFrame leve em memória para testar ``interop_pandas`` sem instalar Pandas."""

    def __init__(self, cols: Any = None) -> None:
        if cols is None:
            self._data: Dict[str, List[Any]] = {}
        elif isinstance(cols, list):
            keys = list(cols[0].keys()) if cols else []
            self._data = {k: [row[k] for row in cols] for k in keys}
        else:
            self._data = {k: list(v) for k, v in cols.items()}
        self.columns: List[str] = list(self._data.keys())
        self.iloc = _FakeILoc(self)

    def __len__(self) -> int:
        if not self.columns:
            return 0
        return len(self._data[self.columns[0]])

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, list):
            return _FakeDataFrame({k: self._data[k] for k in key})
        return _FakeSeries(self._data[key])

    def to_numpy(self) -> np.ndarray:
        return np.column_stack([np.asarray(self._data[k]) for k in self.columns])

    def sort_values(self, col: str) -> "_FakeDataFrame":
        order = np.argsort(np.asarray(self._data[col]), kind="stable")
        return _FakeDataFrame({k: [self._data[k][int(i)] for i in order] for k in self.columns})


class _FakePandas:
    """Stub mínimo do módulo ``pandas`` contendo ``DataFrame``."""

    DataFrame = _FakeDataFrame


def test_preprocessor_fit_transform_inverse_unseen_and_state_dict():
    """Valida imputação, recorte, escala, datetime cíclico, <UNK> e round-trip JSON."""
    train_df = _FakeDataFrame(
        {
            "x1": [10.0, 20.0, float("nan"), 40.0, 1000.0],
            "x2": [1.0, 2.0, 3.0, float("inf"), 5.0],
            "cat": ["sp", "rj", "sp", None, "mg"],
            "ts": [
                datetime(2025, 1, 6, 0, tzinfo=timezone.utc),
                datetime(2025, 4, 7, 6, tzinfo=timezone.utc),
                datetime(2025, 7, 8, 12, tzinfo=timezone.utc),
                None,
                datetime(2025, 10, 10, 18, tzinfo=timezone.utc),
            ],
            "y": [0, 1, 0, 1, 1],
        }
    )
    prep = DataFramePreprocessor(
        num_cols=["x1", "x2"],
        cat_cols=["cat"],
        datetime_cols=["ts"],
        target_col="y",
        impute="median",
        scale="standard",
        clip_quantiles=(0.05, 0.95),
        cat_encoding="ordinal",
    )
    out = prep.fit_transform(train_df)
    assert out["x_num"].shape == (5, 8)
    assert np.isfinite(out["x_num"]).all()
    assert out["x_cat"].shape == (5, 1)
    assert out["x_cat"].dtype == np.int64
    assert out["y"].tolist() == [0, 1, 0, 1, 1]
    assert out["cardinalities"] == (4,)  # 0=<UNK> + 3 categorias conhecidas (mg, rj, sp)
    assert out["feature_names"] == [
        "x1",
        "x2",
        "ts_month_sin",
        "ts_month_cos",
        "ts_dayofweek_sin",
        "ts_dayofweek_cos",
        "ts_hour_sin",
        "ts_hour_cos",
    ]
    # Linha com categoria None recebe <UNK> = 0 e datetime None recebe zeros cíclicos
    assert int(out["x_cat"][3, 0]) == 0
    assert np.allclose(out["x_num"][3, 2:], 0.0)
    # Componentes sin/cos válidos têm norma unitária
    for pair_start in (2, 4, 6):
        norm_sq = out["x_num"][0, pair_start] ** 2 + out["x_num"][0, pair_start + 1] ** 2
        assert norm_sq == pytest.approx(1.0, abs=1e-6)

    # Inversão de escala funciona com slice de num_cols, matriz completa e vetor 1D
    inv_slice = prep.inverse_transform_num(out["x_num"][:, :2])
    inv_full = prep.inverse_transform_num(out["x_num"])
    inv_1d = prep.inverse_transform_num(out["x_num"][0, :2])
    assert np.allclose(inv_slice, inv_full)
    assert np.allclose(inv_1d, inv_slice[0])
    # x2[1]=2.0 e x2[2]=3.0 não foram imputados nem recortados nos extremos
    assert inv_slice[1, 1] == pytest.approx(2.0, abs=1e-5)
    assert inv_slice[2, 1] == pytest.approx(3.0, abs=1e-5)

    # Inferência sem target_col, com categoria nunca vista e JSON round-trip determinístico
    prod_df = _FakeDataFrame(
        {
            "x1": [float("nan"), 30.0],
            "x2": [2.5, float("-inf")],
            "cat": ["categoria_nova", "sp"],
            "ts": [datetime(2025, 1, 6, 6, tzinfo=timezone.utc), "2025-07-08T12:00:00Z"],
        }
    )
    raw_json = json.dumps(prep.state_dict(), allow_nan=False)
    restored = DataFramePreprocessor().load_state_dict(json.loads(raw_json))
    out_orig = prep.transform(prod_df)
    out_rest = restored.transform(prod_df)
    assert out_orig["y"] is None and out_rest["y"] is None
    assert int(out_orig["x_cat"][0, 0]) == 0
    assert int(out_orig["x_cat"][1, 0]) == prep.category_maps["cat"]["sp"]
    assert np.allclose(out_orig["x_num"], out_rest["x_num"])
    assert np.array_equal(out_orig["x_cat"], out_rest["x_cat"])
    assert out_orig["cardinalities"] == out_rest["cardinalities"] == (4,)


def test_preprocessor_scalers_encodings_datetime_variants_and_errors():
    """Cobre scalers minmax/robust/none, imputação constante/mean, onehot/frequency e erros."""
    df = _FakeDataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0],
            "const": [5.0, 5.0, 5.0, 5.0],
            "all_nan": [float("nan"), None, float("inf"), float("nan")],
            "c": ["x", "y", "x", "x"],
            "d": [date(2025, 1, 1), date(2025, 2, 1), date(2025, 3, 1), date(2025, 4, 1)],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for scale in ("minmax", "robust", "none"):
            p = DataFramePreprocessor(
                num_cols=["a", "const", "all_nan"],
                cat_cols=["c"],
                datetime_cols=["d"],
                impute="constant",
                scale=scale,
                cat_encoding="onehot",
                fill_value=-2.0,
            )
            res = p.fit_transform(df)
            assert res["x_cat"] is None and res["cardinalities"] == ()
            # 3 num + 4 date (sem hour) + 2 onehot = 9
            assert res["x_num"].shape == (4, 9)
            assert len(res["feature_names"]) == 9
            inv = p.inverse_transform_num(res["x_num"])
            assert np.allclose(inv[:, 0], [1.0, 2.0, 3.0, 4.0])
            assert np.allclose(inv[:, 1], [5.0, 5.0, 5.0, 5.0])
            assert np.allclose(inv[:, 2], [-2.0, -2.0, -2.0, -2.0])

        # Categoria inédita em onehot vira vetor zero
        p_oh = DataFramePreprocessor(cat_cols=["c"], cat_encoding="onehot").fit(df)
        unseen_oh = p_oh.transform(_FakeDataFrame({"c": ["z", None]}))
        assert np.allclose(unseen_oh["x_num"], 0.0)

        # Frequency encoding + mean imputation + timestamps Unix/np.datetime64
        p_freq = DataFramePreprocessor(
            num_cols=["a"],
            cat_cols=["c"],
            datetime_cols=["ts"],
            impute="mean",
            scale="none",
            cat_encoding="frequency",
        )
        df_ts = _FakeDataFrame(
            {
                "a": [2.0, float("nan"), 6.0, 4.0],
                "c": ["x", "y", "x", "x"],
                "ts": [
                    np.datetime64("2025-01-01T00:00:00"),
                    np.datetime64("2025-06-15T12:00:00"),
                    1735689600,
                    np.datetime64("NaT"),
                ],
            }
        )
        res_f = p_freq.fit_transform(df_ts)
        assert res_f["x_num"][1, 0] == pytest.approx(4.0)
        assert res_f["x_num"][0, -1] == pytest.approx(0.75)
        assert res_f["x_num"][1, -1] == pytest.approx(0.25)
        res_unseen_f = p_freq.transform(
            _FakeDataFrame({"a": [1.0], "c": ["desconhecida"], "ts": [1735689600.0]})
        )
        assert res_unseen_f["x_num"][0, -1] == pytest.approx(0.0)

    # Validação de erros
    with pytest.raises(RuntimeError, match="fit"):
        DataFramePreprocessor(num_cols=["a"]).transform(df)
    with pytest.raises(ValueError, match="impute"):
        DataFramePreprocessor(num_cols=["a"], impute="mode")
    with pytest.raises(ValueError, match="scale"):
        DataFramePreprocessor(num_cols=["a"], scale="log")
    with pytest.raises(ValueError, match="cat_encoding"):
        DataFramePreprocessor(cat_cols=["c"], cat_encoding="target")
    with pytest.raises(ValueError, match="clip_quantiles"):
        DataFramePreprocessor(num_cols=["a"], clip_quantiles=(0.9, 0.1))
    with pytest.raises(ValueError, match="repetir"):
        DataFramePreprocessor(num_cols=["a"], cat_cols=["a"])
    with pytest.raises(ValueError, match="vazio"):
        DataFramePreprocessor(num_cols=["a"]).fit(_FakeDataFrame({"a": []}))


def test_dataframe_dataset_weights_preprocessor_and_dataloader():
    """Valida DataFrameDataset com preprocessor, weight_col, <UNK> e DataLoader."""
    train_df = _FakeDataFrame(
        {
            "f1": [1.0, float("nan"), 3.0, 4.0],
            "f2": [10.0, 20.0, 30.0, 40.0],
            "cat": ["a", "b", "a", "c"],
            "y": [0, 1, 0, 1],
            "w": [1.0, 2.0, 0.5, 1.5],
        }
    )
    prep = DataFramePreprocessor(
        num_cols=["f1", "f2"], cat_cols=["cat"], target_col="y", impute="median"
    ).fit(train_df)
    ds = DataFrameDataset(train_df, weight_col="w", preprocessor=prep)
    assert len(ds) == 4
    assert ds.cardinalities == (4,)
    assert ds.weights is not None and np.allclose(ds.weights, [1.0, 2.0, 0.5, 1.5])

    loader = data.DataLoader(ds, batch_size=2, shuffle=False)
    batches = list(loader)
    assert len(batches) == 2
    xb_num, xb_cat, yb, wb = batches[0]
    assert xb_num.shape == (2, 2) and xb_cat.shape == (2, 1)
    assert yb.tolist() == [0, 1] and np.allclose(wb.data, [1.0, 2.0])

    # Modo direto com allow_unknown_categories=True (0=<UNK>, 1..K conhecidos)
    clean_df = _FakeDataFrame(
        {"f1": [1.0, 2.0, 3.0], "cat": ["a", "b", "a"], "y": [0, 1, 0], "w": [1.0, 1.0, 2.0]}
    )
    ds_train = DataFrameDataset(
        clean_df,
        cat_cols=["cat"],
        target_col="y",
        weight_col="w",
        allow_unknown_categories=True,
    )
    assert ds_train.feature_cols == ("f1",)  # weight_col não vaza para feature_cols
    assert ds_train.cardinalities == (3,)
    ds_val = DataFrameDataset(
        _FakeDataFrame({"f1": [4.0, 5.0], "cat": ["inédita", None], "y": [1, 0]}),
        feature_cols=["f1"],
        cat_cols=["cat"],
        target_col="y",
        category_maps=ds_train.category_maps,
        allow_unknown_categories=True,
    )
    assert ds_val.cardinalities == (3,)
    assert ds_val.x_cat.ravel().tolist() == [0, 0]

    # Rejeição de NaN sem preprocessor, pesos negativos e preprocessor não ajustado
    with pytest.raises(ValueError, match="NaN"):
        DataFrameDataset(train_df, feature_cols=["f1", "f2"], cat_cols=["cat"], target_col="y")
    with pytest.raises(ValueError, match="weight_col"):
        DataFrameDataset(
            _FakeDataFrame({"f1": [1.0, 2.0], "w": [1.0, -0.5]}),
            feature_cols=["f1"],
            weight_col="w",
        )
    with pytest.raises(RuntimeError, match="fit"):
        DataFrameDataset(clean_df, preprocessor=DataFramePreprocessor(num_cols=["f1"]))


def test_split_dataframe_chronological_group_stratified_and_random():
    """Valida divisão 3-way cronológica, disjunta por grupo, estratificada e aleatória."""
    # 1) Cronológica (entrada propositalmente fora de ordem)
    n = 20
    times = [19 - i for i in range(n)]
    df_time = _FakeDataFrame({"t": times, "v": [float(t) for t in times]})
    tr, va, te = split_dataframe(df_time, time_col="t", val_size=0.2, test_size=0.2)
    assert len(tr) == 12 and len(va) == 4 and len(te) == 4
    assert max(tr["t"].tolist()) < min(va["t"].tolist()) < min(te["t"].tolist())
    assert tr["t"].tolist() + va["t"].tolist() + te["t"].tolist() == list(range(n))

    # 2) Group-disjoint (zero vazamento de entidade entre splits)
    df_grp = _FakeDataFrame(
        {
            "g": [f"u{i // 4}" for i in range(40)],
            "x": [float(i) for i in range(40)],
        }
    )
    tr_g, va_g, te_g = split_dataframe(
        df_grp, group_col="g", val_size=0.2, test_size=0.2, seed=7
    )
    assert len(tr_g) + len(va_g) + len(te_g) == 40
    sg_tr, sg_va, sg_te = set(tr_g["g"].tolist()), set(va_g["g"].tolist()), set(te_g["g"].tolist())
    assert sg_tr and sg_va and sg_te
    assert sg_tr.isdisjoint(sg_va) and sg_tr.isdisjoint(sg_te) and sg_va.isdisjoint(sg_te)

    # 3) Estratificada por classe
    df_strat = _FakeDataFrame(
        {"id": list(range(60)), "y": [0] * 30 + [1] * 20 + [2] * 10}
    )
    tr_s, va_s, te_s = split_dataframe(
        df_strat, target_col="y", val_size=0.2, test_size=0.2, seed=11
    )
    assert len(tr_s) == 36 and len(va_s) == 12 and len(te_s) == 12
    assert set(tr_s["id"].tolist()) | set(va_s["id"].tolist()) | set(te_s["id"].tolist()) == set(
        range(60)
    )
    for split_part, expected in (
        (tr_s, {0: 18, 1: 12, 2: 6}),
        (va_s, {0: 6, 1: 4, 2: 2}),
        (te_s, {0: 6, 1: 4, 2: 2}),
    ):
        ys = split_part["y"].tolist()
        for cls_id, count in expected.items():
            assert ys.count(cls_id) == count

    # 4) Aleatória reprodutível e val_size=0.0
    tr_r1, va_r1, te_r1 = split_dataframe(df_strat, val_size=0.0, test_size=0.25, seed=99)
    tr_r2, va_r2, te_r2 = split_dataframe(df_strat, val_size=0.0, test_size=0.25, seed=99)
    assert len(va_r1) == 0 and len(va_r2) == 0 and len(tr_r1) == 45 and len(te_r1) == 15
    assert tr_r1["id"].tolist() == tr_r2["id"].tolist()
    assert te_r1["id"].tolist() == te_r2["id"].tolist()

    # Erros de validação
    with pytest.raises(ValueError, match="no máximo um"):
        split_dataframe(df_time, time_col="t", target_col="v")
    with pytest.raises(ValueError, match="menor que 1.0"):
        split_dataframe(df_time, val_size=0.6, test_size=0.4)


def test_add_lag_rolling_features_strictly_causal_and_panel():
    """Garante causalidade estrita (zero vazamento futuro) e isolamento por entidade."""
    # Painel multi-entidade com linhas embaralhadas
    df = _FakeDataFrame(
        {
            "ent": ["B", "A", "B", "A", "B", "A", "B", "A", "B", "A"],
            "t": [2, 3, 1, 1, 4, 2, 3, 5, 5, 4],
            "y": [200.0, 30.0, 100.0, 10.0, 400.0, 20.0, 300.0, 50.0, 500.0, 40.0],
        }
    )
    out = add_lag_rolling_features(
        df,
        "y",
        lags=(1, 2),
        windows=(3,),
        entity_col="ent",
        time_col="t",
        dropna=True,
        pandas_module=_FakePandas,
    )
    # Cada entidade tem 5 pontos; com window=3 (shift(1).rolling(3)), sobram 2 linhas por entidade
    assert len(out) == 4
    ents = out["ent"].tolist()
    ts = out["t"].tolist()
    lag1 = out["y_lag_1"].tolist()
    lag2 = out["y_lag_2"].tolist()
    rmean = out["y_roll_mean_3"].tolist()
    rstd = out["y_roll_std_3"].tolist()

    for e, t_val, l1, l2, rm, rs in zip(ents, ts, lag1, lag2, rmean, rstd):
        scale = 10.0 if e == "A" else 100.0
        assert l1 == pytest.approx((t_val - 1) * scale)
        assert l2 == pytest.approx((t_val - 2) * scale)
        past = np.array([(t_val - 3) * scale, (t_val - 2) * scale, (t_val - 1) * scale])
        assert rm == pytest.approx(float(np.mean(past)))
        assert rs == pytest.approx(float(np.std(past, ddof=0)))

    # Teste direto anti-vazamento: alterar y no último instante NÃO altera features nesse instante
    df_mut = _FakeDataFrame(
        {
            "t": [1, 2, 3, 4, 5],
            "y": [10.0, 20.0, 30.0, 40.0, 99999.0],
        }
    )
    df_orig = _FakeDataFrame(
        {
            "t": [1, 2, 3, 4, 5],
            "y": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    f_orig = add_lag_rolling_features(
        df_orig, "y", lags=(1, 2), windows=(3,), time_col="t", dropna=False
    )
    f_mut = add_lag_rolling_features(
        df_mut, "y", lags=(1, 2), windows=(3,), time_col="t", dropna=False
    )
    assert len(f_orig) == 5 and math.isnan(f_orig["y_roll_mean_3"][2])
    for col in ("y_lag_1", "y_lag_2", "y_roll_mean_3", "y_roll_std_3"):
        assert f_orig[col][4] == pytest.approx(f_mut[col][4])


def test_timeseries_from_dataframe_multi_entity_and_exog():
    """Valida janelas multi-entidade sem cruzamento de fronteira e covariáveis exógenas."""
    rows: List[Dict[str, Any]] = []
    # Entidade A: valores 1..6; Entidade B: valores 101..106; Entidade C curta (2 linhas)
    for t in (4, 1, 5, 2, 6, 3):
        rows.append({"ent": "A", "t": t, "val": float(t), "exog": float(t * 10)})
        rows.append({"ent": "B", "t": t, "val": float(100 + t), "exog": float(-t)})
    rows.append({"ent": "C", "t": 1, "val": 999.0, "exog": 0.0})
    rows.append({"ent": "C", "t": 2, "val": 998.0, "exog": 0.0})
    df = _FakeDataFrame(rows)

    ds = timeseries_from_dataframe(
        df,
        value_cols=["val"],
        seq_len=3,
        pred_len=2,
        stride=1,
        time_col="t",
        entity_col="ent",
        exog_cols=["exog"],
    )
    # A produz 2 janelas (6 - 5 + 1), B produz 2 janelas, C é ignorada por ter apenas 2 pontos
    assert len(ds) == 4
    x0, y0 = ds[0]
    assert x0.shape == (3, 2) and y0.shape == (2, 1)
    assert x0[:, 0].tolist() == [1.0, 2.0, 3.0]
    assert x0[:, 1].tolist() == [10.0, 20.0, 30.0]
    assert y0[:, 0].tolist() == [4.0, 5.0]

    # Nenhuma janela mistura entidade A (<10) com entidade B (>100) ou C (>900)
    for idx in range(len(ds)):
        xi, yi = ds[idx]
        combined = np.concatenate([xi[:, 0], yi[:, 0]])
        assert (combined < 50.0).all() or ((combined > 100.0) & (combined < 200.0)).all()

    with pytest.raises(ValueError, match="exog_cols"):
        timeseries_from_dataframe(df, ["val"], 2, 1, exog_cols=["val"])
    with pytest.raises(ValueError, match="nenhuma entidade"):
        timeseries_from_dataframe(df, ["val"], seq_len=5, pred_len=5, entity_col="ent")


def test_evaluate_dataframe_drift_numeric_and_categorical():
    """Valida PSI, KS exato, Wasserstein-1D, mean_shift e status ok/drift."""
    base = [float(i) for i in range(100)]
    ref_df = _FakeDataFrame(
        {
            "stable": base,
            "shifted": base,
            "const": [3.0] * 100,
            "cat": ["a"] * 50 + ["b"] * 50,
        }
    )
    cur_df = _FakeDataFrame(
        {
            "stable": base,
            "shifted": [v + 200.0 for v in base],
            "const": [3.0] * 100,
            "cat": ["a"] * 95 + ["b"] * 5,
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        dash = evaluate_dataframe_drift(
            ref_df,
            cur_df,
            bins=10,
            warn_psi=0.1,
            drift_psi=0.25,
            pandas_module=_FakePandas,
        )
    assert dash.columns == [
        "column",
        "kind",
        "psi",
        "ks_stat",
        "wasserstein_1d",
        "mean_shift",
        "status",
    ]
    by_col = {
        dash["column"][i]: {col: dash[col][i] for col in dash.columns} for i in range(len(dash))
    }
    assert by_col["stable"]["kind"] == "numeric" and by_col["stable"]["status"] == "ok"
    assert by_col["stable"]["psi"] == pytest.approx(0.0, abs=1e-9)
    assert by_col["stable"]["ks_stat"] == pytest.approx(0.0)
    assert by_col["stable"]["wasserstein_1d"] == pytest.approx(0.0)
    assert by_col["stable"]["mean_shift"] == pytest.approx(0.0)

    assert by_col["const"]["status"] == "ok" and by_col["const"]["psi"] == pytest.approx(0.0)

    assert by_col["shifted"]["status"] == "drift"
    assert by_col["shifted"]["psi"] >= 0.25
    assert by_col["shifted"]["ks_stat"] == pytest.approx(1.0)
    assert by_col["shifted"]["wasserstein_1d"] == pytest.approx(200.0)
    assert by_col["shifted"]["mean_shift"] == pytest.approx(200.0)

    assert by_col["cat"]["kind"] == "categorical" and by_col["cat"]["status"] == "drift"
    assert by_col["cat"]["psi"] >= 0.25
    assert math.isnan(by_col["cat"]["ks_stat"])
    assert math.isnan(by_col["cat"]["wasserstein_1d"])


def test_fairness_dataframe_report_with_string_groups_and_edge_cases():
    """Valida auditoria de justiça por grupo com rótulos string e paridade com evaluation."""
    df = _FakeDataFrame(
        {
            "y_true": [1, 1, 0, 0, 1, 1, 0, 0],
            "y_pred": [1, 1, 1, 0, 1, 0, 0, 0],
            "group": ["A", "A", "A", "A", "B", "B", "B", "B"],
        }
    )
    rep = fairness_dataframe_report(df, "y_true", "y_pred", "group", pandas_module=_FakePandas)
    assert rep.columns == [
        "group",
        "count",
        "accuracy",
        "selection_rate",
        "tpr",
        "fpr",
        "dp_diff",
        "eo_diff",
    ]
    assert rep["group"].tolist() == ["A", "B"]
    assert rep["count"].tolist() == [4, 4]
    assert rep["accuracy"].tolist() == [pytest.approx(0.75), pytest.approx(0.75)]
    assert rep["selection_rate"].tolist() == [pytest.approx(0.75), pytest.approx(0.25)]
    assert rep["tpr"].tolist() == [pytest.approx(1.0), pytest.approx(0.5)]
    assert rep["fpr"].tolist() == [pytest.approx(0.5), pytest.approx(0.0)]

    expected_dp = demographic_parity_difference(
        [1, 1, 1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]
    )
    expected_eo = equalized_odds_difference(
        [1, 1, 0, 0, 1, 1, 0, 0], [1, 1, 1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]
    )
    assert rep["dp_diff"].tolist() == [pytest.approx(expected_dp)] * 2
    assert rep["eo_diff"].tolist() == [pytest.approx(expected_eo)] * 2

    # Grupo sem negativos não dispara RuntimeWarning e retorna fpr=NaN
    df_pos = _FakeDataFrame({"yt": [1, 1, 1, 0], "yp": [1, 0, 1, 0], "g": ["A", "A", "B", "B"]})
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        rep_pos = fairness_dataframe_report(df_pos, "yt", "yp", "g", pandas_module=_FakePandas)
    assert math.isnan(rep_pos["fpr"][0]) and rep_pos["fpr"][1] == pytest.approx(0.0)


def test_experiment_runs_to_dataframe_on_tmp_path(tmp_path):
    """Compila leaderboard a partir de subdiretórios reais de ExperimentRun em tmp_path."""
    with ExperimentRun(
        tmp_path, "baseline", {"lr": 0.01, "model": {"hidden": 32}}, seed=1, run_id="r1"
    ) as run1:
        run1.write_json("metrics.json", {"val_loss": 0.25, "eval": {"acc": 0.91}})
        run1.record_artifact("metrics.json")

    with ExperimentRun(
        tmp_path, "tuned", {"lr": 0.005, "dropout": 0.1}, seed=2, run_id="r2"
    ) as run2:
        run2.write_json("metrics.json", {"val_loss": 0.12, "eval": {"acc": 0.96}})
        run2.record_artifact("metrics.json")
        run2.write_json("extra.json", {"ok": True})
        run2.record_artifact("extra.json")

    board = experiment_runs_to_dataframe(tmp_path, pandas_module=_FakePandas)
    assert len(board) == 2
    for req_col in (
        "run_dir",
        "status",
        "n_artifacts",
        "cfg.lr",
        "cfg.dropout",
        "cfg.model.hidden",
        "metric.val_loss",
        "metric.eval.acc",
    ):
        assert req_col in board.columns

    by_name = {board["name"][i]: {c: board[c][i] for c in board.columns} for i in range(len(board))}
    assert by_name["baseline"]["status"] == "completed"
    assert by_name["baseline"]["n_artifacts"] == 1
    assert by_name["baseline"]["cfg.model.hidden"] == 32
    assert by_name["baseline"]["cfg.dropout"] is None
    assert by_name["baseline"]["metric.val_loss"] == pytest.approx(0.25)

    assert by_name["tuned"]["status"] == "completed"
    assert by_name["tuned"]["n_artifacts"] == 2
    assert by_name["tuned"]["cfg.dropout"] == pytest.approx(0.1)
    assert by_name["tuned"]["metric.eval.acc"] == pytest.approx(0.96)

    # Diretório vazio retorna tabela vazia; inexistente dispara FileNotFoundError
    empty_dir = tmp_path / "vazio"
    empty_dir.mkdir()
    empty_board = experiment_runs_to_dataframe(empty_dir, pandas_module=_FakePandas)
    assert len(empty_board) == 0 and "status" in empty_board.columns
    with pytest.raises(FileNotFoundError):
        experiment_runs_to_dataframe(tmp_path / "nao_existe", pandas_module=_FakePandas)


def test_history_to_dataframe_ema_and_report_to_dataframe():
    """Valida history_to_dataframe com suavização EMA e report_to_dataframe."""
    hist = {"loss": [1.0, 0.5, 0.25], "acc": [0.6, 0.8, 0.9]}
    df_plain = history_to_dataframe(hist, pandas_module=_FakePandas)
    assert df_plain.columns == ["epoch", "loss", "acc"]
    assert df_plain["epoch"].tolist() == [1, 2, 3]

    df_ema = history_to_dataframe(hist, smooth_alpha=0.5, pandas_module=_FakePandas)
    assert df_ema.columns == ["epoch", "loss", "loss_ema", "acc", "acc_ema"]
    assert np.allclose(df_ema["loss_ema"].tolist(), [1.0, 0.75, 0.5])
    assert np.allclose(df_ema["acc_ema"].tolist(), [0.6, 0.7, 0.8])

    with pytest.raises(ValueError, match="smooth_alpha"):
        history_to_dataframe(hist, smooth_alpha=0.0, pandas_module=_FakePandas)

    rep_groups = report_to_dataframe(
        {"groups": {"A": {"acc": 0.9}, "B": {"acc": 0.8}}}, pandas_module=_FakePandas
    )
    assert rep_groups.columns == ["group", "acc"]
    rep_list = report_to_dataframe(
        [{"step": 1, "loss": 0.5}, {"step": 2, "loss": 0.3, "lr": 0.01}],
        pandas_module=_FakePandas,
    )
    assert rep_list.columns == ["step", "loss", "lr"]
    assert rep_list["lr"].tolist() == [None, 0.01]


@pytest.mark.skipif(importlib.util.find_spec("pandas") is None, reason="pandas não instalado")
def test_real_pandas_end_to_end_pipeline(tmp_path):
    """Integração completa com ``pandas.DataFrame`` real quando instalado."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "x1": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0],
            "cat": ["a", "b", "a", "c", "b", "a"],
            "ts": pd.to_datetime(
                [
                    "2025-01-01 00:00",
                    "2025-02-02 06:00",
                    "2025-03-03 12:00",
                    "2025-04-04 18:00",
                    "2025-05-05 00:00",
                    "2025-06-06 06:00",
                ]
            ),
            "y": [0, 1, 0, 1, 0, 1],
            "w": [1.0, 1.5, 1.0, 2.0, 1.0, 1.5],
        }
    )
    tr_df, va_df, te_df = split_dataframe(df, time_col="ts", val_size=0.2, test_size=0.2)
    assert len(tr_df) + len(va_df) + len(te_df) == len(df)

    prep = DataFramePreprocessor(
        num_cols=["x1"], cat_cols=["cat"], datetime_cols=["ts"], target_col="y"
    ).fit(tr_df)
    ds_tr = DataFrameDataset(tr_df, weight_col="w", preprocessor=prep)
    ds_va = DataFrameDataset(va_df, preprocessor=prep)
    assert len(ds_tr) == len(tr_df) and len(ds_va) == len(va_df)

    lag_df = add_lag_rolling_features(df, "x1", lags=(1,), windows=(2,), time_col="ts")
    assert "x1_lag_1" in lag_df.columns and "x1_roll_mean_2" in lag_df.columns

    drift_df = evaluate_dataframe_drift(tr_df, va_df, num_cols=["x1"], cat_cols=["cat"])
    assert list(drift_df["column"]) == ["x1", "cat"]

    fair_df = fairness_dataframe_report(
        pd.DataFrame({"yt": [1, 0, 1, 0], "yp": [1, 0, 0, 0], "s": ["g1", "g1", "g2", "g2"]}),
        "yt",
        "yp",
        "s",
    )
    assert list(fair_df["group"]) == ["g1", "g2"]

    hist_df = history_to_dataframe({"loss": [1.0, 0.5]}, smooth_alpha=0.5)
    assert list(hist_df.columns) == ["epoch", "loss", "loss_ema"]

    with ExperimentRun(tmp_path, "pd_run", {"lr": 1e-3}, seed=42, run_id="p1") as run:
        run.write_json("metrics.json", {"loss": 0.1})
    lb = experiment_runs_to_dataframe(tmp_path)
    assert len(lb) == 1 and float(lb["metric.loss"].iloc[0]) == pytest.approx(0.1)
