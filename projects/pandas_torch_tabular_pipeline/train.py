#!/usr/bin/env python3
"""Pipeline tabular ponta a ponta com FT-Transformer, calibração, conformal e interop opcional.

Executa integralmente em NumPy puro quando ``pandas`` e ``torch`` não estão instalados
(``pandas_used=False``, ``torch_used=False``). Quando os extras opcionais estão presentes,
ativa automaticamente ``pandas.DataFrame`` com ``DataFramePreprocessor``,
``DataFrameDataset`` e ``evaluate_dataframe_drift`` e, sob ``--export-torch``, exporta
pesos ``.pt`` e executa ``convert_module_to_torch``, ``verify_module_parity`` e
``benchmark_vs_pytorch``.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import minitorch as mt  # noqa: E402
from minitorch import (  # noqa: E402
    data,
    diagnostics,
    evaluation,
    interop_pandas,
    interop_torch,
    metrics,
    nn,
    optim,
)
from minitorch import functional as F  # noqa: E402
from minitorch.experiment import ExperimentRun  # noqa: E402
from minitorch.nn.tabular import FTTransformer  # noqa: E402
from minitorch.nn.utils import clip_grad_norm_  # noqa: E402
from minitorch.reproducibility import seed_everything  # noqa: E402
from minitorch.uncertainty import SplitConformalClassifier, TemperatureScaler  # noqa: E402

NUM_COLS: Tuple[str, ...] = ("num_0", "num_1", "num_2", "num_3")
CAT_COLS: Tuple[str, ...] = ("cat_region", "cat_tier")
CAT_VOCAB: Dict[str, Tuple[str, ...]] = {
    "cat_region": ("norte", "sul", "leste"),
    "cat_tier": ("basico", "padrao", "avancado", "premium"),
}
TARGET_COL = "target"


def _import_optional(module_name: str) -> Any:
    """Importa uma dependência opcional sob demanda, retornando ``None`` se ausente."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _finite_or_none(value: Any) -> Optional[float]:
    """Converte escalar numérico em ``float`` finito ou ``None`` para JSON estrito."""
    if value is None:
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _validate_run_params(
    *,
    epochs: int,
    seed: int,
    learning_rate: float,
    alpha: float,
    export_torch: bool,
) -> None:
    """Valida estritamente hiperparâmetros públicos de ``run(...)``."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs deve ser um inteiro >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed deve ser um inteiro >= 0")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or float(learning_rate) <= 0.0
    ):
        raise ValueError("learning_rate deve ser positivo e finito")
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(float(alpha))
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise ValueError("alpha deve estar estritamente em (0, 1)")
    if not isinstance(export_torch, bool):
        raise ValueError("export_torch deve ser booleano")


def _stratified_split_indices(
    y: np.ndarray, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Divide índices em treino/validação/teste preservando proporções por classe."""
    labels = np.unique(y)
    if len(y) < 15 or any(np.count_nonzero(y == lbl) < 3 for lbl in labels):
        raise ValueError("são necessárias ao menos 3 amostras por classe e 15 no total")
    rng = np.random.default_rng(seed)
    tr_parts, va_parts, te_parts = [], [], []
    for lbl in labels:
        idx = rng.permutation(np.flatnonzero(y == lbl))
        n_te = max(1, int(round(len(idx) * 0.15)))
        n_va = max(1, int(round(len(idx) * 0.15)))
        if n_te + n_va >= len(idx):
            n_te, n_va = 1, 1
        te_parts.append(idx[:n_te])
        va_parts.append(idx[n_te : n_te + n_va])
        tr_parts.append(idx[n_te + n_va :])
    return (
        rng.permutation(np.concatenate(tr_parts)),
        rng.permutation(np.concatenate(va_parts)),
        rng.permutation(np.concatenate(te_parts)),
    )


def _sample_tabular_block(
    rng: np.random.Generator, n: int, *, drift: bool, ensure_all_cats: bool
) -> Dict[str, Any]:
    """Gera um bloco tabular misto (4 numéricas + 2 categóricas) com P(Y|X) estacionário."""
    x_num = rng.standard_normal((n, 4)).astype(np.float64)
    if drift:
        # Deriva sutil de covariáveis em teste mantendo a regra condicional P(Y|X).
        x_num[:, 0] = x_num[:, 0] + 0.35
        x_num[:, 1] = x_num[:, 1] * 1.15 + 0.25
        x_num[:, 2] = x_num[:, 2] - 0.30

    c0 = rng.integers(0, len(CAT_VOCAB["cat_region"]), size=n, dtype=np.int64)
    c1 = rng.integers(0, len(CAT_VOCAB["cat_tier"]), size=n, dtype=np.int64)
    if ensure_all_cats and n >= 4:
        c0[:3] = np.array([0, 1, 2], dtype=np.int64)
        c1[:4] = np.array([0, 1, 2, 3], dtype=np.int64)
        rng.shuffle(c0)
        rng.shuffle(c1)

    w0 = np.array([1.2, -0.5, -0.7], dtype=np.float64)[c0]
    w1 = np.array([-0.8, 0.0, 0.6, 1.0], dtype=np.float64)[c1]
    s0 = 2.0 * x_num[:, 0] - 1.1 * x_num[:, 1] + 0.7 * x_num[:, 2] + w0
    s1 = -1.5 * x_num[:, 0] + 2.0 * x_num[:, 1] - 0.6 * x_num[:, 3] - 0.5 * w1
    s2 = -0.5 * x_num[:, 0] - 0.9 * x_num[:, 1] + 1.9 * x_num[:, 3] + w1
    logits = np.stack([s0, s1, s2], axis=1) + rng.normal(0.0, 0.22, size=(n, 3))
    y = np.argmax(logits, axis=1).astype(np.int64)

    reg_vocab = CAT_VOCAB["cat_region"]
    tier_vocab = CAT_VOCAB["cat_tier"]
    return {
        "x_num": x_num,
        "cats": {
            "cat_region": [reg_vocab[int(i)] for i in c0],
            "cat_tier": [tier_vocab[int(i)] for i in c1],
        },
        "y": y,
    }


def make_synthetic_tabular_splits(
    seed: int = 42,
    n_train: int = 240,
    n_val: int = 80,
    n_test: int = 80,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Tuple[str, ...], Tuple[str, ...]]:
    """Cria splits sintéticos (4 numéricas + 2 categóricas) com deriva sutil em teste."""
    rng = np.random.default_rng(seed)
    tr = _sample_tabular_block(rng, n_train, drift=False, ensure_all_cats=True)
    va = _sample_tabular_block(rng, n_val, drift=False, ensure_all_cats=False)
    te = _sample_tabular_block(rng, n_test, drift=True, ensure_all_cats=False)
    return tr, va, te, NUM_COLS, CAT_COLS


def _slice_block(
    x_num: Optional[np.ndarray],
    cats: Dict[str, List[Any]],
    y: np.ndarray,
    idx: np.ndarray,
) -> Dict[str, Any]:
    return {
        "x_num": None if x_num is None else x_num[idx],
        "cats": {k: [vals[int(i)] for i in idx] for k, vals in cats.items()},
        "y": y[idx],
    }


def _load_csv_splits(
    csv_path: Path, seed: int, pd_mod: Any
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Tuple[str, ...], Tuple[str, ...]]:
    """Carrega CSV tabular misto via Pandas (se disponível) ou ``csv.DictReader``."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"arquivo CSV não encontrado: {csv_path}")

    if pd_mod is not None:
        df = pd_mod.read_csv(csv_path)
        if len(df) < 15 or len(df.columns) < 2:
            raise ValueError("CSV precisa de ao menos 15 linhas e 2 colunas")
        target_col = TARGET_COL if TARGET_COL in df.columns else str(df.columns[-1])
        feat_cols = [str(c) for c in df.columns if str(c) != target_col]
        num_cols = tuple(c for c in feat_cols if pd_mod.api.types.is_numeric_dtype(df[c]))
        cat_cols = tuple(c for c in feat_cols if c not in num_cols)
        x_num = df[list(num_cols)].to_numpy(dtype=np.float64) if num_cols else None
        if x_num is not None and not np.isfinite(x_num).all():
            raise ValueError("CSV contém NaN ou infinito nas colunas numéricas")
        cats = {c: [str(v) for v in df[c].to_numpy()] for c in cat_cols}
        raw_y = list(df[target_col].to_numpy())
    else:
        with csv_path.open("r", newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) < 15 or not rows[0] or len(rows[0]) < 2:
            raise ValueError("CSV precisa de ao menos 15 linhas e 2 colunas")
        cols = list(rows[0].keys())
        target_col = TARGET_COL if TARGET_COL in cols else cols[-1]
        feat_cols = [c for c in cols if c != target_col]
        num_list: List[str] = []
        cat_list: List[str] = []
        parsed_num: Dict[str, np.ndarray] = {}
        for col in feat_cols:
            try:
                arr = np.asarray([float(r[col]) for r in rows], dtype=np.float64)
                if not np.isfinite(arr).all():
                    raise ValueError("valor não finito")
                num_list.append(col)
                parsed_num[col] = arr
            except (TypeError, ValueError):
                cat_list.append(col)
        num_cols = tuple(num_list)
        cat_cols = tuple(cat_list)
        x_num = np.column_stack([parsed_num[c] for c in num_cols]) if num_cols else None
        cats = {c: [str(r[c]) for r in rows] for c in cat_cols}
        raw_y = [r[target_col] for r in rows]

    try:
        y_float = np.asarray([float(v) for v in raw_y], dtype=np.float64)
        if np.isfinite(y_float).all() and np.equal(y_float, np.floor(y_float)).all():
            uniq = sorted({int(v) for v in y_float})
            label_map = {v: i for i, v in enumerate(uniq)}
            y = np.asarray([label_map[int(v)] for v in y_float], dtype=np.int64)
        else:
            raise ValueError("rótulo não inteiro")
    except (TypeError, ValueError):
        uniq_s = sorted({str(v) for v in raw_y})
        label_map_s = {v: i for i, v in enumerate(uniq_s)}
        y = np.asarray([label_map_s[str(v)] for v in raw_y], dtype=np.int64)

    tr_i, va_i, te_i = _stratified_split_indices(y, seed)
    return (
        _slice_block(x_num, cats, y, tr_i),
        _slice_block(x_num, cats, y, va_i),
        _slice_block(x_num, cats, y, te_i),
        num_cols,
        cat_cols,
    )


def _compute_numpy_drift(
    raw_train_num: Optional[np.ndarray],
    raw_test_num: Optional[np.ndarray],
    num_cols: Sequence[str],
) -> Dict[str, Any]:
    """Calcula PSI e distância de Wasserstein-1 por coluna numérica entre treino e teste."""
    features: Dict[str, Dict[str, Any]] = {}
    psi_vals: List[float] = []
    if raw_train_num is not None and raw_test_num is not None:
        for idx, col in enumerate(num_cols):
            ref = raw_train_num[:, idx]
            cur = raw_test_num[:, idx]
            psi = float(evaluation.psi_score(ref, cur))
            w1 = float(evaluation.wasserstein_1d(ref, cur))
            status = "drift" if psi >= 0.25 else ("warning" if psi >= 0.10 else "ok")
            features[col] = {
                "kind": "numeric",
                "psi": psi,
                "wasserstein_1d": w1,
                "status": status,
            }
            psi_vals.append(psi)
    max_psi = max(psi_vals) if psi_vals else 0.0
    mean_psi = float(np.mean(psi_vals)) if psi_vals else 0.0
    return {
        "method": "minitorch.evaluation.psi_score",
        "pandas_used": False,
        "features": features,
        "max_psi": max_psi,
        "mean_psi": mean_psi,
        "drift_detected": bool(max_psi >= 0.10),
        "num_features_checked": len(features),
    }


def _block_to_dataframe(
    block: Dict[str, Any],
    num_cols: Sequence[str],
    cat_cols: Sequence[str],
    pd_mod: Any,
) -> Any:
    """Converte um split tabular em ``pandas.DataFrame`` preservando tipos originais."""
    cols: Dict[str, Any] = {}
    if block["x_num"] is not None:
        for idx, name in enumerate(num_cols):
            cols[name] = block["x_num"][:, idx]
    for name in cat_cols:
        cols[name] = block["cats"][name]
    cols[TARGET_COL] = block["y"]
    return pd_mod.DataFrame(cols)


def _dataframe_drift_to_json(drift_df: Any) -> Dict[str, Any]:
    """Converte a tabela de ``evaluate_dataframe_drift`` em relatório JSON estrito."""
    features: Dict[str, Dict[str, Any]] = {}
    psi_vals: List[float] = []
    n_rows = len(drift_df)
    for idx in range(n_rows):
        row = drift_df.iloc[idx]
        col = str(row["column"])
        psi_val = float(row["psi"])
        psi_vals.append(psi_val)
        features[col] = {
            "kind": str(row["kind"]),
            "psi": psi_val,
            "ks_stat": _finite_or_none(row["ks_stat"]),
            "wasserstein_1d": _finite_or_none(row["wasserstein_1d"]),
            "mean_shift": _finite_or_none(row["mean_shift"]),
            "status": str(row["status"]),
        }
    max_psi = max(psi_vals) if psi_vals else 0.0
    mean_psi = float(np.mean(psi_vals)) if psi_vals else 0.0
    return {
        "method": "minitorch.interop_pandas.evaluate_dataframe_drift",
        "pandas_used": True,
        "features": features,
        "max_psi": max_psi,
        "mean_psi": mean_psi,
        "drift_detected": bool(max_psi >= 0.10),
        "num_features_checked": len(features),
    }


def _prepare_datasets(
    tr_raw: Dict[str, Any],
    va_raw: Dict[str, Any],
    te_raw: Dict[str, Any],
    num_cols: Tuple[str, ...],
    cat_cols: Tuple[str, ...],
    pd_mod: Any,
) -> Dict[str, Any]:
    """Prepara datasets padronizados (sem vazamento) e relatório de deriva."""
    if pd_mod is not None:
        train_df = _block_to_dataframe(tr_raw, num_cols, cat_cols, pd_mod)
        val_df = _block_to_dataframe(va_raw, num_cols, cat_cols, pd_mod)
        test_df = _block_to_dataframe(te_raw, num_cols, cat_cols, pd_mod)

        drift_df = interop_pandas.evaluate_dataframe_drift(
            train_df,
            test_df,
            num_cols=num_cols,
            cat_cols=cat_cols,
            pandas_module=pd_mod,
        )
        drift_report = _dataframe_drift_to_json(drift_df)

        preproc = interop_pandas.DataFramePreprocessor(
            num_cols=num_cols,
            cat_cols=cat_cols,
            target_col=TARGET_COL,
            impute="median",
            scale="standard",
            cat_encoding="ordinal",
            dtype=np.float64,
            target_dtype=np.int64,
        ).fit(train_df)

        ds_tr = interop_pandas.DataFrameDataset(train_df, preprocessor=preproc)
        ds_va = interop_pandas.DataFrameDataset(val_df, preprocessor=preproc)
        ds_te = interop_pandas.DataFrameDataset(test_df, preprocessor=preproc)
        return {
            "train_ds": ds_tr,
            "val_ds": ds_va,
            "test_ds": ds_te,
            "cardinalities": ds_tr.cardinalities,
            "n_num": len(num_cols),
            "y_val": ds_va.y,
            "y_test": ds_te.y,
            "x_num_val": ds_va.x_num,
            "x_cat_val": ds_va.x_cat,
            "x_num_test": ds_te.x_num,
            "x_cat_test": ds_te.x_cat,
            "drift_report": drift_report,
            "pandas_used": True,
            "preprocessor": "DataFramePreprocessor",
        }

    # Caminho 100% NumPy (sem dependência de pandas).
    drift_report = _compute_numpy_drift(tr_raw["x_num"], te_raw["x_num"], num_cols)
    if tr_raw["x_num"] is not None:
        mu = tr_raw["x_num"].mean(axis=0)
        sd = tr_raw["x_num"].std(axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        x_num_tr: Optional[np.ndarray] = ((tr_raw["x_num"] - mu) / sd).astype(np.float64)
        x_num_va: Optional[np.ndarray] = ((va_raw["x_num"] - mu) / sd).astype(np.float64)
        x_num_te: Optional[np.ndarray] = ((te_raw["x_num"] - mu) / sd).astype(np.float64)
    else:
        x_num_tr = x_num_va = x_num_te = None

    cards: List[int] = []
    if cat_cols:
        tr_cols, va_cols, te_cols = [], [], []
        for col in cat_cols:
            uniques = sorted(set(tr_raw["cats"][col]), key=str)
            mapping = {v: i for i, v in enumerate(uniques)}
            cards.append(len(mapping))
            tr_cols.append(np.asarray([mapping[v] for v in tr_raw["cats"][col]], dtype=np.int64))
            va_cols.append(np.asarray([mapping[v] for v in va_raw["cats"][col]], dtype=np.int64))
            te_cols.append(np.asarray([mapping[v] for v in te_raw["cats"][col]], dtype=np.int64))
        x_cat_tr: Optional[np.ndarray] = np.stack(tr_cols, axis=1)
        x_cat_va: Optional[np.ndarray] = np.stack(va_cols, axis=1)
        x_cat_te: Optional[np.ndarray] = np.stack(te_cols, axis=1)
    else:
        x_cat_tr = x_cat_va = x_cat_te = None

    def _make_td(
        xn: Optional[np.ndarray], xc: Optional[np.ndarray], y: np.ndarray
    ) -> data.TensorDataset:
        parts = [p for p in (xn, xc, y) if p is not None]
        return data.TensorDataset(*parts)

    return {
        "train_ds": _make_td(x_num_tr, x_cat_tr, tr_raw["y"]),
        "val_ds": _make_td(x_num_va, x_cat_va, va_raw["y"]),
        "test_ds": _make_td(x_num_te, x_cat_te, te_raw["y"]),
        "cardinalities": tuple(cards),
        "n_num": len(num_cols),
        "y_val": va_raw["y"],
        "y_test": te_raw["y"],
        "x_num_val": x_num_va,
        "x_cat_val": x_cat_va,
        "x_num_test": x_num_te,
        "x_cat_test": x_cat_te,
        "drift_report": drift_report,
        "pandas_used": False,
        "preprocessor": "numpy_standardizer",
    }


def _unpack_batch(
    batch: Tuple[np.ndarray, ...], has_num: bool, has_cat: bool
) -> Tuple[Optional[mt.Tensor], Optional[np.ndarray], np.ndarray]:
    cursor = 0
    xb_num = mt.Tensor(batch[cursor]) if has_num else None
    if has_num:
        cursor += 1
    xb_cat = batch[cursor] if has_cat else None
    if has_cat:
        cursor += 1
    yb = np.asarray(batch[cursor], dtype=np.int64)
    return xb_num, xb_cat, yb


def _predict_logits(
    model: FTTransformer,
    x_num: Optional[np.ndarray],
    x_cat: Optional[np.ndarray],
) -> np.ndarray:
    """Executa inferência em lote sem fita de autograd."""
    model.eval()
    with mt.no_grad():
        t_num = mt.Tensor(x_num) if x_num is not None else None
        logits = model(t_num, x_cat)
    return np.asarray(logits.data, dtype=np.float64)


def _summarize_grad_flow(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Resume relatório de fluxo de gradientes em formato compacto para JSON."""
    counts: Dict[str, int] = {}
    norms: List[float] = []
    for item in entries:
        status = str(item.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
        gn = item.get("grad_norm")
        if gn is not None and math.isfinite(float(gn)):
            norms.append(float(gn))
    return {
        "total_params": len(entries),
        "status_counts": counts,
        "max_grad_norm": max(norms) if norms else 0.0,
        "has_non_finite": counts.get("non_finite", 0) > 0,
    }


def _export_and_verify_torch(
    model: FTTransformer,
    experiment: ExperimentRun,
    torch_mod: Any,
    seed: int,
) -> Dict[str, Any]:
    """Exporta ``model.pt`` e executa conversão, paridade e benchmark da cabeça no PyTorch."""
    pt_path = experiment.path_for("model.pt")
    interop_torch.save_torch_checkpoint(model, pt_path, torch_module=torch_mod)
    experiment.record_artifact("model.pt")

    d_in = model.head.in_features
    rng = np.random.default_rng(seed + 101)
    sample_h = rng.standard_normal((16, d_in)).astype(np.float64)

    head_block = nn.Sequential(model.head_norm, model.head)
    th_head = interop_torch.convert_module_to_torch(head_block, torch_module=torch_mod)
    parity = interop_torch.verify_module_parity(
        head_block,
        th_head,
        sample_h,
        sync_weights=True,
        torch_module_lib=torch_mod,
    )
    bench_raw = interop_torch.benchmark_vs_pytorch(
        head_block,
        sample_h,
        repeats=5,
        warmup=1,
        device="cpu",
        torch_module=torch_mod,
    )
    bench = {
        "minitorch_ms": _finite_or_none(bench_raw["minitorch_ms"]),
        "torch_ms": _finite_or_none(bench_raw["torch_ms"]),
        "ratio_mt_over_torch": _finite_or_none(bench_raw["ratio_mt_over_torch"]),
        "max_output_diff": _finite_or_none(bench_raw["max_output_diff"]),
        "device": str(bench_raw["device"]),
        "repeats": int(bench_raw["repeats"]),
    }

    return {
        "enabled": True,
        "torch_available": True,
        "torch_used": True,
        "checkpoint": "model.pt",
        "parity": {
            "passed": bool(parity["passed"]),
            "max_output_diff": float(parity["max_output_diff"]),
            "max_param_grad_diffs": {
                k: float(v) for k, v in parity["max_param_grad_diffs"].items()
            },
            "max_input_grad_diffs": [float(v) for v in parity["max_input_grad_diffs"]],
        },
        "benchmark": bench,
    }


def run(
    *,
    epochs: int = 20,
    seed: int = 42,
    output: Path | str = ROOT / "runs",
    csv_path: Optional[Path | str] = None,
    learning_rate: float = 0.01,
    alpha: float = 0.15,
    export_torch: bool = False,
) -> dict:
    """Executa o pipeline tabular completo e grava artefatos auditáveis com SHA-256."""
    _validate_run_params(
        epochs=epochs,
        seed=seed,
        learning_rate=learning_rate,
        alpha=alpha,
        export_torch=export_torch,
    )

    pd_mod = _import_optional("pandas")
    torch_mod = _import_optional("torch")

    if csv_path is None:
        tr_raw, va_raw, te_raw, num_cols, cat_cols = make_synthetic_tabular_splits(seed=seed)
        source = "synthetic_mixed_tabular_with_drift"
    else:
        resolved = Path(csv_path)
        tr_raw, va_raw, te_raw, num_cols, cat_cols = _load_csv_splits(resolved, seed, pd_mod)
        source = str(resolved.resolve())

    prep = _prepare_datasets(tr_raw, va_raw, te_raw, num_cols, cat_cols, pd_mod)
    n_num = int(prep["n_num"])
    cardinalities = tuple(int(c) for c in prep["cardinalities"])
    has_num = n_num > 0
    has_cat = len(cardinalities) > 0
    n_classes = int(max(tr_raw["y"].max(), va_raw["y"].max(), te_raw["y"].max()) + 1)

    model = FTTransformer(
        n_num_features=n_num,
        d_token=16,
        n_heads=2,
        n_layers=1,
        n_classes=n_classes,
        cardinalities=cardinalities,
        ff_mult=2,
        dropout=0.0,
        rng=np.random.default_rng(seed),
    )
    seed_everything(seed, model)
    train_loader = data.DataLoader(prep["train_ds"], batch_size=32, shuffle=True, seed=seed)
    optimizer = optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=1e-4)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_val_loss = math.inf
    best_val_epoch = 1
    best_state = model.state_dict()
    grad_entries: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses: List[float] = []
        for batch in train_loader:
            xb_num, xb_cat, yb = _unpack_batch(batch, has_num, has_cat)
            optimizer.zero_grad()
            logits = model(xb_num, xb_cat)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            if epoch == epochs:
                grad_entries = diagnostics.gradient_flow_report(model, lr=float(learning_rate))
            clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            batch_losses.append(float(loss.data))

        val_logits = _predict_logits(model, prep["x_num_val"], prep["x_cat_val"])
        val_loss = float(F.cross_entropy(mt.Tensor(val_logits), prep["y_val"]).data)
        val_acc = float(metrics.accuracy(val_logits, prep["y_val"]))
        history["train_loss"].append(float(np.mean(batch_losses)))
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_epoch = epoch
            best_state = model.state_dict()

    model.load_state_dict(best_state)
    val_logits = _predict_logits(model, prep["x_num_val"], prep["x_cat_val"])
    test_logits = _predict_logits(model, prep["x_num_test"], prep["x_cat_test"])

    scaler = TemperatureScaler()
    temperature = float(scaler.fit(val_logits, prep["y_val"], lr=0.05, max_iter=80))
    with mt.no_grad():
        val_probs = np.asarray(
            F.softmax(scaler(mt.Tensor(val_logits)), axis=1).data, dtype=np.float64
        )
        test_probs = np.asarray(
            F.softmax(scaler(mt.Tensor(test_logits)), axis=1).data, dtype=np.float64
        )
        raw_test_probs = np.asarray(
            F.softmax(mt.Tensor(test_logits), axis=1).data, dtype=np.float64
        )

    conformal = SplitConformalClassifier(alpha=float(alpha))
    conformal_qhat = float(conformal.calibrate(val_probs, prep["y_val"]))
    conformal_eval = conformal.evaluate(test_probs, prep["y_test"])

    pr_f1 = metrics.precision_recall_f1(test_logits, prep["y_test"], num_classes=n_classes)
    grad_summary = _summarize_grad_flow(grad_entries)
    drift_report = prep["drift_report"]

    history_columns: List[str] = list(history.keys())
    if pd_mod is not None:
        hist_df = interop_pandas.history_to_dataframe(history, pandas_module=pd_mod)
        history_columns = [str(c) for c in hist_df.columns]

    config = {
        "task": "pandas_torch_tabular_pipeline",
        "source": source,
        "epochs": epochs,
        "seed": seed,
        "learning_rate": float(learning_rate),
        "alpha": float(alpha),
        "export_torch": export_torch,
        "num_cols": list(num_cols),
        "cat_cols": list(cat_cols),
        "cardinalities": list(cardinalities),
        "classes": n_classes,
        "pandas_used": bool(prep["pandas_used"]),
        "preprocessor": str(prep["preprocessor"]),
    }

    with ExperimentRun(output, "pandas-torch-tabular-pipeline", config, seed=seed) as experiment:
        mt.save(model.state_dict(), experiment.path_for("model.npz"))
        experiment.record_artifact("model.npz")

        experiment.write_json("drift_report.json", drift_report)
        experiment.record_artifact("drift_report.json")

        if export_torch and torch_mod is not None:
            torch_export = _export_and_verify_torch(model, experiment, torch_mod, seed)
            torch_used = True
        else:
            reason = (
                "export_torch=False"
                if not export_torch
                else "torch não instalado no ambiente"
            )
            torch_export = {
                "enabled": export_torch,
                "torch_available": torch_mod is not None,
                "torch_used": False,
                "reason": reason,
            }
            torch_used = False

        result: Dict[str, Any] = {
            "pandas_used": bool(prep["pandas_used"]),
            "torch_used": bool(torch_used),
            "test_accuracy": float(metrics.accuracy(test_logits, prep["y_test"])),
            "macro_precision": float(pr_f1["precision"]),
            "macro_recall": float(pr_f1["recall"]),
            "macro_f1": float(pr_f1["f1"]),
            "temperature": temperature,
            "raw_brier_score": float(evaluation.brier_score(raw_test_probs, prep["y_test"])),
            "calibrated_brier_score": float(evaluation.brier_score(test_probs, prep["y_test"])),
            "calibrated_ece": float(
                metrics.expected_calibration_error(test_probs, prep["y_test"])
            ),
            "conformal_alpha": float(alpha),
            "conformal_qhat": conformal_qhat,
            "conformal_coverage": float(conformal_eval["empirical_coverage"]),
            "conformal_avg_set_size": float(conformal_eval["average_set_size"]),
            "best_val_epoch": int(best_val_epoch),
            "best_val_loss": float(best_val_loss),
            "history_columns": history_columns,
            "gradient_flow": grad_summary,
            "drift_summary": {
                "max_psi": float(drift_report["max_psi"]),
                "mean_psi": float(drift_report["mean_psi"]),
                "drift_detected": bool(drift_report["drift_detected"]),
                "num_features_checked": int(drift_report["num_features_checked"]),
            },
            "torch_export": torch_export,
        }
        experiment.write_json("metrics.json", result)
        experiment.record_artifact("metrics.json")
        return {"run_dir": str(experiment.path), **result}


def main(argv: Optional[List[str]] = None) -> int:
    """Ponto de entrada de linha de comando do pipeline tabular Pandas/PyTorch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20, help="Número de épocas de treino")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória")
    parser.add_argument("--output", type=Path, default=ROOT / "runs", help="Diretório de saída")
    parser.add_argument(
        "--csv", type=Path, default=None, help="CSV opcional com colunas numéricas/categóricas"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.01, help="Taxa de aprendizado do AdamW"
    )
    parser.add_argument(
        "--alpha", type=float, default=0.15, help="Nível de erro alvo da predição conforme"
    )
    parser.add_argument(
        "--export-torch",
        action="store_true",
        help="Exporta checkpoint .pt e verifica paridade/latência quando torch está instalado",
    )
    args = parser.parse_args(argv)
    result = run(
        epochs=args.epochs,
        seed=args.seed,
        output=args.output,
        csv_path=args.csv,
        learning_rate=args.learning_rate,
        alpha=args.alpha,
        export_torch=bool(args.export_torch),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
