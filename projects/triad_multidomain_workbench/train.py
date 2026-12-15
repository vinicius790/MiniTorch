#!/usr/bin/env python3
"""Bancada multi-domínio da tríade NumPy + Pandas + PyTorch no MiniTorch.

Orquestra até 5 fluxos reprodutíveis em uma única execução auditável do
``ExperimentRun`` com artefatos verificados por SHA-256:

1. ``tabular``: ``TriadSession.prepare_tabular``, ``FTTransformer``,
   ``TemperatureScaler``, ``SplitConformalClassifier``, quantização dinâmica
   ``int8`` (``quantization_report_to_dataframe``), auditoria conforme
   (``conformal_audit_to_dataframe``), deriva (``evaluate_dataframe_drift``) e
   paridade opcional em PyTorch.
2. ``timeseries``: painel multi-entidade com ``timeseries_from_dataframe``,
   ``RevIN`` + ``DLinear``, ``forecast_to_dataframe`` e métricas ``smape``/``mase``.
3. ``graph_egnn``: ``graph_from_dataframes`` com coordenadas 3D, ``GCNConv`` +
   ``EGNNLayer``, verificação exata de equivariância E(3) e ``graph_to_torch_dict``
   opcional.
4. ``pinn_bayesopt``: ``PINNNet`` resolvendo Poisson 1D via ``PINNSolver``,
   ``pinn_solution_to_dataframe``, ajuste de taxa de aprendizado por
   ``BayesianOptimizer`` (``bayes_opt_to_dataframe``), ``autograd_tape_to_dataframe``
   e ``verify_pinn_jet_vs_torch_autograd`` opcional.
5. ``alignment_rl``: ``preference_dataframe_to_batches``, ``dpo_loss`` +
   ``alignment_audit_to_dataframe``, ``PPO`` no ambiente ``CartPole``,
   ``rl_rollout_to_dataframe`` e ``export_rl_policy_to_torch`` opcional.

Funciona 100% offline em NumPy puro (usando um DataFrame duck-typed leve quando
``pandas`` não está instalado e reportando ``torch_used: False`` quando ``torch``
está ausente ou desabilitado) e ativa automaticamente ``pandas``/``torch`` reais
quando disponíveis.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import minitorch as mt  # noqa: E402
from minitorch import (  # noqa: E402
    alignment,
    bayes_opt,
    data,
    interop_domains,
    interop_hub,
    interop_pandas,
    interop_torch,
    metrics,
    nn,
    optim,
    pinn,
    quantization,
    timeseries,
)
from minitorch import functional as F  # noqa: E402
from minitorch.experiment import ExperimentRun  # noqa: E402
from minitorch.nn.geometric import EGNNLayer  # noqa: E402
from minitorch.nn.graph import GCNConv  # noqa: E402
from minitorch.nn.tabular import FTTransformer  # noqa: E402
from minitorch.nn.utils import clip_grad_norm_  # noqa: E402
from minitorch.reproducibility import seed_everything  # noqa: E402
from minitorch.rl.core import compute_gae  # noqa: E402
from minitorch.rl.envs import CartPole  # noqa: E402
from minitorch.rl.ppo import PPO  # noqa: E402
from minitorch.text import CharTokenizer  # noqa: E402
from minitorch.uncertainty import SplitConformalClassifier, TemperatureScaler  # noqa: E402

VALID_TASKS: Tuple[str, ...] = (
    "tabular",
    "timeseries",
    "graph_egnn",
    "pinn_bayesopt",
    "alignment_rl",
)


# ============================================== dublê leve duck-typed de DataFrame


class _MiniSeries:
    """Série duck-typed mínima compatível com ``pandas.Series`` para modo offline."""

    def __init__(self, values: Sequence[Any]) -> None:
        self._values = list(values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, idx: Any) -> Any:
        return self._values[idx]

    def __iter__(self) -> Any:
        return iter(self._values)

    def to_numpy(self, dtype: Any = None, na_value: Any = None) -> np.ndarray:
        vals = self._values
        if na_value is not None:
            vals = [na_value if v is None else v for v in vals]
        if dtype is not None:
            return np.asarray(vals, dtype=dtype)
        return np.asarray(vals)

    def tolist(self) -> List[Any]:
        return list(self._values)


class _MiniILoc:
    """Indexador ``.iloc`` mínimo para ``_MiniDataFrame``."""

    def __init__(self, df: "_MiniDataFrame") -> None:
        self._df = df

    def __getitem__(self, key: Any) -> Any:
        n = len(self._df)
        if isinstance(key, (int, np.integer)):
            pos = int(key)
            return {col: self._df._data[col][pos] for col in self._df.columns}
        if isinstance(key, slice):
            indices = list(range(*key.indices(n)))
        elif isinstance(key, np.ndarray) and key.dtype == bool:
            indices = np.flatnonzero(key).tolist()
        else:
            indices = [int(i) for i in key]
        return _MiniDataFrame(
            {col: [self._df._data[col][i] for i in indices] for col in self._df.columns}
        )


class _MiniDataFrame:
    """DataFrame leve em memória para executar adaptadores sem ``pandas`` instalado."""

    def __init__(self, payload: Any = None) -> None:
        if payload is None:
            self._data: Dict[str, List[Any]] = {}
        elif isinstance(payload, _MiniDataFrame):
            self._data = {k: list(v) for k, v in payload._data.items()}
        elif isinstance(payload, Mapping):
            self._data = {str(k): list(v) for k, v in payload.items()}
        elif isinstance(payload, list):
            keys: List[str] = []
            for row in payload:
                for k in row:
                    ks = str(k)
                    if ks not in keys:
                        keys.append(ks)
            self._data = {k: [row.get(k, None) for row in payload] for k in keys}
        else:
            raise TypeError(f"tipo não suportado em _MiniDataFrame: {type(payload).__name__}")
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
    """Stub mínimo do módulo ``pandas`` contendo ``DataFrame`` duck-typed."""

    DataFrame = _MiniDataFrame


# ============================================================ utilitários gerais


def _import_optional(module_name: str) -> Any:
    """Importa dependência opcional sob demanda, retornando ``None`` se ausente."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _load_pandas_backend() -> Tuple[Any, bool]:
    """Retorna ``(pandas, True)`` se instalado ou ``(_MiniPandas(), False)`` offline."""
    pd_mod = _import_optional("pandas")
    if pd_mod is not None:
        return pd_mod, True
    return _MiniPandas(), False


def _df_column(df: Any, col: str) -> List[Any]:
    """Extrai coluna de DataFrame real ou duck-typed como lista Python."""
    series = df[col]
    if hasattr(series, "tolist") and callable(series.tolist):
        return list(series.tolist())
    if hasattr(series, "to_numpy") and callable(series.to_numpy):
        return series.to_numpy().tolist()
    return list(series)


def _finite_or_none(value: Any) -> Optional[float]:
    """Converte escalar numérico em ``float`` finito ou ``None`` para JSON estrito."""
    if value is None:
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _sanitize_json(obj: Any) -> Any:
    """Normaliza recursivamente estruturas para JSON estrito (``allow_nan=False``)."""
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _finite_or_none(obj)
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)


def _validate_run_params(
    *,
    epochs: Any,
    seed: Any,
    tasks: Any,
    export_torch: Any,
) -> Tuple[str, ...]:
    """Valida estritamente parâmetros de ``run(...)`` rejeitando booleanos/floats."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs deve ser um inteiro >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed deve ser um inteiro >= 0")
    if not isinstance(export_torch, bool):
        raise ValueError("export_torch deve ser booleano")
    if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
        raise ValueError("tasks deve ser uma sequência não vazia de nomes de tarefas")
    task_list = list(tasks)
    if not task_list:
        raise ValueError("tasks não pode estar vazio")
    normalized: List[str] = []
    for item in task_list:
        if not isinstance(item, str) or item not in VALID_TASKS:
            raise ValueError(
                f"tarefa inválida: {item!r}; tarefas suportadas: {list(VALID_TASKS)}"
            )
        if item not in normalized:
            normalized.append(item)
    return tuple(normalized)


def _torch_skip_report(export_torch: bool, torch_available: bool) -> Dict[str, Any]:
    """Cria relatório padronizado quando a etapa PyTorch é ignorada."""
    reason = (
        "export_torch=False"
        if not export_torch
        else "torch não instalado no ambiente"
    )
    return {
        "enabled": bool(export_torch),
        "torch_available": bool(torch_available),
        "torch_used": False,
        "reason": reason,
    }


# ============================================================ 1. Tarefa tabular


def _build_tabular_dataframe(pd_mod: Any, seed: int, n_rows: int = 240) -> Any:
    """Gera DataFrame tabular misto (4 numéricas + 2 categóricas + 3 classes)."""
    rng = np.random.default_rng(seed)
    x_num = rng.standard_normal((n_rows, 4)).astype(np.float64)
    regions = ("norte", "sul", "leste")
    tiers = ("basico", "padrao", "avancado", "premium")

    c0 = rng.integers(0, len(regions), size=n_rows, dtype=np.int64)
    c1 = rng.integers(0, len(tiers), size=n_rows, dtype=np.int64)
    w0 = np.array([1.2, -0.5, -0.7], dtype=np.float64)[c0]
    w1 = np.array([-0.8, 0.0, 0.6, 1.0], dtype=np.float64)[c1]

    s0 = 2.0 * x_num[:, 0] - 1.1 * x_num[:, 1] + 0.7 * x_num[:, 2] + w0
    s1 = -1.5 * x_num[:, 0] + 2.0 * x_num[:, 1] - 0.6 * x_num[:, 3] - 0.5 * w1
    s2 = -0.5 * x_num[:, 0] - 0.9 * x_num[:, 1] + 1.9 * x_num[:, 3] + w1
    logits = np.stack([s0, s1, s2], axis=1) + rng.normal(0.0, 0.25, size=(n_rows, 3))
    y = np.argmax(logits, axis=1).astype(np.int64)

    num_0 = x_num[:, 0].tolist()
    num_1 = x_num[:, 1].tolist()
    num_0[3] = float("nan")
    num_1[11] = float("nan")
    return pd_mod.DataFrame(
        {
            "num_0": num_0,
            "num_1": num_1,
            "num_2": x_num[:, 2].tolist(),
            "num_3": x_num[:, 3].tolist(),
            "cat_region": [regions[int(i)] for i in c0],
            "cat_tier": [tiers[int(i)] for i in c1],
            "target": y.tolist(),
        }
    )


def _run_tabular_task(
    session: interop_hub.TriadSession,
    pd_mod: Any,
    torch_mod: Any,
    *,
    epochs: int,
    seed: int,
    export_torch: bool,
) -> Dict[str, Any]:
    """Executa pipeline tabular completo com FTTransformer, calibração, conformal e int8."""
    num_cols = ("num_0", "num_1", "num_2", "num_3")
    cat_cols = ("cat_region", "cat_tier")
    raw_df = _build_tabular_dataframe(pd_mod, seed=seed, n_rows=240)

    prep = session.prepare_tabular(
        raw_df,
        num_cols=num_cols,
        cat_cols=cat_cols,
        target_col="target",
        val_size=0.20,
        test_size=0.20,
        impute="median",
        scale="standard",
        cat_encoding="ordinal",
        dtype=np.float64,
        target_dtype=np.int64,
    )
    train_ds = prep["train_dataset"]
    val_ds = prep["val_dataset"]
    test_ds = prep["test_dataset"]
    assert train_ds is not None and val_ds is not None and test_ds is not None

    n_num = len(prep["feature_names"])
    cardinalities = tuple(int(c) for c in prep["cardinalities"])
    n_classes = 3
    d_token = 16

    model = FTTransformer(
        n_num_features=n_num,
        d_token=d_token,
        n_heads=2,
        n_layers=1,
        n_classes=n_classes,
        cardinalities=cardinalities,
        ff_mult=2,
        dropout=0.0,
        rng=np.random.default_rng(seed),
    )
    loader = data.DataLoader(train_ds, batch_size=32, shuffle=True, seed=seed)
    optimizer = optim.AdamW(model.parameters(), lr=0.02, weight_decay=1e-4)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    for _ in range(epochs):
        model.train()
        ep_losses: List[float] = []
        for xb_num, xb_cat, yb in loader:
            t_num = xb_num if isinstance(xb_num, mt.Tensor) else mt.Tensor(xb_num)
            y_arr = np.asarray(yb.data if isinstance(yb, mt.Tensor) else yb, dtype=np.int64)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(t_num, xb_cat), y_arr)
            loss.backward()
            clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            ep_losses.append(float(loss.item()))

        model.eval()
        with mt.no_grad():
            val_logits_t = model(mt.Tensor(val_ds.x_num), val_ds.x_cat)
        val_loss = float(F.cross_entropy(val_logits_t, val_ds.y).item())
        val_acc = float(metrics.accuracy(val_logits_t.data, val_ds.y))
        history["train_loss"].append(float(np.mean(ep_losses)))
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

    hist_df = interop_pandas.history_to_dataframe(history, pandas_module=pd_mod)

    model.eval()
    with mt.no_grad():
        val_logits = np.asarray(
            model(mt.Tensor(val_ds.x_num), val_ds.x_cat).data, dtype=np.float64
        )
        test_logits = np.asarray(
            model(mt.Tensor(test_ds.x_num), test_ds.x_cat).data, dtype=np.float64
        )

    scaler = TemperatureScaler()
    temperature = float(scaler.fit(val_logits, val_ds.y, lr=0.05, max_iter=60))
    with mt.no_grad():
        val_probs = np.asarray(
            F.softmax(scaler(mt.Tensor(val_logits)), axis=1).data, dtype=np.float64
        )
        test_probs = np.asarray(
            F.softmax(scaler(mt.Tensor(test_logits)), axis=1).data, dtype=np.float64
        )

    conformal = SplitConformalClassifier(alpha=0.15)
    qhat = float(conformal.calibrate(val_probs, val_ds.y))
    conf_eval = conformal.evaluate(test_probs, test_ds.y)
    conf_df = interop_domains.conformal_audit_to_dataframe(
        test_probs,
        test_ds.y,
        conformal,
        calibrated_probs=test_probs,
        pandas_module=pd_mod,
    )
    pred_df = session.analyze_predictions(
        model,
        (test_ds.x_num, test_ds.x_cat),
        targets=test_ds.y,
        conformal=conformal,
        scaler=scaler,
    )

    # Quantização dinâmica int8 da cabeça de classificação sobre embeddings CLS reais
    with mt.no_grad():
        t_num_te = mt.Tensor(test_ds.x_num)
        tokens = [model.num_tokenizer(t_num_te), model.cat_tokenizer(test_ds.x_cat)]
        cls_tok = model.cls_token.expand(t_num_te.shape[0], 1, d_token)
        encoded = model.encoder(mt.cat([cls_tok] + tokens, axis=1))
        cls_repr = np.asarray(encoded[:, 0, :].data, dtype=np.float64)

    float_head = nn.Sequential(nn.LayerNorm(d_token), nn.Linear(d_token, n_classes))
    float_head[0].load_state_dict(model.head_norm.state_dict())
    float_head[1].load_state_dict(model.head.state_dict())
    quant_head = nn.Sequential(nn.LayerNorm(d_token), nn.Linear(d_token, n_classes))
    quant_head.load_state_dict(float_head.state_dict())
    quantization.quantize_dynamic(quant_head)

    quant_df = interop_domains.quantization_report_to_dataframe(
        float_head, quant_head, cls_repr, pandas_module=pd_mod
    )

    # Avaliação de deriva com perturbação controlada nas colunas numéricas de teste
    test_df = prep["test_df"]
    drifted_df = pd_mod.DataFrame(
        {
            "num_0": [float(v) + 0.55 for v in _df_column(test_df, "num_0")],
            "num_1": [float(v) * 1.2 + 0.30 for v in _df_column(test_df, "num_1")],
            "num_2": [float(v) - 0.35 for v in _df_column(test_df, "num_2")],
            "num_3": [float(v) for v in _df_column(test_df, "num_3")],
            "cat_region": _df_column(test_df, "cat_region"),
            "cat_tier": _df_column(test_df, "cat_tier"),
        }
    )
    drift_df = interop_pandas.evaluate_dataframe_drift(
        prep["train_df"],
        drifted_df,
        num_cols=num_cols,
        cat_cols=cat_cols,
        pandas_module=pd_mod,
    )
    drift_psi = [float(v) for v in _df_column(drift_df, "psi")]
    drift_status = [str(v) for v in _df_column(drift_df, "status")]

    if export_torch and torch_mod is not None:
        parity = session.audit_parity(float_head, [cls_repr[:16]])
        torch_info: Dict[str, Any] = {
            "enabled": True,
            "torch_available": True,
            "torch_used": True,
            "parity_passed": bool(parity["passed"]),
            "max_output_diff": float(parity["max_output_diff"]),
        }
    else:
        torch_info = _torch_skip_report(export_torch, torch_mod is not None)

    return {
        "test_accuracy": float(metrics.accuracy(test_logits, test_ds.y)),
        "final_train_loss": float(history["train_loss"][-1]),
        "final_val_loss": float(history["val_loss"][-1]),
        "history_rows": int(len(hist_df)),
        "temperature": temperature,
        "conformal_qhat": qhat,
        "conformal_coverage": float(conf_eval["empirical_coverage"]),
        "conformal_avg_set_size": float(conf_eval["average_set_size"]),
        "conformal_audit_rows": int(len(conf_df)),
        "predictions_rows": int(len(pred_df)),
        "quantization": {
            "float_bytes": int(_df_column(quant_df, "float_bytes")[0]),
            "quant_bytes": int(_df_column(quant_df, "quant_bytes")[0]),
            "compression_ratio": float(_df_column(quant_df, "compression_ratio")[0]),
            "cosine_similarity": float(_df_column(quant_df, "cosine_similarity")[0]),
            "argmax_agreement": float(_df_column(quant_df, "argmax_agreement")[0]),
        },
        "drift": {
            "num_features_checked": int(len(drift_df)),
            "max_psi": float(max(drift_psi)) if drift_psi else 0.0,
            "mean_psi": float(np.mean(drift_psi)) if drift_psi else 0.0,
            "drift_detected": any(st in ("warning", "drift") for st in drift_status),
        },
        "torch_interop": torch_info,
    }


# ============================================================ 2. Tarefa séries


def _build_panel_dataframe(
    pd_mod: Any, seed: int
) -> Tuple[Any, np.ndarray]:
    """Constrói painel multi-entidade com 3 sensores e 2 canais temporais."""
    rng = np.random.default_rng(seed)
    specs = (
        ("sensor_a", 50.0, 20.0, 0.0),
        ("sensor_b", 25.0, 32.0, 1.1),
        ("sensor_c", 80.0, 15.0, 2.3),
    )
    sensors: List[str] = []
    steps_all: List[int] = []
    carga_all: List[float] = []
    temp_all: List[float] = []
    insample_ref: Optional[np.ndarray] = None

    for idx, (sensor, base_c, base_t, phase) in enumerate(specs):
        t = np.arange(36, dtype=np.int64)
        carga = base_c + 4.5 * np.sin(2.0 * math.pi * t / 12.0 + phase) + 0.18 * t
        temp = base_t + 1.8 * np.cos(2.0 * math.pi * t / 12.0 + phase) + 0.05 * t
        if idx == 0:
            insample_ref = np.column_stack([carga[:24], temp[:24]]).astype(np.float64)
        sensors.extend([sensor] * len(t))
        steps_all.extend(t.tolist())
        carga_all.extend(carga.tolist())
        temp_all.extend(temp.tolist())

    order = rng.permutation(len(steps_all))
    panel_df = pd_mod.DataFrame(
        {
            "sensor": [sensors[int(i)] for i in order],
            "step": [steps_all[int(i)] for i in order],
            "carga": [carga_all[int(i)] for i in order],
            "temp": [temp_all[int(i)] for i in order],
        }
    )
    assert insample_ref is not None
    return panel_df, insample_ref


def _run_timeseries_task(
    session: interop_hub.TriadSession,
    pd_mod: Any,
    torch_mod: Any,
    *,
    epochs: int,
    seed: int,
    export_torch: bool,
) -> Dict[str, Any]:
    """Treina RevIN + DLinear em painel multi-entidade e audita previsões."""
    seq_len, pred_len = 8, 4
    panel_df, insample_ref = _build_panel_dataframe(pd_mod, seed=seed)
    ts_ds = interop_pandas.timeseries_from_dataframe(
        panel_df,
        value_cols=("carga", "temp"),
        seq_len=seq_len,
        pred_len=pred_len,
        stride=1,
        time_col="step",
        entity_col="sensor",
        dtype=np.float64,
    )
    x_all, y_all = ts_ds.tensors[0], ts_ds.tensors[1]
    n_total = x_all.shape[0]
    split = max(1, int(round(n_total * 0.8)))
    train_ts = data.TensorDataset(x_all[:split], y_all[:split])
    x_test, y_test = x_all[split:], y_all[split:]

    revin = timeseries.RevIN(num_features=2)
    dlinear = timeseries.DLinear(
        seq_len=seq_len,
        pred_len=pred_len,
        kernel_size=3,
        channels=2,
        rng=np.random.default_rng(seed),
    )
    opt_ts = optim.Adam(list(revin.parameters()) + list(dlinear.parameters()), lr=0.03)
    ts_loader = data.DataLoader(train_ts, batch_size=16, shuffle=True, seed=seed)

    losses: List[float] = []
    for _ in range(epochs):
        ep_losses: List[float] = []
        for xb, yb in ts_loader:
            t_x = xb if isinstance(xb, mt.Tensor) else mt.Tensor(xb)
            t_y = yb if isinstance(yb, mt.Tensor) else mt.Tensor(yb)
            opt_ts.zero_grad()
            pred = revin(dlinear(revin(t_x, mode="norm")), mode="denorm")
            loss = F.mse_loss(pred, t_y)
            loss.backward()
            opt_ts.step()
            ep_losses.append(float(loss.item()))
        losses.append(float(np.mean(ep_losses)))

    revin.eval()
    dlinear.eval()
    with mt.no_grad():
        x_te_t = mt.Tensor(x_test)
        pred_test = np.asarray(
            revin(dlinear(revin(x_te_t, mode="norm")), mode="denorm").data,
            dtype=np.float64,
        )

    fc_df = interop_domains.forecast_to_dataframe(
        y_test,
        pred_test,
        channel_names=("carga", "temp"),
        pandas_module=pd_mod,
    )
    smape_val = float(timeseries.smape(pred_test, y_test))
    mase_val = float(timeseries.mase(pred_test, y_test, insample_ref, seasonality=1))
    abs_errs = [float(v) for v in _df_column(fc_df, "abs_error")]

    if export_torch and torch_mod is not None:
        parity = session.audit_parity(dlinear, [x_test[:4]])
        torch_info: Dict[str, Any] = {
            "enabled": True,
            "torch_available": True,
            "torch_used": True,
            "parity_passed": bool(parity["passed"]),
            "max_output_diff": float(parity["max_output_diff"]),
        }
    else:
        torch_info = _torch_skip_report(export_torch, torch_mod is not None)

    return {
        "n_windows": int(n_total),
        "train_windows": int(split),
        "test_windows": int(x_test.shape[0]),
        "initial_mse": float(losses[0]),
        "final_mse": float(losses[-1]),
        "smape": smape_val,
        "mase": mase_val,
        "mean_abs_error": float(np.mean(abs_errs)) if abs_errs else 0.0,
        "forecast_rows": int(len(fc_df)),
        "torch_interop": torch_info,
    }


# ============================================================ 3. Tarefa grafos/EGNN


def _run_graph_egnn_task(
    pd_mod: Any,
    torch_mod: Any,
    *,
    epochs: int,
    seed: int,
    export_torch: bool,
) -> Dict[str, Any]:
    """Constrói grafo 3D via DataFrames, treina GCNConv+EGNNLayer e verifica E(3)."""
    rng = np.random.default_rng(seed)
    n_nodes = 12
    node_ids = [f"n{i:02d}" for i in range(n_nodes)]
    labels = [0] * 6 + [1] * 6

    feats = rng.standard_normal((n_nodes, 4)).astype(np.float64)
    feats[:6, 0] += 1.5
    feats[6:, 0] -= 1.5
    coords = rng.standard_normal((n_nodes, 3)).astype(np.float64)
    coords[6:, :] += np.array([[2.5, -1.0, 0.5]], dtype=np.float64)

    nodes_df = pd_mod.DataFrame(
        {
            "node_id": node_ids,
            "f0": feats[:, 0].tolist(),
            "f1": feats[:, 1].tolist(),
            "f2": feats[:, 2].tolist(),
            "f3": feats[:, 3].tolist(),
            "pos_x": coords[:, 0].tolist(),
            "pos_y": coords[:, 1].tolist(),
            "pos_z": coords[:, 2].tolist(),
            "label": labels,
        }
    )

    edge_pairs: List[Tuple[int, int, float]] = []
    for i in range(6):
        edge_pairs.append((i, (i + 1) % 6, 1.0))
        edge_pairs.append((6 + i, 6 + ((i + 1) % 6), 1.0))
    edge_pairs.extend([(0, 6, 0.4), (3, 9, 0.4)])

    edges_df = pd_mod.DataFrame(
        {
            "src": [node_ids[u] for u, _, _ in edge_pairs],
            "dst": [node_ids[v] for _, v, _ in edge_pairs],
            "weight": [w for _, _, w in edge_pairs],
        }
    )

    graph = interop_domains.graph_from_dataframes(
        nodes_df,
        edges_df,
        src_col="src",
        dst_col="dst",
        feature_cols=("f0", "f1", "f2", "f3"),
        coord_cols=("pos_x", "pos_y", "pos_z"),
        label_col="label",
        edge_attr_cols=("weight",),
        node_id_col="node_id",
        undirected=True,
        dtype=np.float64,
    )

    gcn = GCNConv(4, 8, rng=np.random.default_rng(seed))
    egnn = EGNNLayer(
        node_dim=8,
        hidden_dim=12,
        edge_dim=1,
        update_coords=True,
        rng=np.random.default_rng(seed + 1),
    )
    head = nn.Linear(8, 2, rng=np.random.default_rng(seed + 2))
    params = list(gcn.parameters()) + list(egnn.parameters()) + list(head.parameters())
    opt_g = optim.Adam(params, lr=0.03)

    x_t = mt.Tensor(graph["x"])
    coords_np = np.asarray(graph["coords"], dtype=np.float64)
    edge_index = graph["edge_index"]
    edge_attr_t = mt.Tensor(graph["edge_attr"])
    y_nodes = graph["y"]

    last_loss = 0.0
    for _ in range(epochs):
        opt_g.zero_grad()
        h0 = F.silu(gcn(x_t, edge_index))
        h1, _ = egnn(h0, mt.Tensor(coords_np), edge_index, edge_attr=edge_attr_t)
        loss = F.cross_entropy(head(h1), y_nodes)
        loss.backward()
        opt_g.step()
        last_loss = float(loss.item())

    # Verificação exata de equivariância E(3): rotação/reflexão ortogonal Q + translação t
    q_mat, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    t_vec = rng.standard_normal((1, 3)) * 4.0
    coords_rot = coords_np @ q_mat.T + t_vec

    with mt.no_grad():
        h_base = F.silu(gcn(x_t, edge_index))
        h_a, x_a = egnn(h_base, mt.Tensor(coords_np), edge_index, edge_attr=edge_attr_t)
        h_b, x_b = egnn(h_base, mt.Tensor(coords_rot), edge_index, edge_attr=edge_attr_t)
        node_acc = float(metrics.accuracy(head(h_a).data, y_nodes))

    h_inv_err = float(np.max(np.abs(h_a.data - h_b.data)))
    x_eq_err = float(np.max(np.abs(x_b.data - (x_a.data @ q_mat.T + t_vec))))
    e3_err = float(max(h_inv_err, x_eq_err))

    if export_torch and torch_mod is not None:
        th_graph = interop_domains.graph_to_torch_dict(
            graph, device="cpu", torch_module=torch_mod
        )
        torch_info: Dict[str, Any] = {
            "enabled": True,
            "torch_available": True,
            "torch_used": True,
            "exported_keys": sorted(th_graph.keys()),
            "edge_index_shape": [int(d) for d in th_graph["edge_index"].shape],
        }
    else:
        torch_info = _torch_skip_report(export_torch, torch_mod is not None)

    return {
        "n_nodes": int(graph["x"].shape[0]),
        "n_edges": int(graph["edge_index"].shape[1]),
        "final_loss": last_loss,
        "node_accuracy": node_acc,
        "h_invariance_error": h_inv_err,
        "x_equivariance_error": x_eq_err,
        "e3_equivariance_error": e3_err,
        "torch_interop": torch_info,
    }


# ============================================================ 4. Tarefa PINN + BO


def _run_pinn_bayesopt_task(
    pd_mod: Any,
    torch_mod: Any,
    *,
    epochs: int,
    seed: int,
    export_torch: bool,
) -> Dict[str, Any]:
    """Resolve Poisson 1D via PINNSolver, ajusta lr com BayesianOptimizer e audita fita."""
    x_col = pinn.collocation_1d(21, 0.0, 1.0)
    rhs = mt.Tensor(-(math.pi**2) * np.sin(math.pi * x_col.data))
    x_bc = mt.Tensor(np.array([[0.0], [1.0]], dtype=np.float64))
    u_bc = mt.Tensor(np.array([[0.0], [0.0]], dtype=np.float64))

    def _residual(net: pinn.SIREN, xc: mt.Tensor) -> mt.Tensor:
        return net.laplacian(xc) - rhs

    n_trials = max(4, min(6, epochs + 1))
    bo_steps = max(12, epochs * 4)

    def _objective(params: Dict[str, Any]) -> float:
        cand = pinn.PINNNet(
            in_features=1,
            hidden_features=12,
            hidden_layers=2,
            out_features=1,
            rng=np.random.default_rng(seed),
        )
        cand_opt = optim.Adam(cand.parameters(), lr=float(params["lr"]))
        cand_solver = pinn.PINNSolver(cand, cand_opt, bc_weight=15.0)
        hist = cand_solver.solve(_residual, x_col, x_bc, u_bc, steps=bo_steps)
        return float(hist[-1])

    bo = bayes_opt.BayesianOptimizer(
        {"lr": ("log", 5e-3, 5e-2)},
        mode="min",
        acquisition="ei",
        n_initial=2,
        n_candidates=64,
        seed=seed,
    )
    bo_res = bo.optimize(_objective, n_trials=n_trials)
    bo_df = interop_domains.bayes_opt_to_dataframe(bo, mode="min", pandas_module=pd_mod)
    best_lr = float(bo_res["best_params"]["lr"])

    final_net = pinn.PINNNet(
        in_features=1,
        hidden_features=16,
        hidden_layers=2,
        out_features=1,
        rng=np.random.default_rng(seed),
    )
    final_opt = optim.Adam(final_net.parameters(), lr=best_lr)
    solver = pinn.PINNSolver(final_net, final_opt, bc_weight=20.0)
    final_steps = max(25, epochs * 10)
    pinn_hist = solver.solve(_residual, x_col, x_bc, u_bc, steps=final_steps)

    pinn_df = interop_domains.pinn_solution_to_dataframe(
        final_net,
        x_col,
        exact_fn=lambda x: np.sin(math.pi * x),
        coord_names=("x",),
        pandas_module=pd_mod,
    )
    abs_errors = [float(v) for v in _df_column(pinn_df, "abs_error")]

    # Exportação da fita de autograd do resíduo diferencial (forward_jet + laplaciano)
    probe_res = _residual(final_net, x_col)
    probe_loss = (probe_res * probe_res).mean()
    tape_df = interop_domains.autograd_tape_to_dataframe(probe_loss, pandas_module=pd_mod)
    unique_ops = sorted({str(op) for op in _df_column(tape_df, "op")})

    if export_torch and torch_mod is not None:
        jet_report = interop_domains.verify_pinn_jet_vs_torch_autograd(
            final_net, x_col, torch_module=torch_mod
        )
        torch_info: Dict[str, Any] = {
            "enabled": True,
            "torch_available": True,
            "torch_used": True,
            "passed": bool(jet_report["passed"]),
            "max_u_diff": float(jet_report["max_u_diff"]),
            "max_du_diff": float(jet_report["max_du_diff"]),
            "max_d2u_diff": float(jet_report["max_d2u_diff"]),
        }
    else:
        torch_info = _torch_skip_report(export_torch, torch_mod is not None)

    return {
        "best_lr": best_lr,
        "bo_best_score": float(bo_res["best_score"]),
        "bo_trials": int(len(bo_df)),
        "initial_loss": float(pinn_hist[0]),
        "final_loss": float(pinn_hist[-1]),
        "mean_abs_error": float(np.mean(abs_errors)) if abs_errors else 0.0,
        "max_abs_error": float(max(abs_errors)) if abs_errors else 0.0,
        "pinn_rows": int(len(pinn_df)),
        "autograd_tape_nodes": int(len(tape_df)),
        "autograd_unique_ops": len(unique_ops),
        "torch_interop": torch_info,
    }


# ============================================================ 5. Tarefa DPO + PPO


class _TinyTokenLM(nn.Module):
    """Modelo de linguagem compacto por caractere para demonstração rápida de DPO."""

    def __init__(self, vocab_size: int, d_model: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0, rng=rng)
        self.proj = nn.Linear(d_model, d_model, rng=rng)
        self.head = nn.Linear(d_model, vocab_size, rng=rng)

    def forward(self, token_ids: np.ndarray) -> mt.Tensor:
        """Retorna logits ``(B, T, V)`` para sequências de tokens inteiros."""
        return self.head(self.proj(self.emb(token_ids)).tanh())


def _run_alignment_rl_task(
    pd_mod: Any,
    torch_mod: Any,
    *,
    epochs: int,
    seed: int,
    export_torch: bool,
) -> Dict[str, Any]:
    """Executa alinhamento DPO em preferências e PPO no ambiente CartPole."""
    pref_rows = {
        "prompt": [
            "soma dois mais dois: ",
            "capital do brasil: ",
            "cor do ceu claro: ",
            "agua a zero grau: ",
            "planeta vermelho: ",
            "metal condutor: ",
        ],
        "chosen": [
            "quatro exato",
            "brasilia df",
            "azul limpo",
            "solido gelo",
            "marte seco",
            "cobre puro",
        ],
        "rejected": [
            "noventa erro",
            "lua distante",
            "pedra cinza",
            "vapor quente",
            "nuvem fria",
            "papel seco",
        ],
    }
    pref_df = pd_mod.DataFrame(pref_rows)
    corpus = "".join(pref_rows["prompt"] + pref_rows["chosen"] + pref_rows["rejected"])
    tokenizer = CharTokenizer(["\0"] + sorted(set(corpus)))

    batches = interop_domains.preference_dataframe_to_batches(
        pref_df,
        chosen_col="chosen",
        rejected_col="rejected",
        prompt_col="prompt",
        tokenizer=tokenizer,
        max_len=40,
        pad_id=0,
    )
    c_in, c_lbl, c_msk = (
        batches["chosen_ids"][:, :-1],
        batches["chosen_ids"][:, 1:],
        batches["chosen_mask"][:, 1:],
    )
    r_in, r_lbl, r_msk = (
        batches["rejected_ids"][:, :-1],
        batches["rejected_ids"][:, 1:],
        batches["rejected_mask"][:, 1:],
    )

    policy = _TinyTokenLM(tokenizer.vocab_size, d_model=16, rng=np.random.default_rng(seed))
    ref_policy = _TinyTokenLM(
        tokenizer.vocab_size, d_model=16, rng=np.random.default_rng(seed)
    )
    ref_policy.load_state_dict(policy.state_dict())

    with mt.no_grad():
        ref_c = alignment.sequence_log_probs(ref_policy(c_in), c_lbl, c_msk)
        ref_r = alignment.sequence_log_probs(ref_policy(r_in), r_lbl, r_msk)

    opt_dpo = optim.Adam(policy.parameters(), lr=0.05)
    dpo_losses: List[float] = []
    chosen_rew = mt.zeros((len(pref_rows["prompt"]),))
    rejected_rew = mt.zeros((len(pref_rows["prompt"]),))
    for _ in range(epochs):
        opt_dpo.zero_grad()
        pi_c = alignment.sequence_log_probs(policy(c_in), c_lbl, c_msk)
        pi_r = alignment.sequence_log_probs(policy(r_in), r_lbl, r_msk)
        loss, chosen_rew, rejected_rew = alignment.dpo_loss(
            pi_c, pi_r, ref_c, ref_r, beta=0.2
        )
        loss.backward()
        opt_dpo.step()
        dpo_losses.append(float(loss.item()))

    audit_df = interop_domains.alignment_audit_to_dataframe(
        chosen_rew,
        rejected_rew,
        prompts=pref_rows["prompt"],
        pandas_module=pd_mod,
    )
    margins = [float(v) for v in _df_column(audit_df, "margin")]
    pref_ok = [bool(v) for v in _df_column(audit_df, "preferred_correct")]
    win_probs = [float(v) for v in _df_column(audit_df, "win_probability")]

    # Aprendizado por reforço: PPO no ambiente CartPole + auditoria de rollout
    env = CartPole(max_steps=100)
    agent = PPO(
        obs_dim=4,
        n_actions=2,
        hidden=16,
        lr=3e-3,
        update_epochs=2,
        minibatch_size=16,
        rng=np.random.default_rng(seed),
    )
    train_returns = agent.train(env, iterations=max(2, epochs), rollout_steps=32)

    obs, _ = env.reset(seed=seed + 500)
    obs_buf: List[np.ndarray] = []
    act_buf: List[int] = []
    lp_buf: List[float] = []
    rew_buf: List[float] = []
    val_buf: List[float] = []
    done_buf: List[bool] = []
    for _ in range(32):
        action, lp, val = agent.act(obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)
        obs_buf.append(np.asarray(obs, dtype=np.float64))
        act_buf.append(int(action))
        lp_buf.append(float(lp))
        rew_buf.append(float(reward))
        val_buf.append(float(val))
        done_buf.append(done)
        if done:
            obs, _ = env.reset()
        else:
            obs = next_obs

    with mt.no_grad():
        last_val = float(
            agent.critic(
                mt.Tensor(np.asarray(obs, dtype=np.float64).reshape(1, -1))
            ).data.ravel()[0]
        )
    adv, ret = compute_gae(
        np.asarray(rew_buf, dtype=np.float64),
        np.asarray(val_buf, dtype=np.float64),
        np.asarray(done_buf, dtype=np.float64),
        np.array(last_val, dtype=np.float64),
        gamma=agent.gamma,
        lam=agent.gae_lambda,
    )
    rollout_df = interop_domains.rl_rollout_to_dataframe(
        np.asarray(obs_buf, dtype=np.float64),
        np.asarray(act_buf, dtype=np.int64),
        np.asarray(rew_buf, dtype=np.float64),
        np.asarray(done_buf, dtype=bool),
        values=np.asarray(val_buf, dtype=np.float64),
        log_probs=np.asarray(lp_buf, dtype=np.float64),
        advantages=adv,
        returns=ret,
        pandas_module=pd_mod,
    )

    if export_torch and torch_mod is not None:
        th_policy = interop_hub.export_rl_policy_to_torch(
            agent, device="cpu", torch_module=torch_mod
        )
        sample_obs = np.asarray(obs_buf[:4], dtype=np.float64)
        with mt.no_grad():
            mt_logits = np.asarray(agent.actor(mt.Tensor(sample_obs)).data, dtype=np.float64)
        th_in = interop_torch.to_torch_tensor(
            sample_obs, device="cpu", requires_grad=False, torch_module=torch_mod
        )
        with torch_mod.no_grad():
            th_logits = np.asarray(
                th_policy(th_in).detach().cpu().numpy(), dtype=np.float64
            )
        max_diff = float(np.max(np.abs(mt_logits - th_logits)))
        torch_info: Dict[str, Any] = {
            "enabled": True,
            "torch_available": True,
            "torch_used": True,
            "policy_module": type(th_policy).__name__,
            "max_logit_diff": max_diff,
            "parity_passed": bool(max_diff < 1e-5),
        }
    else:
        torch_info = _torch_skip_report(export_torch, torch_mod is not None)

    return {
        "dpo_loss_initial": float(dpo_losses[0]),
        "dpo_loss_final": float(dpo_losses[-1]),
        "alignment_mean_margin": float(np.mean(margins)) if margins else 0.0,
        "alignment_win_rate": float(np.mean(pref_ok)) if pref_ok else 0.0,
        "alignment_mean_win_prob": float(np.mean(win_probs)) if win_probs else 0.0,
        "alignment_rows": int(len(audit_df)),
        "rl_episodes_trained": int(len(train_returns)),
        "rl_mean_return": float(np.mean(train_returns)),
        "rollout_steps": int(len(rollout_df)),
        "rollout_total_reward": float(np.sum(rew_buf)),
        "torch_interop": torch_info,
    }


# ============================================================ orquestrador run()


def _collect_highlights(task_results: Mapping[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compila indicadores-chave de cada domínio executado em um dicionário plano."""
    highlights: Dict[str, Any] = {}
    if "tabular" in task_results:
        tab = task_results["tabular"]
        highlights["tabular_test_accuracy"] = tab["test_accuracy"]
        highlights["tabular_conformal_coverage"] = tab["conformal_coverage"]
        highlights["tabular_compression_ratio"] = tab["quantization"]["compression_ratio"]
    if "timeseries" in task_results:
        ts = task_results["timeseries"]
        highlights["timeseries_smape"] = ts["smape"]
        highlights["timeseries_mase"] = ts["mase"]
    if "graph_egnn" in task_results:
        gr = task_results["graph_egnn"]
        highlights["graph_e3_equivariance_error"] = gr["e3_equivariance_error"]
        highlights["graph_node_accuracy"] = gr["node_accuracy"]
    if "pinn_bayesopt" in task_results:
        pb = task_results["pinn_bayesopt"]
        highlights["pinn_final_loss"] = pb["final_loss"]
        highlights["pinn_max_abs_error"] = pb["max_abs_error"]
        highlights["pinn_best_lr"] = pb["best_lr"]
    if "alignment_rl" in task_results:
        ar = task_results["alignment_rl"]
        highlights["alignment_dpo_loss_final"] = ar["dpo_loss_final"]
        highlights["alignment_win_rate"] = ar["alignment_win_rate"]
        highlights["rl_mean_return"] = ar["rl_mean_return"]
    return highlights


def run(
    *,
    epochs: int = 8,
    seed: int = 42,
    output: Path | str = ROOT / "runs",
    tasks: Sequence[str] = VALID_TASKS,
    export_torch: bool = False,
) -> dict:
    """Executa a bancada multi-domínio da tríade e grava artefatos SHA-256."""
    selected_tasks = _validate_run_params(
        epochs=epochs,
        seed=seed,
        tasks=tasks,
        export_torch=export_torch,
    )
    seed_everything(seed)

    pd_mod, pandas_used = _load_pandas_backend()
    torch_mod = _import_optional("torch")
    session = interop_hub.TriadSession(
        "triad-multidomain-workbench",
        dtype=np.float64,
        device="cpu",
        seed=seed,
        pandas_module=pd_mod,
        torch_module=torch_mod,
    )

    task_results: Dict[str, Dict[str, Any]] = {}
    for task_name in selected_tasks:
        if task_name == "tabular":
            task_results["tabular"] = _run_tabular_task(
                session,
                pd_mod,
                torch_mod,
                epochs=epochs,
                seed=seed,
                export_torch=export_torch,
            )
        elif task_name == "timeseries":
            task_results["timeseries"] = _run_timeseries_task(
                session,
                pd_mod,
                torch_mod,
                epochs=epochs,
                seed=seed + 10,
                export_torch=export_torch,
            )
        elif task_name == "graph_egnn":
            task_results["graph_egnn"] = _run_graph_egnn_task(
                pd_mod,
                torch_mod,
                epochs=epochs,
                seed=seed + 20,
                export_torch=export_torch,
            )
        elif task_name == "pinn_bayesopt":
            task_results["pinn_bayesopt"] = _run_pinn_bayesopt_task(
                pd_mod,
                torch_mod,
                epochs=epochs,
                seed=seed + 30,
                export_torch=export_torch,
            )
        elif task_name == "alignment_rl":
            task_results["alignment_rl"] = _run_alignment_rl_task(
                pd_mod,
                torch_mod,
                epochs=epochs,
                seed=seed + 40,
                export_torch=export_torch,
            )

    any_torch_used = any(
        bool(res.get("torch_interop", {}).get("torch_used", False))
        for res in task_results.values()
    )

    capabilities_payload = _sanitize_json(
        {
            **session.capabilities(),
            "pandas_used": pandas_used,
            "torch_used": any_torch_used,
            "export_torch_requested": export_torch,
        }
    )
    summary_df = session.summary_dataframe()
    highlights = _collect_highlights(task_results)
    summary_payload = _sanitize_json(
        {
            "session": session.name,
            "tasks_executed": list(selected_tasks),
            "n_tasks": len(selected_tasks),
            "pandas_used": pandas_used,
            "torch_used": any_torch_used,
            "session_events": int(len(summary_df)),
            "session_columns": [str(c) for c in summary_df.columns],
            "events": session.events,
            "highlights": highlights,
        }
    )
    metrics_payload = _sanitize_json(
        {
            "epochs": epochs,
            "seed": seed,
            "tasks": list(selected_tasks),
            "pandas_used": pandas_used,
            "torch_used": any_torch_used,
            "export_torch": export_torch,
            "tasks_metrics": task_results,
        }
    )

    config = {
        "task": "triad_multidomain_workbench",
        "epochs": epochs,
        "seed": seed,
        "tasks": list(selected_tasks),
        "export_torch": export_torch,
        "pandas_used": pandas_used,
        "torch_used": any_torch_used,
    }

    with ExperimentRun(output, "triad-multidomain-workbench", config, seed=seed) as experiment:
        experiment.write_json("capabilities.json", capabilities_payload)
        experiment.record_artifact("capabilities.json")

        experiment.write_json("metrics.json", metrics_payload)
        experiment.record_artifact("metrics.json")

        experiment.write_json("summary.json", summary_payload)
        experiment.record_artifact("summary.json")

        return {
            "run_dir": str(experiment.path),
            "epochs": epochs,
            "seed": seed,
            "tasks": list(selected_tasks),
            "pandas_used": pandas_used,
            "torch_used": any_torch_used,
            "capabilities": capabilities_payload,
            "tasks_metrics": metrics_payload["tasks_metrics"],
            "summary": summary_payload,
        }


def _parse_cli_tasks(raw_tasks: Sequence[str]) -> Tuple[str, ...]:
    """Aceita tarefas separadas por espaço ou vírgula na linha de comando."""
    parsed: List[str] = []
    for token in raw_tasks:
        for piece in token.split(","):
            cleaned = piece.strip()
            if cleaned:
                parsed.append(cleaned)
    return tuple(parsed)


def main(argv: Optional[List[str]] = None) -> int:
    """Ponto de entrada de linha de comando da bancada multi-domínio da tríade."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8, help="Número de épocas por domínio")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória")
    parser.add_argument("--output", type=Path, default=ROOT / "runs", help="Diretório de saída")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(VALID_TASKS),
        help=f"Subconjunto de tarefas ({', '.join(VALID_TASKS)})",
    )
    parser.add_argument(
        "--export-torch",
        action="store_true",
        help="Ativa exportações e auditorias de paridade no PyTorch quando instalado",
    )
    args = parser.parse_args(argv)
    result = run(
        epochs=args.epochs,
        seed=args.seed,
        output=args.output,
        tasks=_parse_cli_tasks(args.tasks),
        export_torch=bool(args.export_torch),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
