"""Testes da bancada multi-domínio da tríade NumPy + Pandas + PyTorch."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKBENCH_REL = "projects/triad_multidomain_workbench/train.py"


def _load_workbench(name: str = "project_triad_multidomain_workbench") -> Any:
    """Carrega o módulo ``train.py`` da bancada a partir do caminho no repositório."""
    source = ROOT / WORKBENCH_REL
    spec = importlib.util.spec_from_file_location(name, source)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_all_floats_finite(payload: Any, path: str = "root") -> None:
    """Verifica recursivamente que todo valor ``float`` em ``payload`` é finito."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            _assert_all_floats_finite(value, f"{path}.{key}")
    elif isinstance(payload, (list, tuple)):
        for idx, value in enumerate(payload):
            _assert_all_floats_finite(value, f"{path}[{idx}]")
    elif isinstance(payload, float):
        assert math.isfinite(payload), f"métrica não finita em {path}: {payload!r}"


def _check_manifest(run_dir: str) -> dict:
    """Valida ``manifest.json`` com status ``completed`` e integridade SHA-256/tamanho."""
    path = Path(run_dir)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["artifacts"]
    recorded = {art["path"] for art in manifest["artifacts"]}
    assert {"capabilities.json", "metrics.json", "summary.json"}.issubset(recorded)
    for art in manifest["artifacts"]:
        target = path / art["path"]
        assert target.is_file()
        assert target.stat().st_size == art["size_bytes"]
        assert hashlib.sha256(target.read_bytes()).hexdigest() == art["sha256"]
    return manifest


def test_triad_workbench_smoke_all_five_tasks(tmp_path):
    """Executa os 5 domínios, valida métricas finitas, equivariância E(3) e SHA-256."""
    mod = _load_workbench("project_triad_workbench_smoke")
    res = mod.run(epochs=3, seed=7, output=tmp_path)

    assert res["tasks"] == [
        "tabular",
        "timeseries",
        "graph_egnn",
        "pinn_bayesopt",
        "alignment_rl",
    ]
    assert isinstance(res["pandas_used"], bool)
    assert res["torch_used"] is False
    _assert_all_floats_finite(res["tasks_metrics"])

    tab = res["tasks_metrics"]["tabular"]
    assert 0.0 <= tab["test_accuracy"] <= 1.0
    assert tab["temperature"] > 0.0
    assert 0.0 <= tab["conformal_coverage"] <= 1.0
    assert tab["conformal_avg_set_size"] >= 1.0
    assert tab["quantization"]["compression_ratio"] > 1.0
    assert tab["drift"]["num_features_checked"] >= 4
    assert tab["drift"]["max_psi"] >= 0.0

    ts = res["tasks_metrics"]["timeseries"]
    assert ts["n_windows"] > 0
    assert ts["forecast_rows"] > 0
    assert ts["smape"] >= 0.0
    assert ts["mase"] >= 0.0

    graph = res["tasks_metrics"]["graph_egnn"]
    assert graph["n_nodes"] == 12
    assert graph["n_edges"] > 0
    assert graph["h_invariance_error"] < 1e-8
    assert graph["x_equivariance_error"] < 1e-8
    assert graph["e3_equivariance_error"] < 1e-8

    pinn_bo = res["tasks_metrics"]["pinn_bayesopt"]
    assert pinn_bo["best_lr"] > 0.0
    assert pinn_bo["bo_trials"] >= 4
    assert pinn_bo["pinn_rows"] == 21
    assert pinn_bo["autograd_tape_nodes"] > 0

    align_rl = res["tasks_metrics"]["alignment_rl"]
    assert align_rl["alignment_rows"] == 6
    assert align_rl["rollout_steps"] == 32
    assert align_rl["rl_episodes_trained"] >= 1

    assert res["summary"]["n_tasks"] == 5
    assert res["summary"]["session_events"] >= 2
    _check_manifest(res["run_dir"])


def test_triad_workbench_subset_and_export_torch_flag(tmp_path):
    """Valida execução parcial de tarefas e comportamento seguro de ``export_torch=True``."""
    mod = _load_workbench("project_triad_workbench_subset")
    res = mod.run(
        epochs=2,
        seed=11,
        output=tmp_path,
        tasks=("graph_egnn", "pinn_bayesopt", "alignment_rl"),
        export_torch=True,
    )
    assert res["tasks"] == ["graph_egnn", "pinn_bayesopt", "alignment_rl"]
    assert set(res["tasks_metrics"].keys()) == {"graph_egnn", "pinn_bayesopt", "alignment_rl"}
    assert res["tasks_metrics"]["graph_egnn"]["e3_equivariance_error"] < 1e-8

    if importlib.util.find_spec("torch") is not None:
        assert res["torch_used"] is True
        assert res["tasks_metrics"]["pinn_bayesopt"]["torch_interop"]["passed"] is True
        assert res["tasks_metrics"]["alignment_rl"]["torch_interop"]["parity_passed"] is True
    else:
        assert res["torch_used"] is False

    _check_manifest(res["run_dir"])


def test_triad_workbench_cli_help():
    """Verifica que a CLI da bancada responde corretamente a ``--help`` em subprocesso."""
    script = ROOT / WORKBENCH_REL
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    stdout_low = completed.stdout.lower()
    assert "usage:" in stdout_low
    for flag in ("--epochs", "--seed", "--output", "--tasks", "--export-torch"):
        assert flag in completed.stdout


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": True},
        {"epochs": 0},
        {"epochs": 2.5},
        {"seed": -1},
        {"seed": False},
        {"seed": 1.5},
        {"tasks": ("invalida",)},
        {"tasks": ()},
        {"tasks": "tabular"},
        {"export_torch": "sim"},
    ],
)
def test_triad_workbench_rejects_invalid_params(kwargs, tmp_path):
    """Rejeita parâmetros inválidos com ``ValueError`` antes de executar tarefas."""
    mod = _load_workbench("project_triad_workbench_invalid")
    with pytest.raises(ValueError):
        mod.run(output=tmp_path, **kwargs)
