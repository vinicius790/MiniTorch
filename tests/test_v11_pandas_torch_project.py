"""Testes do projeto tabular Pandas/PyTorch e do harness ``benchmarks/compare_pytorch.py``."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, relative_path: str) -> Any:
    source = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, source)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_manifest(run_dir: str) -> dict:
    path = Path(run_dir)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["artifacts"]
    paths = {art["path"] for art in manifest["artifacts"]}
    assert {"model.npz", "metrics.json", "drift_report.json"}.issubset(paths)
    for art in manifest["artifacts"]:
        target = path / art["path"]
        assert target.is_file()
        assert target.stat().st_size == art["size_bytes"]
        assert hashlib.sha256(target.read_bytes()).hexdigest() == art["sha256"]
    return manifest


def test_pandas_torch_tabular_pipeline_run(tmp_path):
    mod = _load_module(
        "project_pandas_torch_tabular",
        "projects/pandas_torch_tabular_pipeline/train.py",
    )
    res = mod.run(epochs=6, seed=7, output=tmp_path)
    assert 0.50 <= res["test_accuracy"] <= 1.0
    assert 0.50 <= res["conformal_coverage"] <= 1.0
    assert res["conformal_avg_set_size"] >= 1.0
    assert res["temperature"] > 0.0
    assert res["drift_summary"]["num_features_checked"] >= 4
    assert res["drift_summary"]["max_psi"] > 0.0
    assert not res["gradient_flow"]["has_non_finite"]
    assert isinstance(res["pandas_used"], bool)
    assert res["torch_used"] is False
    _check_manifest(res["run_dir"])


def test_pandas_torch_tabular_pipeline_export_torch_flag(tmp_path):
    mod = _load_module(
        "project_pandas_torch_tabular_export",
        "projects/pandas_torch_tabular_pipeline/train.py",
    )
    res = mod.run(epochs=3, seed=11, output=tmp_path, export_torch=True)
    manifest = _check_manifest(res["run_dir"])
    artifact_paths = {art["path"] for art in manifest["artifacts"]}
    if importlib.util.find_spec("torch") is not None:
        assert res["torch_used"] is True
        assert "model.pt" in artifact_paths
        assert res["torch_export"]["parity"]["passed"] is True
    else:
        assert res["torch_used"] is False
        assert "model.pt" not in artifact_paths


def test_pandas_torch_tabular_pipeline_cli_help():
    script = ROOT / "projects" / "pandas_torch_tabular_pipeline" / "train.py"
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
    assert "usage:" in completed.stdout.lower()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": True},
        {"epochs": 0},
        {"epochs": 2.5},
        {"seed": -1},
        {"alpha": 1.5},
        {"alpha": 0.0},
        {"learning_rate": 0},
        {"learning_rate": float("nan")},
    ],
)
def test_pandas_torch_tabular_pipeline_rejects_invalid_params(kwargs, tmp_path):
    mod = _load_module(
        "project_pandas_torch_tabular_invalid",
        "projects/pandas_torch_tabular_pipeline/train.py",
    )
    with pytest.raises(ValueError):
        mod.run(output=tmp_path, **kwargs)


def test_compare_pytorch_cli_help():
    script = ROOT / "benchmarks" / "compare_pytorch.py"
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
    assert "usage:" in completed.stdout.lower()


def test_compare_pytorch_run_benchmarks_smoke(tmp_path):
    mod = _load_module("benchmark_compare_pytorch", "benchmarks/compare_pytorch.py")
    report = mod.run_benchmarks(models=("mlp",), batch=4, repeats=1)
    assert report["batch"] == 4
    assert report["repeats"] == 1
    assert len(report["results"]) == 1
    row = report["results"][0]
    assert row["model"] == "mlp"
    assert row["minitorch_ms"] > 0.0
    assert row["samples_per_s"] > 0.0
    if report["torch_used"]:
        assert row["torch_ms"] > 0.0
        assert row["ratio_mt_over_torch"] > 0.0
        assert row["parity_passed"] is True
    else:
        assert row["torch_ms"] is None
        assert row["ratio_mt_over_torch"] is None

    csv_out = tmp_path / "bench.csv"
    mod.export_results_csv(report["results"], csv_out)
    assert csv_out.is_file() and "mlp" in csv_out.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch": 0},
        {"repeats": True},
        {"dtype": "int8"},
        {"models": ("desconhecido",)},
    ],
)
def test_compare_pytorch_rejects_invalid_params(kwargs):
    mod = _load_module("benchmark_compare_pytorch_invalid", "benchmarks/compare_pytorch.py")
    with pytest.raises(ValueError):
        mod.run_benchmarks(**kwargs)
