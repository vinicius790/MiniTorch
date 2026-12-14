"""Testes dos novos projetos de referência: grafo (GCN) e detecção de anomalias (Autoencoder)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    source = ROOT / "projects" / name / "train.py"
    spec = importlib.util.spec_from_file_location(f"project_{name}", source)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_manifest(run_dir: str) -> None:
    path = Path(run_dir)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["artifacts"]
    for art in manifest["artifacts"]:
        f = path / art["path"]
        assert f.is_file()
        assert f.stat().st_size == art["size_bytes"]
        assert hashlib.sha256(f.read_bytes()).hexdigest() == art["sha256"]


def test_graph_node_classification_project(tmp_path):
    mod = _load("graph_node_classification")
    res = mod.run(epochs=40, seed=7, output=tmp_path)
    assert res["test_accuracy"] > 0.80
    assert res["beats_mlp_baseline"]
    _check_manifest(res["run_dir"])


def test_anomaly_autoencoder_project(tmp_path):
    mod = _load("anomaly_autoencoder")
    res = mod.run(epochs=15, seed=11, output=tmp_path)
    assert res["roc_auc"] > 0.85
    _check_manifest(res["run_dir"])


@pytest.mark.parametrize("project", ["graph_node_classification", "anomaly_autoencoder"])
def test_new_projects_cli_help(project):
    script = ROOT / "projects" / project / "train.py"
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
    ("project", "kwargs"),
    [
        ("graph_node_classification", {"epochs": True}),
        ("graph_node_classification", {"hidden_dim": 2}),
        ("anomaly_autoencoder", {"seed": -1}),
        ("anomaly_autoencoder", {"quantile": 1.2}),
    ],
)
def test_new_projects_reject_invalid_params(project, kwargs, tmp_path):
    mod = _load(project)
    with pytest.raises(ValueError):
        mod.run(output=tmp_path, **kwargs)
