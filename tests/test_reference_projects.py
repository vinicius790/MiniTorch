"""Smoke tests dos projetos de referência completos (cada execução é isolada)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_project(name: str):
    source = ROOT / "projects" / name / "train.py"
    spec = importlib.util.spec_from_file_location(f"project_{name}", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_completed_run(run_dir: str) -> dict:
    path = Path(run_dir)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["artifacts"]
    for artifact in manifest["artifacts"]:
        file = path / artifact["path"]
        assert file.is_file()
        assert file.stat().st_size == artifact["size_bytes"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == artifact["sha256"]
    return manifest


def test_tabular_classification_reference_project(tmp_path):
    module = _load_project("tabular_classification")
    result = module.run(epochs=4, seed=5, output=tmp_path)
    assert 0 <= result["test_accuracy"] <= 1
    assert len(result["confusion_matrix"]) == 2
    _assert_completed_run(result["run_dir"])


def test_image_classification_reference_project(tmp_path):
    module = _load_project("image_classification")
    result = module.run(epochs=3, seed=6, output=tmp_path)
    assert 0 <= result["test_accuracy"] <= 1
    assert len(result["confusion_matrix"]) == 3
    _assert_completed_run(result["run_dir"])


def test_time_series_reference_project_beats_naive_baseline(tmp_path):
    module = _load_project("time_series_forecasting")
    result = module.run(epochs=4, seed=11, output=tmp_path)
    assert result["beats_naive_baseline"]
    assert result["test_mse"] < result["naive_last_value_mse"]
    _assert_completed_run(result["run_dir"])


def test_character_language_model_reference_project(tmp_path):
    module = _load_project("char_language_model")
    result = module.run(steps=5, seed=17, output=tmp_path, block_size=12)
    assert result["parameters"] > 0
    assert len(result["sample"]) > 0
    _assert_completed_run(result["run_dir"])


def test_q_learning_reference_project(tmp_path):
    module = _load_project("reinforcement_learning_gridworld")
    result = module.run(episodes=60, seed=31, output=tmp_path)
    assert np.isfinite(result["mean_eval_return"])
    assert len(result["policy"].splitlines()) == 5
    _assert_completed_run(result["run_dir"])


def test_tabular_numeric_csv_parser_accepts_header_and_rejects_missing_values(tmp_path):
    module = _load_project("tabular_classification")
    good = tmp_path / "numeric.csv"
    good.write_text(
        "feature_a,feature_b,label\n0.1,0.2,0\n0.3,0.4,1\n0.2,0.6,0\n", encoding="utf-8"
    )
    X, y = module.load_numeric_csv(good)
    assert X.shape == (3, 2)
    assert y.tolist() == [0, 1, 0]
    bad = tmp_path / "missing.csv"
    bad.write_text("a,b,label\n1,,0\n2,3,1\n3,4,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="numéricos"):
        module.load_numeric_csv(bad)


@pytest.mark.parametrize(
    "project",
    [
        "tabular_classification",
        "image_classification",
        "time_series_forecasting",
        "char_language_model",
        "reinforcement_learning_gridworld",
    ],
)
def test_reference_project_cli_help(project):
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
        ("tabular_classification", {"epochs": True}),
        ("image_classification", {"epochs": 1.5}),
        ("time_series_forecasting", {"seed": -1}),
        ("char_language_model", {"steps": True}),
        ("reinforcement_learning_gridworld", {"episodes": 0}),
    ],
)
def test_reference_project_rejects_invalid_run_parameters(project, kwargs, tmp_path):
    module = _load_project(project)
    with pytest.raises(ValueError):
        module.run(output=tmp_path, **kwargs)
