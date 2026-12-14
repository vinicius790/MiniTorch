import json
import random

import numpy as np
import pytest

import minitorch as mt
from minitorch import nn
from minitorch.experiment import ExperimentRun
from minitorch.reproducibility import (
    capture_rng_state,
    environment_report,
    reproducibility_context,
    restore_rng_state,
    seed_everything,
)


def _model():
    return nn.Sequential(nn.Dropout(0.25, rng=np.random.default_rng(999)), nn.Linear(3, 2))


def test_seed_everything_covers_python_numpy_minitorch_and_module_rngs():
    model = _model()
    seed_everything(1234, model)
    observed_a = (
        random.random(),
        np.random.random(),
        mt.get_rng().random(),
        model[0].rng.random(),
    )
    seed_everything(1234, model)
    observed_b = (
        random.random(),
        np.random.random(),
        mt.get_rng().random(),
        model[0].rng.random(),
    )
    assert observed_a == observed_b


def test_capture_restore_replays_all_rng_streams():
    model = _model()
    seed_everything(55, model)
    state = capture_rng_state(model)
    expected = (
        random.random(),
        np.random.random(),
        mt.get_rng().random(),
        model[0].rng.random(),
    )
    seed_everything(987, model)
    restore_rng_state(state, model)
    actual = (
        random.random(),
        np.random.random(),
        mt.get_rng().random(),
        model[0].rng.random(),
    )
    assert actual == expected


def test_rng_restore_is_atomic_on_invalid_state():
    model = _model()
    seed_everything(13, model)
    before = capture_rng_state(model)
    bad = capture_rng_state(model)
    bad["numpy_legacy"]["keys"] = [1, 2, 3]
    with pytest.raises(ValueError, match="NumPy legado"):
        restore_rng_state(bad, model)
    after = capture_rng_state(model)
    assert before == after


def test_reproducibility_context_restores_outer_rngs():
    seed_everything(21)
    before = capture_rng_state()
    with reproducibility_context(42):
        first = (random.random(), np.random.random(), mt.get_rng().random())
    after = capture_rng_state()
    assert before == after
    with reproducibility_context(42):
        second = (random.random(), np.random.random(), mt.get_rng().random())
    assert first == second


def test_experiment_run_writes_manifest_and_artifact_hash(tmp_path):
    with ExperimentRun(tmp_path / "runs", "classificação / moons", {"lr": 0.01}, seed=7) as run:
        metrics = run.write_json("reports/metrics.json", {"accuracy": 0.95, "epochs": 12})
        artifact = run.record_artifact("reports/metrics.json")
        assert metrics.is_file()
        assert len(artifact["sha256"]) == 64
        assert artifact["size_bytes"] == metrics.stat().st_size
    manifest = json.loads((run.path / "manifest.json").read_text(encoding="utf-8"))
    config = json.loads((run.path / "config.json").read_text(encoding="utf-8"))
    environment = json.loads((run.path / "environment.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["artifacts"][0]["path"] == "reports/metrics.json"
    assert config == {"lr": 0.01}
    assert environment["numpy"] == np.__version__


def test_experiment_run_records_failed_context(tmp_path):
    with pytest.raises(RuntimeError, match="example failure"):
        with ExperimentRun(tmp_path, "failed", {}) as run:
            raise RuntimeError("example failure")
    manifest = json.loads((run.path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["details"]["error_type"] == "RuntimeError"


@pytest.mark.parametrize("bad_path", ["../escape.txt", "/tmp/escape.txt", ""])
def test_experiment_run_rejects_paths_outside_run_directory(tmp_path, bad_path):
    run = ExperimentRun(tmp_path, "safe", {})
    with pytest.raises(ValueError):
        run.path_for(bad_path)
    run.finish("interrupted")


def test_environment_report_has_reproducibility_metadata():
    report = environment_report()
    assert report["minitorch"] == mt.__version__
    assert report["python"]
    assert report["numpy"] == np.__version__
    assert "thread_environment" in report


def test_experiment_run_rejects_symlink_escaping_run_directory(tmp_path):
    """Um symlink dentro da execução que aponta para fora não pode ser usado como caminho."""
    outside = tmp_path / "fora"
    outside.mkdir()
    run = ExperimentRun(tmp_path / "runs", "simbolico", {})
    link = run.path / "vazamento"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks não suportados neste sistema")
    with pytest.raises(ValueError):
        run.path_for("vazamento/arquivo.txt")
    run.finish("interrupted")
