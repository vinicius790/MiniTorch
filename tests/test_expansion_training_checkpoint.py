import json
from pathlib import Path

import numpy as np
import pytest

from minitorch import data, nn, optim
from minitorch.training import (
    JSONLLogger,
    Trainer,
    TrainingCheckpoint,
    load_training_checkpoint,
    save_training_checkpoint,
)
from minitorch.tensor import manual_seed


def _build_run(seed=3, loggers=None):
    manual_seed(seed)
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.5, 0.5]])
    y = np.array([0, 1, 1, 0, 1], dtype=np.int64)
    dataset = data.TensorDataset(x, y)
    model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
    optimizer = optim.Adam(model.parameters(), lr=0.02)
    trainer = Trainer(model, optimizer, nn.CrossEntropyLoss(), callbacks=loggers or [])
    loader = data.DataLoader(dataset, batch_size=2, shuffle=True, seed=91)
    return trainer, loader


def _assert_model_equal(a, b):
    state_a = a.model.state_dict()
    state_b = b.model.state_dict()
    assert state_a.keys() == state_b.keys()
    for key in state_a:
        assert np.array_equal(state_a[key], state_b[key]), key


def test_full_training_checkpoint_resumes_model_optimizer_rng_and_loader(tmp_path):
    path = tmp_path / "resume.npz"
    original, original_loader = _build_run(seed=22)
    original.callbacks = [TrainingCheckpoint(path)]
    original.fit(original_loader, epochs=1)
    assert path.is_file()

    restored, restored_loader = _build_run(seed=999)
    metadata = load_training_checkpoint(path, restored, train_loader=restored_loader)
    assert metadata["schema_version"] == 1
    assert restored.epoch == 1
    assert restored.global_step == original.global_step
    _assert_model_equal(original, restored)

    original.fit(original_loader, epochs=1)
    restored.fit(restored_loader, epochs=1)
    _assert_model_equal(original, restored)
    assert original.global_step == restored.global_step


def test_training_checkpoint_roundtrip_file_uses_no_pickle(tmp_path):
    trainer, loader = _build_run()
    trainer.fit(loader, epochs=1)
    path = save_training_checkpoint(tmp_path / "safe.npz", trainer, train_loader=loader)
    with np.load(path, allow_pickle=False) as archive:
        assert "__metadata_json__" in archive.files
        assert all(archive[key].dtype != object for key in archive.files)
        meta = json.loads(str(archive["__metadata_json__"].item()))
    assert meta["trainer"]["epoch"] == 1


def test_training_checkpoint_requires_matching_components(tmp_path):
    trainer, loader = _build_run()
    trainer.fit(loader, epochs=1)
    path = save_training_checkpoint(tmp_path / "strict.npz", trainer, train_loader=loader)
    restored, _ = _build_run(seed=2)
    with pytest.raises(ValueError, match="forneça train_loader"):
        load_training_checkpoint(path, restored)


def test_training_checkpoint_rolls_back_if_loader_incompatible(tmp_path):
    trainer, loader = _build_run()
    trainer.fit(loader, epochs=1)
    path = save_training_checkpoint(tmp_path / "rollback.npz", trainer, train_loader=loader)
    restored, _ = _build_run(seed=99)
    wrong_dataset = data.TensorDataset(np.ones((5, 3)), np.arange(5))
    wrong_loader = data.DataLoader(wrong_dataset, batch_size=2, shuffle=True, seed=91)
    before = {key: value.copy() for key, value in restored.model.state_dict().items()}
    with pytest.raises(ValueError, match="outro dataset"):
        load_training_checkpoint(path, restored, train_loader=wrong_loader)
    after = restored.model.state_dict()
    for key in before:
        assert np.array_equal(before[key], after[key])
    assert restored.epoch == 0


def test_jsonl_logger_appends_structured_run_events(tmp_path):
    path = tmp_path / "runs" / "metrics.jsonl"
    trainer, loader = _build_run(loggers=[JSONLLogger(path, run_name="vision-exp")])
    trainer.fit(loader, epochs=2)
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [event["event"] for event in events] == ["run_start", "epoch", "epoch", "run_end"]
    assert events[0]["run_name"] == "vision-exp"
    assert events[1]["metrics"]["loss"] > 0
    assert events[-1]["epoch"] == 2


def test_trainer_runs_end_callbacks_after_training_error(tmp_path):
    logger = JSONLLogger(tmp_path / "failed.jsonl")

    class FailingLoss:
        def __call__(self, prediction, target):
            raise RuntimeError("synthetic training failure")

    trainer, loader = _build_run(loggers=[logger])
    trainer.loss_fn = FailingLoss()
    with pytest.raises(RuntimeError, match="synthetic"):
        trainer.fit(loader, epochs=1)
    events = [json.loads(line) for line in (tmp_path / "failed.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "run_start"
    assert events[-1]["event"] == "run_end"
    assert trainer._active_train_loader is None


def test_training_checkpoint_restores_python_and_numpy_global_rngs(tmp_path):
    import random

    original, original_loader = _build_run(seed=301)
    original.fit(original_loader, epochs=1)
    random.seed(1201)
    np.random.seed(2201)
    path = save_training_checkpoint(
        tmp_path / "global-rng.npz", original, train_loader=original_loader
    )
    expected = (random.random(), np.random.random())

    random.seed(7)
    np.random.seed(8)
    restored, restored_loader = _build_run(seed=999)
    load_training_checkpoint(path, restored, train_loader=restored_loader)
    actual = (random.random(), np.random.random())
    assert actual == expected


def test_legacy_51_checkpoint_without_rng_state_remains_loadable(tmp_path):
    from minitorch.serialization import load, save

    original, original_loader = _build_run(seed=704)
    original.fit(original_loader, epochs=1)
    current_path = save_training_checkpoint(
        tmp_path / "current.npz", original, train_loader=original_loader
    )
    payload = load(current_path)
    metadata = json.loads(str(payload.pop("__metadata_json__").item()))
    assert "rng_state" in metadata
    metadata.pop("rng_state")
    payload["__metadata_json__"] = np.asarray(json.dumps(metadata, sort_keys=True))
    legacy_path = save(payload, tmp_path / "legacy-51.npz")

    restored, restored_loader = _build_run(seed=999)
    legacy_metadata = load_training_checkpoint(legacy_path, restored, train_loader=restored_loader)
    assert legacy_metadata["trainer"]["epoch"] == 1
    assert restored.epoch == 1
    _assert_model_equal(original, restored)
