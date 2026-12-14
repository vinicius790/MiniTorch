#!/usr/bin/env python3
"""Demonstra checkpoint completo, retomada e log JSONL append-only."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, nn, optim  # noqa: E402
from minitorch.training import (  # noqa: E402
    JSONLLogger,
    TrainingCheckpoint,
    Trainer,
    load_training_checkpoint,
)


def build(seed: int, checkpoint: Path | None = None, log: Path | None = None):
    mt.manual_seed(seed)
    x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.], [.5, .5]])
    y = np.array([0, 1, 1, 0, 1])
    model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
    callbacks = []
    if checkpoint is not None:
        callbacks.append(TrainingCheckpoint(checkpoint))
    if log is not None:
        callbacks.append(JSONLLogger(log, run_name="resumable-demo"))
    trainer = Trainer(
        model, optim.Adam(model.parameters(), lr=0.02), nn.CrossEntropyLoss(), callbacks=callbacks
    )
    loader = data.DataLoader(data.TensorDataset(x, y), batch_size=2, shuffle=True, seed=91)
    return trainer, loader


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        checkpoint = root / "training-state.npz"
        trainer, loader = build(3, checkpoint, root / "runs.jsonl")
        trainer.fit(loader, epochs=1)

        resumed, resumed_loader = build(999)
        metadata = load_training_checkpoint(checkpoint, resumed, train_loader=resumed_loader)
        assert resumed.epoch == 1
        resumed.fit(resumed_loader, epochs=1)
        print("checkpoint schema:", metadata["schema_version"])
        print("resumed epoch:", resumed.epoch, "global_step:", resumed.global_step)
        print("JSONL events:", len((root / "runs.jsonl").read_text(encoding="utf-8").splitlines()))


if __name__ == "__main__":
    main()
