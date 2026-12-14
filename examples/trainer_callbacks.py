#!/usr/bin/env python3
"""``Trainer`` completo: OneCycleLR por lote, ModelCheckpoint, CSVLogger e acumulação.

Treina nos círculos concêntricos, salva o melhor checkpoint e o log por época
numa pasta temporária, recarrega o checkpoint e confere que reproduz a métrica.
"""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, metrics, models, nn, optim  # noqa: E402
from minitorch.training import (  # noqa: E402
    CSVLogger,
    LRSchedulerCallback,
    ModelCheckpoint,
    ProgressPrinter,
    Trainer,
)


def main(epochs: int = 12) -> float:
    X, y = mt.datasets.make_circles(n_samples=500, noise=0.08, seed=0)
    train_ds, val_ds = data.random_split(data.TensorDataset(X, y), [0.8, 0.2], seed=0)
    train_loader = data.DataLoader(train_ds, batch_size=16, shuffle=True, seed=0)
    val_loader = data.DataLoader(val_ds, batch_size=100)

    model = models.MLP(2, [32, 32], 2, activation="relu", rng=np.random.default_rng(0))
    opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True)
    steps = epochs * ((len(train_loader) + 1) // 2)  # 1 passo do otimizador a cada 2 lotes
    one_cycle = optim.lr_scheduler.OneCycleLR(opt, max_lr=0.2, total_steps=steps + 1)

    class StepEveryOptimizerStep(LRSchedulerCallback):
        def on_batch_end(self, trainer, step, logs):
            if step % 2 == 0:
                self.scheduler.step()

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = ModelCheckpoint(Path(tmp) / "melhor.npz", monitor="val_acc", mode="max")
        log_path = Path(tmp) / "treino.csv"
        trainer = Trainer(
            model,
            opt,
            nn.CrossEntropyLoss(),
            metrics={"acc": metrics.accuracy},
            accumulation_steps=2,
            grad_clip_norm=5.0,
            callbacks=[
                StepEveryOptimizerStep(one_cycle, interval="batch"),
                ckpt,
                CSVLogger(log_path),
                ProgressPrinter(every=4),
            ],
        )
        history = trainer.fit(train_loader, epochs=epochs, val_loader=val_loader)
        with open(log_path, encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        print(f"CSV com {len(rows) - 1} épocas e colunas {rows[0]}")

        best_epoch, best_acc = history.best("val_acc", mode="max")
        model.load_state_dict(mt.load(ckpt.best_path))
        reloaded = trainer.evaluate(val_loader)["acc"]
    print(f"melhor época: {best_epoch} (val_acc={best_acc:.3f}); recarregado: {reloaded:.3f}")
    assert np.isclose(reloaded, best_acc) and best_acc >= 0.95
    return best_acc


if __name__ == "__main__":
    main()
