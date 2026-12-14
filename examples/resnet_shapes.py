#!/usr/bin/env python3
"""ResNet + data augmentation + Trainer com callbacks, nas formas sintéticas.

Compara uma MLP com uma ResNet compacta (blocos residuais com BatchNorm) num
problema de visão que não depende de download. Mostra ``TransformDataset``
(recorte aleatório e espelhamento), ``Trainer``, ``EarlyStopping`` e
``nn.utils.summary``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, metrics, models, nn, optim  # noqa: E402
from minitorch import transforms as T  # noqa: E402
from minitorch.training import EarlyStopping, Trainer  # noqa: E402

SIZE = 12


def fit(model: nn.Module, train_ds: data.Dataset, val_ds: data.Dataset, epochs: int) -> float:
    trainer = Trainer(
        model,
        optim.Adam(model.parameters(), lr=3e-3),
        nn.CrossEntropyLoss(),
        metrics={"acc": metrics.accuracy},
        callbacks=[EarlyStopping("val_acc", mode="max", patience=4)],
    )
    history = trainer.fit(
        data.DataLoader(train_ds, batch_size=32, shuffle=True, seed=0),
        epochs=epochs,
        val_loader=data.DataLoader(val_ds, batch_size=128),
    )
    return max(history["val_acc"])


def main(epochs: int = 8) -> float:
    X, y = mt.datasets.make_shapes(600, size=SIZE, seed=0)
    train_ds, val_ds = data.random_split(data.TensorDataset(X, y), [0.8, 0.2], seed=0)
    aug = T.Compose(
        [
            T.RandomCrop(SIZE, padding=1, rng=np.random.default_rng(1)),
            T.RandomHorizontalFlip(rng=np.random.default_rng(2)),
        ]
    )
    augmented = data.TransformDataset(train_ds, transform=aug)

    resnet = models.ResNet((1, 1), (8, 16), num_classes=3, rng=np.random.default_rng(3))
    print(nn.utils.summary(resnet, np.zeros((1, 1, SIZE, SIZE))))
    mlp = models.MLP(SIZE * SIZE, [64], 3, rng=np.random.default_rng(4))
    flat = data.TensorDataset(X.reshape(len(X), -1), y)
    flat_train, flat_val = data.random_split(flat, [0.8, 0.2], seed=0)

    acc_mlp = fit(mlp, flat_train, flat_val, epochs)
    acc_resnet = fit(resnet, augmented, val_ds, epochs)
    print(
        f"melhor acurácia de validação  MLP: {acc_mlp * 100:.1f}%   ResNet: {acc_resnet * 100:.1f}%"
    )
    assert acc_resnet >= 0.95 and acc_resnet >= acc_mlp
    return acc_resnet


if __name__ == "__main__":
    main()
