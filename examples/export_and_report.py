#!/usr/bin/env python3
"""Do treino à implantação: relatório HTML com gráficos SVG e export para NumPy puro.

1. ``Trainer`` com o callback ``SVGReport`` grava curvas de perda/acurácia.
2. Matriz de confusão e pontos mal classificados viram SVG (``minitorch.plot``).
3. ``export.export_numpy`` gera um ``.py`` + ``.npz`` que roda só com NumPy e
   reproduz as saídas do modelo.

Os arquivos vão para uma pasta temporária (ou a pasta passada como argumento).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, datasets, metrics, models, optim, plot, training  # noqa: E402
from minitorch.export import export_numpy, load_exported  # noqa: E402


def run(out_dir: Path) -> None:
    X, y = datasets.make_spirals(450, noise=0.12, seed=0)
    Xv, yv = datasets.make_spirals(300, noise=0.12, seed=1)
    train_loader = data.DataLoader(data.TensorDataset(X, y), batch_size=64, shuffle=True, seed=0)
    val_loader = data.DataLoader(data.TensorDataset(Xv, yv), batch_size=300)
    model = models.MLP(
        2, [64, 64], 3, activation="tanh", batch_norm=True, rng=np.random.default_rng(0)
    )
    trainer = training.Trainer(
        model,
        optim.Adam(model.parameters(), lr=0.01),
        mt.F.cross_entropy,
        metrics={"acc": metrics.accuracy},
        callbacks=[training.SVGReport(out_dir / "treino.html", title="Espirais")],
    )
    history = trainer.fit(train_loader, epochs=25, val_loader=val_loader)
    model.eval()
    logits = model(mt.Tensor(Xv)).data
    cm = metrics.confusion_matrix(logits, yv)
    print(f"acurácia de validação: {history['val_acc'][-1]:.3f}")
    print(metrics.classification_report(logits, yv, class_names=["braço 0", "braço 1", "braço 2"]))

    pred = logits.argmax(1)
    page = plot.html_report(
        "Diagnóstico",
        [
            ("Matriz de confusão", plot.heatmap(cm, title="verdadeiro x previsto")),
            ("Previsões", plot.scatter_chart(Xv, pred, title="classes previstas")),
            (
                "Confiança",
                plot.histogram(
                    mt.F.softmax(mt.Tensor(logits)).data.max(1),
                    bins=15,
                    xlabel="probabilidade máxima",
                ),
            ),
        ],
    )
    plot.save_html(page, out_dir / "diagnostico.html")

    py, npz = export_numpy(model, out_dir / "espirais_numpy")
    forward = load_exported(py)
    gap = float(np.abs(forward(Xv) - logits).max())
    print(
        f"\nexportado: {py.name} ({py.stat().st_size:,} bytes) + {npz.name}; diferença máxima {gap:.1e}"
    )
    print(
        f"relatórios: {(out_dir / 'treino.html').name}, {(out_dir / 'diagnostico.html').name} em {out_dir}"
    )
    assert history["val_acc"][-1] > 0.9 and gap < 1e-9


def main(out_dir: Optional[str] = None) -> None:
    if out_dir is not None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        run(target)
        return
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
