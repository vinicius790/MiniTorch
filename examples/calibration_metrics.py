#!/usr/bin/env python3
"""Métricas além da acurácia: ROC/AUC, precisão média, calibração (ECE) e
escalonamento de temperatura.

Uma rede treinada por muito tempo fica **superconfiante**; dividir os logits por
uma temperatura T ajustada na validação (Guo et al., 2017) melhora a calibração
sem mudar nenhuma previsão.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import minitorch as mt  # noqa: E402
from minitorch import datasets, metrics, models, optim  # noqa: E402


def main() -> None:
    X, y = datasets.make_moons(200, noise=0.35, seed=0)
    Xv, yv = datasets.make_moons(400, noise=0.35, seed=1)
    model = models.MLP(2, [128, 128], 2, rng=np.random.default_rng(0))
    opt = optim.Adam(model.parameters(), lr=0.01)
    for _ in range(800):  # treino longo: sobreajuste e confiança excessiva
        opt.zero_grad()
        mt.F.cross_entropy(model(mt.Tensor(X)), y).backward()
        opt.step()
    model.eval()
    logits = model(mt.Tensor(Xv)).data
    probs = mt.F.softmax(mt.Tensor(logits)).data
    print(
        f"acurácia: {metrics.accuracy(logits, yv):.3f} | balanceada: {metrics.balanced_accuracy(logits, yv):.3f}"
    )
    print(
        f"MCC: {metrics.matthews_corrcoef(logits, yv):.3f} | kappa: {metrics.cohen_kappa(logits, yv):.3f}"
    )
    print(
        f"ROC AUC: {metrics.roc_auc_score(probs[:, 1], yv):.3f} | precisão média: {metrics.average_precision_score(probs[:, 1], yv):.3f}"
    )

    # temperatura: busca 1-D minimizando a log-loss na validação
    temps = np.linspace(0.5, 30.0, 119)
    losses = [metrics.log_loss(mt.F.softmax(mt.Tensor(logits / t)).data, yv) for t in temps]
    best_t = float(temps[int(np.argmin(losses))])
    calibrated = mt.F.softmax(mt.Tensor(logits / best_t)).data
    ece_before = metrics.expected_calibration_error(probs, yv)
    ece_after = metrics.expected_calibration_error(calibrated, yv)
    print(
        f"\nlog-loss: {metrics.log_loss(probs, yv):.3f} -> {metrics.log_loss(calibrated, yv):.3f} (T = {best_t:.2f})"
    )
    print(f"ECE:      {ece_before:.3f} -> {ece_after:.3f}")
    assert np.array_equal(calibrated.argmax(1), probs.argmax(1))  # mesmas previsões
    assert best_t > 1.0 and ece_after < ece_before


if __name__ == "__main__":
    main()
