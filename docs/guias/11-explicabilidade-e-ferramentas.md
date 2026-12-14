# Guia 11 — Explicabilidade, robustez, métricas e ferramentas

## 1. Por que o modelo decidiu isso?

```python
import numpy as np
import minitorch as mt
from minitorch import explain, nn, optim

X, y = mt.datasets.make_moons(200, noise=0.1, seed=0)
modelo = mt.models.MLP(2, [32, 32], 2, rng=np.random.default_rng(0))
opt = optim.Adam(modelo.parameters(), lr=0.02)
for _ in range(100):
    opt.zero_grad()
    mt.F.cross_entropy(modelo(mt.Tensor(X)), y).backward()
    opt.step()

print(explain.saliency(modelo, X[:2]).round(3))
atrib, delta = explain.integrated_gradients(modelo, X[:4], steps=100, return_delta=True)
print("completude (≈ 0):", np.abs(delta).max().round(6))
```

Integrated Gradients satisfaz **completude**: a soma das atribuições é
`f(x) − f(baseline)`. Para CNNs, `explain.grad_cam(modelo, camada_conv, imagens)`
mostra onde a rede olha e `explain.occlusion` mede a queda do score ao cobrir
janelas da imagem.

## 2. Ataques adversariais

```python
from minitorch import adversarial

limpa = (modelo(mt.Tensor(X)).data.argmax(1) == y).mean()
x_adv = adversarial.pgd(modelo, X, y, epsilon=0.3, steps=10, rng=np.random.default_rng(0))
print("perturbação máxima:", np.abs(x_adv - X).max().round(3))
print(
    "acurácia limpa",
    limpa,
    "| sob PGD",
    adversarial.adversarial_accuracy(
        modelo, X, y, "pgd", epsilon=0.3, steps=10, rng=np.random.default_rng(0)
    ),
)
```

`fgsm` (um passo), `pgd` com norma `"linf"` ou `"l2"`, ataques direcionados
(`targeted=True`) e `clip=(0, 1)` para manter pixels válidos.

## 3. Métricas

```python
from minitorch import metrics

probs = mt.F.softmax(modelo(mt.Tensor(X))).data
print(
    "AUC:",
    round(metrics.roc_auc_score(probs[:, 1], y), 3),
    "| AP:",
    round(metrics.average_precision_score(probs[:, 1], y), 3),
    "| ECE:",
    round(metrics.expected_calibration_error(probs, y), 3),
)
print(metrics.classification_report(probs, y, class_names=["lua A", "lua B"]))
print("BLEU:", metrics.bleu_score([["o", "gato", "dorme"]], [[["o", "gato", "dorme"]]]))
```

Também: `matthews_corrcoef`, `cohen_kappa`, `balanced_accuracy`, `log_loss`,
`roc_curve`, `precision_recall_curve`, `perplexity`, `edit_distance`,
`mean_absolute_percentage_error` e `explained_variance`.

## 4. Gráficos SVG e relatórios

Sem matplotlib: cada função devolve uma string SVG.

```python
from minitorch import plot

svg = plot.line_chart(
    {"treino": [1.0, 0.6, 0.4], "validação": [1.1, 0.7, 0.55]},
    title="Perda",
    xlabel="época",
    log_y=True,
)
pagina = plot.html_report(
    "Experimento",
    [
        ("Perda", svg),
        ("Confusão", plot.heatmap(metrics.confusion_matrix(probs, y))),
    ],
)
plot.save_html(pagina, "relatorio.html")
```

No `Trainer`, o callback `training.SVGReport("treino.html")` gera o relatório
automaticamente.

## 5. Busca de hiperparâmetros

```python
from minitorch import tune


def objetivo(cfg, orcamento=20):
    rede = mt.models.MLP(2, [cfg["oculta"]], 2, rng=np.random.default_rng(0))
    o = optim.Adam(rede.parameters(), lr=cfg["lr"])
    for _ in range(int(orcamento)):
        o.zero_grad()
        mt.F.cross_entropy(rede(mt.Tensor(X)), y).backward()
        o.step()
    return metrics.accuracy(rede(mt.Tensor(X)), y)


espaco = {"lr": tune.LogUniform(1e-3, 1e-1), "oculta": tune.Choice([8, 16])}
res = tune.random_search(objetivo, espaco, n_trials=4, seed=0, mode="max")
print(res.best_config, round(res.best_score, 3))
sh = tune.successive_halving(
    objetivo, espaco, n_configs=6, min_budget=5, max_budget=20, eta=2, seed=0, mode="max"
)
print("rodadas:", sh.extra["rungs"])
```

## 6. Export para NumPy puro

> **Atenção de segurança:** `load_exported` importa e executa o arquivo `.py` no
> processo atual. Use somente módulos que você mesmo gerou ou cujo conteúdo tenha
> revisado. Não carregue exports de terceiros ou de origem desconhecida.

```python
from minitorch.export import export_numpy, load_exported

modelo.eval()
py, npz = export_numpy(modelo, "luas_numpy")  # luas_numpy.py + luas_numpy.npz
forward = load_exported(py)  # importa e executa o módulo Python gerado
print(np.allclose(forward(X), modelo(mt.Tensor(X)).data))
```

Exemplos: `examples/explain_and_attack.py`, `examples/calibration_metrics.py`,
`examples/hyperparameter_search.py`, `examples/export_and_report.py`.
