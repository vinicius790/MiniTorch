"""Ferramentas: gráficos SVG/relatório HTML, busca de hiperparâmetros e export NumPy."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from minitorch import data, datasets, models, nn, optim, plot, training, tune
from minitorch import functional as F
from minitorch.export import UnsupportedLayerError, export_numpy, load_exported
from minitorch.tensor import Tensor
from tools.benchmark_corpus import generate_corpus, verify_corpus
from benchmarks.profile_corpus import profile as profile_benchmark_corpus
from benchmarks.train_corpus import train as train_benchmark_corpus

SVG_NS = "{http://www.w3.org/2000/svg}"


def _parse(svg: str) -> ET.Element:
    root = ET.fromstring(svg)
    assert root.tag == SVG_NS + "svg"
    return root


# ------------------------------------------------------------------------ plot
def test_nice_ticks():
    assert plot.nice_ticks(0, 10) == [0, 2.5, 5, 7.5, 10]
    t = plot.nice_ticks(0.13, 0.87)
    assert t[0] <= 0.13 and t[-1] >= 0.87
    assert len(plot.nice_ticks(3, 3)) >= 2
    assert plot.nice_ticks(5, 1)[0] <= 1
    assert plot.nice_ticks(float("nan"), 1) == [0.0]


def test_line_chart_handles_nan_log_and_legend():
    svg = plot.line_chart(
        {"treino": [1.0, 0.5, float("nan"), 0.2, 0.1], "val": [1.2, 0.7, 0.4, 0.3, 0.25]},
        title="Perda <x>",
        log_y=True,
        markers=True,
    )
    root = _parse(svg)
    polylines = root.findall(f"{SVG_NS}polyline")
    assert len(polylines) == 3  # o NaN quebra a primeira série em dois trechos
    assert "Perda &lt;x&gt;" in svg and "treino" in svg
    single = _parse(plot.line_chart([3.0, 3.0, 3.0], x=[10, 20, 30], xlabel="x", ylabel="y"))
    assert single.findall(f"{SVG_NS}polyline")
    narrow = _parse(plot.line_chart([0.9, 0.5, 0.3], log_y=True))  # menos de uma década
    assert narrow.findall(f"{SVG_NS}polyline")
    with pytest.raises(ValueError):
        plot.line_chart({})
    with pytest.raises(ValueError):
        plot.line_chart([1, 2, 3], x=[1])


def test_scatter_bar_histogram_heatmap_are_valid_svg():
    pts = np.random.default_rng(0).normal(size=(30, 2))
    root = _parse(plot.scatter_chart(pts, labels=np.arange(30) % 3, class_names=["a", "b", "c"]))
    assert len(root.findall(f"{SVG_NS}circle")) == 30
    _parse(plot.scatter_chart(pts))
    bars = _parse(plot.bar_chart({"x": 1.0, "y": -2.0, "z": 3.5}, title="barras"))
    assert len(bars.findall(f"{SVG_NS}rect")) == 4  # fundo + 3 barras
    hist = _parse(plot.histogram(np.r_[np.random.default_rng(1).normal(size=200), np.inf], bins=10))
    assert len(hist.findall(f"{SVG_NS}rect")) == 11
    cm = np.array([[5, 1], [2, 8]])
    hm = plot.heatmap(cm, ["gato", "cão"], ["gato", "cão"], title="Confusão")
    assert len(_parse(hm).findall(f"{SVG_NS}rect")) == 5 and ">8<" in hm
    for bad in (
        lambda: plot.scatter_chart(np.ones(3)),
        lambda: plot.bar_chart({}),
        lambda: plot.histogram([np.nan]),
        lambda: plot.heatmap(np.ones(3)),
        lambda: plot.heatmap(np.ones((2, 2)), ["a"]),
    ):
        with pytest.raises(ValueError):
            bad()


def test_html_report_and_save(tmp_path):
    svg = plot.line_chart([1, 2, 3])
    page = plot.html_report(
        "Relatório", [("curva", svg), ("nota", "texto curto"), ("tabela", "a\nb")]
    )
    assert (
        page.startswith("<!doctype html>")
        and "<pre>a\nb</pre>" in page
        and "<p>texto curto</p>" in page
    )
    out = plot.save_html(page, tmp_path / "r.html")
    assert out.read_text(encoding="utf-8") == page
    assert plot.save_svg(svg, tmp_path / "c.svg").exists()


def test_svg_report_callback(tmp_path):
    X, y = datasets.make_moons(64, seed=0)
    loader = data.DataLoader(data.TensorDataset(X, y), batch_size=16)
    model = models.MLP(2, [8], 2, rng=np.random.default_rng(0))
    path = tmp_path / "treino.html"
    trainer = training.Trainer(
        model,
        optim.Adam(model.parameters(), lr=0.01),
        F.cross_entropy,
        callbacks=[training.SVGReport(path, every=1)],
    )
    trainer.fit(loader, epochs=2, val_loader=loader)
    html = path.read_text(encoding="utf-8")
    assert html.count("<svg") >= 1 and "loss" in html


# ------------------------------------------------------------------------ tune
def _quadratic(cfg):
    return (cfg["x"] - 2) ** 2 + (cfg["y"] + 1) ** 2


def test_grid_search_finds_minimum_and_reports():
    res = tune.grid_search(_quadratic, {"x": [0, 1, 2, 3], "y": tune.Choice([-1, 0])})
    assert len(res.trials) == 8
    assert res.best_config == {"x": 2, "y": -1} and res.best_score == 0
    assert res.table(3).splitlines()[1].startswith("1 | 0")
    with pytest.raises(TypeError):
        tune.grid_search(_quadratic, {"x": tune.Uniform(0, 1)})
    with pytest.raises(ValueError):
        tune.grid_search(_quadratic, {"x": [1]}, mode="best")


def test_random_search_is_deterministic_and_respects_distributions(tmp_path):
    space = {
        "x": tune.Uniform(0, 4),
        "y": tune.LogUniform(1e-3, 1.0),
        "k": tune.IntUniform(1, 3),
        "c": ["a", "b"],
        "const": 7,
    }

    def obj(cfg):
        assert (
            0 <= cfg["x"] <= 4
            and 1e-3 <= cfg["y"] <= 1
            and cfg["k"] in (1, 2, 3)
            and cfg["c"] in ("a", "b")
        )
        assert cfg["const"] == 7
        return (cfg["x"] - 2) ** 2

    a = tune.random_search(obj, space, n_trials=25, seed=0)
    b = tune.random_search(obj, space, n_trials=25, seed=0)
    assert [t.config for t in a.trials] == [t.config for t in b.trials]
    assert a.best_score < 0.1
    csv = a.to_csv(tmp_path / "t.csv").read_text(encoding="utf-8").splitlines()
    assert csv[0].startswith("c,const,k,x,y,score") and len(csv) == 26
    assert "LogUniform" in repr(space["y"]) and "Choice" in repr(tune.Choice([1]))
    with pytest.raises(ValueError):
        tune.random_search(obj, space, n_trials=0)


def test_failures_become_nan_unless_raise_errors():
    def flaky(cfg):
        if cfg["x"] == 1:
            raise RuntimeError("explodiu")
        return float(cfg["x"])

    res = tune.grid_search(flaky, {"x": [0, 1, 2]}, mode="max")
    assert math.isnan(res.trials[1].score) and "explodiu" in res.trials[1].error
    assert res.best_config == {"x": 2} and "erro: RuntimeError" in res.table()
    with pytest.raises(RuntimeError):
        tune.grid_search(flaky, {"x": [1]}, raise_errors=True)
    with pytest.raises(RuntimeError):
        _ = tune.grid_search(flaky, {"x": [1]}).best_config


def test_successive_halving_promotes_best_configs():
    calls = []

    def obj(cfg, budget):
        calls.append(budget)
        return abs(cfg["x"] - 0.7) + 1.0 / budget  # mais orçamento → menos ruído

    res = tune.successive_halving(
        obj, {"x": tune.Uniform(0, 1)}, n_configs=27, min_budget=1, max_budget=27, eta=3, seed=0
    )
    assert res.extra["rungs"] == [27, 9, 3, 1]
    assert sorted(set(calls)) == [1, 3, 9, 27]
    finalist = res.extra["final_trials"][0].config["x"]
    assert (
        abs(finalist - 0.7)
        <= min(abs(t.config["x"] - 0.7) for t in res.trials if t.budget == 1) + 1e-12
    )
    for bad in (dict(eta=1), dict(n_configs=0), dict(min_budget=5, max_budget=1)):
        with pytest.raises(ValueError):
            tune.successive_halving(obj, {"x": [0.5]}, **bad)
    for bad_dist in (
        lambda: tune.Choice([]),
        lambda: tune.Uniform(1, 1),
        lambda: tune.LogUniform(0, 1),
        lambda: tune.IntUniform(3, 1),
    ):
        with pytest.raises(ValueError):
            bad_dist()


# ---------------------------------------------------------------------- export
def _cnn():
    rng = np.random.default_rng(0)
    return nn.Sequential(
        nn.Conv2d(1, 4, 3, padding=1, rng=rng),
        nn.BatchNorm2d(4),
        nn.LeakyReLU(0.1),
        nn.Conv2d(4, 4, 3, stride=2, dilation=1, groups=2, rng=rng),
        nn.ELU(),
        nn.MaxPool2d(2, padding=1),
        nn.AvgPool2d(1),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(4, 6, rng=rng),
        nn.LayerNorm(6),
        nn.RMSNorm(6),
        nn.GELU(),
        nn.SiLU(),
        nn.Softplus(),
        nn.Tanh(),
        nn.Sigmoid(),
        nn.Identity(),
        nn.Linear(6, 3, rng=rng),
        nn.LogSoftmax(axis=1),
    )


def test_load_exported_documents_code_execution_warning():
    doc = (load_exported.__doc__ or "").casefold()
    assert "executa" in doc
    assert "confiáveis" in doc


@pytest.mark.parametrize(
    "make,shape",
    [
        (_cnn, (5, 1, 9, 9)),
        (lambda: models.MLP(4, [16, 8], 3, batch_norm=True, rng=np.random.default_rng(0)), (6, 4)),
        (lambda: models.LeNet5(num_classes=3, rng=np.random.default_rng(0)), (2, 784)),
        (
            lambda: nn.Sequential(nn.Linear(3, 3), nn.GELU("tanh"), nn.ReLU(), nn.Softmax(axis=-1)),
            (2, 3),
        ),
    ],
)
def test_export_numpy_reproduces_model(make, shape, tmp_path):
    model = make()
    model.train()
    if any(isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d) for m in model.modules()):
        model(
            Tensor(np.random.default_rng(1).normal(size=(8,) + shape[1:]))
        )  # popula running stats
    model.eval()
    x = np.random.default_rng(2).normal(size=shape)
    py, npz = export_numpy(model, tmp_path / "modelo")
    assert npz.exists() and "minitorch" not in py.read_text(encoding="utf-8").split('"""')[2]
    forward = load_exported(py)
    np.testing.assert_allclose(forward(x), model(Tensor(x)).data, rtol=1e-6, atol=1e-6)


def test_exported_module_runs_in_fresh_interpreter(tmp_path):
    model = nn.Sequential(nn.Linear(2, 2, rng=np.random.default_rng(0)), nn.ReLU())
    py, _ = export_numpy(model, tmp_path / "rede")
    code = (
        f"import sys; sys.path.insert(0, {str(tmp_path)!r}); from rede import forward; print(forward([[1.0, 2.0]]).shape)"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True, cwd=tmp_path
    )
    assert out.stdout.strip() == "(1, 2)"


def test_export_rejects_unsupported_layers(tmp_path):
    with pytest.raises(UnsupportedLayerError):
        export_numpy(nn.Sequential(nn.LSTM(2, 2)), tmp_path / "x")
    with pytest.raises(UnsupportedLayerError):
        export_numpy(nn.Sequential(nn.Flatten(1, 2)), tmp_path / "x")
    with pytest.raises(UnsupportedLayerError):
        export_numpy(nn.Sequential(nn.BatchNorm1d(2, track_running_stats=False)), tmp_path / "x")


def test_synthetic_benchmark_corpus_is_reproducible_and_integrity_checked(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    manifest_a = generate_corpus(first, profile="smoke", seed=1234)
    manifest_b = generate_corpus(second, profile="smoke", seed=1234)
    assert len(manifest_a["files"]) == 18
    assert manifest_a["total_data_bytes"] > 0
    assert [x["sha256"] for x in manifest_a["files"]] == [
        x["sha256"] for x in manifest_b["files"]
    ]
    verified = verify_corpus(first)
    assert verified["files_verified"] == 18
    assert verified["data_bytes"] == manifest_a["total_data_bytes"]

    victim = first / manifest_a["files"][0]["path"]
    victim.write_bytes(victim.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="tamanho divergente"):
        verify_corpus(first)


@pytest.fixture
def smoke_benchmark_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    generate_corpus(corpus, profile="smoke", seed=2026)
    return corpus


def test_benchmark_corpus_profile_uses_memory_mapped_dataloader(smoke_benchmark_corpus):
    result = profile_benchmark_corpus(
        smoke_benchmark_corpus,
        dataset="tabular_regression",
        batch_size=16,
        limit_batches=2,
        prefetch=1,
    )
    assert result["batches"] == 2
    assert result["samples"] == 32
    assert result["bytes_read_into_batches"] > 0
    assert result["mib_per_second"] > 0


@pytest.mark.parametrize(
    "dataset_name",
    ["tabular_regression", "sequence_forecasting", "vision_classification"],
)
def test_benchmark_corpus_training_smoke_creates_auditable_run(
    smoke_benchmark_corpus, tmp_path, dataset_name
):
    result = train_benchmark_corpus(
        smoke_benchmark_corpus,
        dataset_name=dataset_name,
        epochs=1,
        batch_size=16,
        sample_limit=48,
        seed=17,
        output=tmp_path / "runs",
    )
    run_dir = Path(result["run_dir"])
    assert result["epochs_completed"] == 1
    assert result["global_steps"] > 0
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "environment.json").is_file()
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "model.npz").is_file()
    assert (run_dir / "result.json").is_file()
