"""data (Subset, random_split, collate), métricas, datasets sintéticos, serialização e autograd."""

from __future__ import annotations

import zipfile

import numpy as np
import pytest

import minitorch as mt
from minitorch import data, datasets, metrics
from minitorch.autograd import GradcheckError, grad, gradcheck, numerical_grad
from minitorch.tensor import Tensor


# --------------------------------------------------------------------- data
def test_subset_keeps_vectorized_path_and_random_split():
    ds = data.TensorDataset(np.arange(20.0).reshape(10, 2), np.arange(10))
    sub = data.Subset(ds, [9, 0, 5])
    assert len(sub) == 3 and sub[0][1] == 9 and hasattr(sub, "get_batch")
    (xb, yb) = next(iter(data.DataLoader(sub, batch_size=3)))
    assert yb.tolist() == [9.0, 0.0, 5.0]
    a, b = data.random_split(ds, [7, 3], seed=0)
    assert len(a) == 7 and len(b) == 3
    assert sorted(list(a.indices) + list(b.indices)) == list(range(10))
    parts = data.random_split(ds, [0.5, 0.3, 0.2], seed=1)
    assert [len(p) for p in parts] == [5, 3, 2]
    with pytest.raises(ValueError):
        data.random_split(ds, [5, 4])


def test_concat_dataset():
    a = data.TensorDataset(np.zeros((3, 1)))
    b = data.TensorDataset(np.ones((2, 1)))
    cat = data.ConcatDataset([a, b])
    assert len(cat) == 5 and cat[3][0][0] == 1.0 and cat[-1][0][0] == 1.0
    with pytest.raises(IndexError):
        cat[5]
    batches = list(data.DataLoader(cat, batch_size=2))
    assert len(batches) == 3 and batches[0][0].shape == (2, 1)


class _Plain(data.Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, i):
        return np.array([i, -i], dtype=float)  # amostra simples (não tupla)


def test_default_collate_plain_samples_and_custom_collate():
    batch = next(iter(data.DataLoader(_Plain(), batch_size=4)))
    assert isinstance(batch, Tensor) and batch.shape == (4, 2)  # antes virava tupla transposta
    loader = data.DataLoader(_Plain(), batch_size=2, collate_fn=lambda s: len(s))
    assert list(loader) == [2, 2]


# ------------------------------------------------------------------ métricas
def test_classification_metrics():
    logits = np.array([[2.0, 0.1, 0.0], [0.0, 3.0, 0.1], [0.2, 0.1, 0.0], [0.0, 0.0, 1.0]])
    y = np.array([0, 1, 2, 2])
    assert metrics.accuracy(Tensor(logits), y) == 0.75
    assert metrics.accuracy(np.array([0, 1, 1]), np.array([0, 1, 0])) == pytest.approx(2 / 3)
    assert metrics.top_k_accuracy(logits, y, k=2) == 0.75  # linha 3: rótulo 2 é o menor
    assert metrics.top_k_accuracy(logits, y, k=3) == 1.0
    cm = metrics.confusion_matrix(logits, y, num_classes=3)
    assert cm.tolist() == [[1, 0, 0], [0, 1, 0], [1, 0, 1]]
    macro = metrics.precision_recall_f1(logits, y)
    assert macro["precision"] == pytest.approx((0.5 + 1 + 1) / 3)
    assert macro["recall"] == pytest.approx((1 + 1 + 0.5) / 3)
    micro = metrics.precision_recall_f1(logits, y, average="micro")
    assert micro["f1"] == pytest.approx(0.75)
    per = metrics.precision_recall_f1(logits, y, average="none")
    assert per["f1"].shape == (3,)
    with pytest.raises(ValueError):
        metrics.precision_recall_f1(logits, y, average="weighted")
    with pytest.raises(ValueError):
        metrics.accuracy(logits, y[:2])


def test_regression_metrics():
    pred, tgt = np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0])
    assert metrics.mean_squared_error(pred, tgt) == pytest.approx(4 / 3)
    assert metrics.mean_absolute_error(Tensor(pred), tgt) == pytest.approx(2 / 3)
    assert metrics.r2_score(tgt, tgt) == 1.0
    assert metrics.r2_score(np.full(3, tgt.mean()), tgt) == pytest.approx(0.0)
    assert metrics.r2_score(np.ones(2), np.ones(2)) == 1.0


# ------------------------------------------------------------------ datasets
@pytest.mark.parametrize(
    "fn,classes",
    [
        (datasets.make_moons, 2),
        (datasets.make_circles, 2),
        (lambda **k: datasets.make_spirals(n_classes=3, **k), 3),
        (lambda **k: datasets.make_blobs(centers=4, **k), 4),
    ],
)
def test_classification_datasets(fn, classes):
    X, y = fn(n_samples=120, seed=0)
    X2, y2 = fn(n_samples=120, seed=0)
    assert X.ndim == 2 and X.shape[0] == y.shape[0] and y.dtype == np.int64
    assert set(np.unique(y)) == set(range(classes))
    assert np.array_equal(X, X2) and np.array_equal(y, y2)  # reprodutível


def test_regression_and_sequence_datasets():
    X, y, w, b = datasets.make_regression(n_samples=50, n_features=3, noise=0.0, seed=0)
    assert np.allclose(X @ w + b, y[:, 0])
    Xs, ys = datasets.make_sine_sequences(n_sequences=8, seq_len=12, seed=0)
    assert Xs.shape == (8, 12, 1) and ys.shape == (8, 1)
    with pytest.raises(ValueError):
        datasets.make_circles(factor=1.5)


# -------------------------------------------------------------- serialização
def test_save_load_mixed_values(tmp_path):
    p = mt.save(
        {"w": np.arange(6.0).reshape(2, 3), "t": Tensor([1.0]), "n": 3, "file": 1.5},
        tmp_path / "sub" / "ckpt.npz",
    )
    out = mt.load(p)
    assert out["w"].shape == (2, 3) and out["t"].tolist() == [1.0]
    assert int(out["n"]) == 3 and float(out["file"]) == 1.5  # chave "file" não colide
    assert np.load(p)["w"].shape == (2, 3)  # legível pelo NumPy puro
    with pytest.raises(TypeError):
        mt.save({"x": np.array([object()], dtype=object)}, tmp_path / "bad")
    with pytest.raises(TypeError):
        mt.save({1: np.zeros(1)}, tmp_path / "bad")  # type: ignore[dict-item]
    assert mt.load(tmp_path / "sub" / "ckpt")["n"] == 3  # extensão opcional no load


def test_full_checkpoint_model_and_optimizer(tmp_path):
    model = mt.nn.Linear(3, 2, rng=np.random.default_rng(0))
    opt = mt.optim.Adam(model.parameters(), lr=0.01)
    x = Tensor(np.ones((4, 3)))
    for _ in range(3):
        opt.zero_grad()
        (model(x) ** 2).mean().backward()
        opt.step()
    ckpt = {**{f"model.{k}": v for k, v in model.state_dict().items()},
            **{f"optim.{k}": v for k, v in opt.state_dict().items()}}  # fmt: skip
    path = mt.save(ckpt, tmp_path / "full")
    loaded = mt.load(path)
    m2 = mt.nn.Linear(3, 2)
    m2.load_state_dict({k[6:]: v for k, v in loaded.items() if k.startswith("model.")})
    o2 = mt.optim.Adam(m2.parameters(), lr=1.0)
    o2.load_state_dict({k[6:]: v for k, v in loaded.items() if k.startswith("optim.")})
    for m, o in ((model, opt), (m2, o2)):
        o.zero_grad()
        (m(x) ** 2).mean().backward()
        o.step()
    assert np.allclose(model.weight.data, m2.weight.data)


# ------------------------------------------------------------------ autograd
def test_functional_grad_does_not_accumulate():
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = Tensor([3.0], requires_grad=True)
    out = (x * x).sum() + y.sum() * 2
    gx, gy = grad(out, [x, y])
    assert np.allclose(gx, [2.0, 4.0]) and np.allclose(gy, [2.0])
    assert x.grad is None and y.grad is None
    z = Tensor([1.0], requires_grad=True)
    with pytest.raises(RuntimeError):
        grad(out, [z])
    assert grad(out, [z], allow_unused=True) == (None,)
    with pytest.raises(RuntimeError):
        grad(x * 2, x)  # saída não escalar sem grad_outputs
    (g,) = grad(x * 2, x, grad_outputs=np.array([1.0, 3.0]))
    assert np.allclose(g, [2.0, 6.0])
    with pytest.raises(ValueError):
        grad(out, [Tensor([1.0])])


def test_gradcheck_detects_wrong_gradient():
    class Wrong(mt.autograd.Function):
        @classmethod
        def apply(cls, a):
            from minitorch.tensor import _wrap

            ctx = cls(a)
            return _wrap(a.data**2, ctx, (a,))

        def backward(self, grad):
            return (grad * 3.0,)  # errado de propósito (deveria ser 2x)

    x = Tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises(GradcheckError):
        gradcheck(Wrong.apply, [x])
    assert gradcheck(Wrong.apply, [x], raise_exception=False) is False
    with pytest.raises(ValueError):
        gradcheck(lambda t: t * 2, [Tensor([1.0])])


def test_numerical_grad_restores_input():
    x = np.array([1.0, 2.0])
    g = numerical_grad(lambda a: float((a**2).sum()), x)
    assert np.allclose(g, [2.0, 4.0]) and np.allclose(x, [1.0, 2.0])


def test_serialization_rejects_pickle_objects_and_corrupt_archives(tmp_path):
    # Um NPZ de terceiros contendo dtype=object nunca é carregado com pickle.
    object_path = tmp_path / "untrusted-object.npz"
    np.savez(object_path, payload=np.array([{"execute": "no"}], dtype=object))
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        mt.load(object_path)

    corrupt_path = tmp_path / "corrupt.npz"
    corrupt_path.write_bytes(b"not a zip archive")
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        mt.load(corrupt_path)


def test_serialization_rejects_invalid_state_without_overwriting_previous_file(tmp_path):
    path = mt.save({"weight": np.array([1.0, 2.0])}, tmp_path / "checkpoint")
    previous = path.read_bytes()
    with pytest.raises(TypeError):
        mt.save({"unsafe": np.array([object()], dtype=object)}, path)
    assert path.read_bytes() == previous
    assert np.array_equal(mt.load(path)["weight"], [1.0, 2.0])
    assert not list(tmp_path.glob("*.tmp"))
