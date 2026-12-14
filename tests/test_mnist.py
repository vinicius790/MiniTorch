"""MNIST: parse IDX, cache/download atômico e treino ponta a ponta — tudo offline
(dados sintéticos em formato IDX; nenhum acesso à rede)."""

from __future__ import annotations

import gzip
import io
import struct

import numpy as np
import pytest

from minitorch import mnist_data
from minitorch.train_mnist import train


def _images_gz(imgs: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as f:
        f.write(struct.pack(">IIII", 2051, len(imgs), 28, 28))
        f.write(imgs.astype(np.uint8).tobytes())
    return buf.getvalue()


def _labels_gz(labels: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as f:
        f.write(struct.pack(">II", 2049, len(labels)))
        f.write(labels.astype(np.uint8).tobytes())
    return buf.getvalue()


def _synthetic_files(n_train: int = 300, n_test: int = 100) -> dict:
    """Classe k = faixa horizontal brilhante nas linhas 2k..2k+1 (+ ruído)."""
    rng = np.random.default_rng(0)

    def make(n):
        y = rng.integers(0, 10, size=n)
        imgs = rng.integers(0, 40, size=(n, 28, 28))
        for i, k in enumerate(y):
            imgs[i, 2 * k : 2 * k + 2, :] += 200
        return imgs, y

    xtr, ytr = make(n_train)
    xte, yte = make(n_test)
    f = mnist_data._FILES
    return {
        f["train_images"]: _images_gz(xtr),
        f["train_labels"]: _labels_gz(ytr),
        f["test_images"]: _images_gz(xte),
        f["test_labels"]: _labels_gz(yte),
    }


@pytest.fixture
def cache(tmp_path):
    for name, blob in _synthetic_files().items():
        (tmp_path / name).write_bytes(blob)
    return tmp_path


def test_load_mnist_from_cache(cache):
    X, y, Xt, yt = mnist_data.load_mnist(cache_dir=cache, max_train=50, max_test=20, verify=False)
    assert X.shape == (50, 784) and Xt.shape == (20, 784)
    assert y.dtype == np.int64 and yt.shape == (20,)
    assert 0.0 <= X.min() and X.max() <= 1.0


def test_bad_magic_raises(tmp_path):
    p = tmp_path / "bad.gz"
    p.write_bytes(_labels_gz(np.zeros(3)))  # rótulos lidos como imagens
    with pytest.raises(ValueError):
        mnist_data._read_images(p)


def test_corrupt_cache_is_redownloaded(cache, monkeypatch):
    files = _synthetic_files()
    name = mnist_data._FILES["train_labels"]
    (cache / name).write_bytes(b"isto nao e gzip")
    calls = []

    def fake_urlopen(url, timeout=None):
        calls.append(url)
        return io.BytesIO(files[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(mnist_data.urllib.request, "urlopen", fake_urlopen)
    _, y, _, _ = mnist_data.load_mnist(cache_dir=cache, verify=False)
    assert len(calls) == 1 and calls[0].endswith(name)
    assert y.shape == (300,)


def test_checksum_mismatch_rejects_download(tmp_path, monkeypatch):
    # o servidor "entrega" bytes que não batem com o SHA-256 oficial do MNIST
    monkeypatch.setattr(
        mnist_data.urllib.request, "urlopen", lambda url, timeout=None: io.BytesIO(b"falso")
    )
    with pytest.raises(ValueError, match="SHA-256"):
        mnist_data.load_mnist(cache_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []  # nada corrompido fica no cache


def test_sha256_helper(tmp_path):
    import hashlib

    p = tmp_path / "x.bin"
    p.write_bytes(b"minitorch")
    assert mnist_data._sha256(p) == hashlib.sha256(b"minitorch").hexdigest()


def test_fashion_loader_uses_its_own_cache(cache, monkeypatch):
    # mesmos nomes de arquivo, base de download diferente; offline com verify=False
    X, y, _, _ = mnist_data.load_fashion_mnist(cache_dir=cache, max_train=10, verify=False)
    assert X.shape == (10, 784) and y.shape == (10,)
    assert "fashion" in mnist_data.DATASETS["fashion-mnist"]["base"]
    assert len(mnist_data.FASHION_MNIST_CLASSES) == 10


def test_failed_download_leaves_no_partial_file(tmp_path, monkeypatch):
    def boom(url, timeout=None):
        raise OSError("sem rede")

    monkeypatch.setattr(mnist_data.urllib.request, "urlopen", boom)
    with pytest.raises(OSError):
        mnist_data._download(mnist_data._FILES["train_images"], tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_train_end_to_end_on_synthetic_data(cache):
    acc = train(
        epochs=8, batch_size=32, lr=5e-3, hidden=32, seed=0, cache_dir=str(cache), verify_data=False
    )
    assert acc >= 0.9


def test_train_cnn_float32_with_scheduler_and_save(cache, tmp_path):
    import minitorch

    out = tmp_path / "cnn.npz"
    acc = train(
        epochs=3,
        batch_size=32,
        lr=5e-3,
        hidden=16,
        seed=0,
        cache_dir=str(cache),
        model="cnn",
        optimizer="adamw",
        scheduler="cosine",
        dtype="float32",
        save_path=str(out),
        verify_data=False,
    )
    assert acc >= 0.8
    assert minitorch.get_default_dtype() == np.float64  # dtype global restaurado
    state = minitorch.load(out)
    assert state["features.0.weight"].shape == (8, 1, 3, 3)
    assert state["features.0.weight"].dtype == np.float32


def test_main_cli_runs_without_gate_on_subset(cache, capsys):
    from minitorch.train_mnist import main

    main(
        [
            "--epochs", "1", "--hidden", "16", "--max-train", "64", "--max-test", "32",
            "--cache-dir", str(cache), "--no-verify", "--optimizer", "sgd", "--lr", "0.05",
        ]
    )  # fmt: skip
    assert "Acurácia final" in capsys.readouterr().out
