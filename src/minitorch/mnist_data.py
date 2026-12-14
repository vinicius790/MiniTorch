"""Download, verificação (SHA-256) e parse do MNIST / Fashion-MNIST em formato IDX.

Sem pandas, OpenML, sklearn ou torchvision: só ``urllib`` + ``gzip`` + NumPy.
Downloads são atômicos (arquivo ``.part`` + rename) e conferidos por SHA-256;
arquivos corrompidos no cache são apagados e baixados de novo uma vez.
"""

from __future__ import annotations

import gzip
import hashlib
import shutil
import struct
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, TypeVar, Union

import numpy as np

__all__ = ["load_mnist", "load_fashion_mnist", "DATASETS", "FASHION_MNIST_CLASSES"]

# Mirror estável do MNIST (Google CVDF) — mantido como _BASE por compatibilidade
_BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

#: base de download e SHA-256 de cada arquivo (conferidos em 2026-11-06; os MD5 do
#: Fashion-MNIST batem com os publicados no repositório oficial da Zalando)
DATASETS: Dict[str, Dict[str, object]] = {
    "mnist": {
        "base": _BASE,
        "sha256": {
            "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
            "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
            "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
            "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
        },
    },
    "fashion-mnist": {
        "base": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        "sha256": {
            "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
            "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
            "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
            "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
        },
    },
}

FASHION_MNIST_CLASSES = (
    "camiseta/top",
    "calça",
    "pulôver",
    "vestido",
    "casaco",
    "sandália",
    "camisa",
    "tênis",
    "bolsa",
    "bota",
)

T = TypeVar("T")
Arrays = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(name: str, dest: Path, base: str = _BASE, sha256: Optional[str] = None) -> Path:
    """Baixa ``base + name`` para ``dest`` (reaproveita o cache). Escrita atômica:
    um download interrompido ou com checksum errado nunca fica no cache."""
    url = base + name
    path = dest / name
    if path.exists() and path.stat().st_size > 0:
        return path
    dest.mkdir(parents=True, exist_ok=True)
    print(f"  baixando {name} ...")
    part = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as f:
            shutil.copyfileobj(resp, f)
        if sha256 is not None and _sha256(part) != sha256:
            raise ValueError(f"{name}: SHA-256 do download não confere (arquivo corrompido?)")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return path


def _read_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        header = f.read(16)
        if len(header) < 16:
            raise ValueError(f"{path.name}: cabeçalho de imagens truncado")
        magic, n, rows, cols = struct.unpack(">IIII", header)
        if magic != 2051:
            raise ValueError(f"{path.name}: magic number inválido para imagens ({magic})")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    if data.size != n * rows * cols:
        raise ValueError(f"{path.name}: esperado {n * rows * cols} bytes, lidos {data.size}")
    return data.reshape(n, rows * cols).astype(np.float64)


def _read_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        header = f.read(8)
        if len(header) < 8:
            raise ValueError(f"{path.name}: cabeçalho de rótulos truncado")
        magic, n = struct.unpack(">II", header)
        if magic != 2049:
            raise ValueError(f"{path.name}: magic number inválido para rótulos ({magic})")
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    if labels.size != n:
        raise ValueError(f"{path.name}: esperado {n} rótulos, lidos {labels.size}")
    return labels.astype(np.int64)


def _load(
    name: str,
    cache: Path,
    reader: Callable[[Path], T],
    base: str = _BASE,
    sha256: Optional[str] = None,
) -> T:
    """Lê um arquivo do cache; se estiver corrompido (parse ou checksum), apaga e
    baixa de novo (uma vez)."""
    path = _download(name, cache, base, sha256)
    try:
        if sha256 is not None and _sha256(path) != sha256:
            raise ValueError(f"{name}: SHA-256 do cache não confere")
        return reader(path)
    except (OSError, EOFError, ValueError, struct.error):
        print(f"  {name} corrompido no cache; baixando novamente ...")
        path.unlink(missing_ok=True)
        return reader(_download(name, cache, base, sha256))


def _load_dataset(
    dataset: str,
    cache_dir: Optional[Union[str, Path]],
    max_train: Optional[int],
    max_test: Optional[int],
    verify: bool,
) -> Arrays:
    spec = DATASETS[dataset]
    base = str(spec["base"])
    hashes: Dict[str, str] = spec["sha256"]  # type: ignore[assignment]
    cache = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "minitorch" / dataset
    print(f"Carregando {dataset} (IDX) em {cache} ...")

    def get(key: str, reader: Callable[[Path], np.ndarray]) -> np.ndarray:
        name = _FILES[key]
        return _load(name, cache, reader, base, hashes[name] if verify else None)

    X_train = get("train_images", _read_images) / 255.0
    y_train = get("train_labels", _read_labels)
    X_test = get("test_images", _read_images) / 255.0
    y_test = get("test_labels", _read_labels)
    if max_train is not None:
        X_train, y_train = X_train[:max_train], y_train[:max_train]
    if max_test is not None:
        X_test, y_test = X_test[:max_test], y_test[:max_test]
    return X_train, y_train, X_test, y_test


def load_mnist(
    cache_dir: Optional[Union[str, Path]] = None,
    max_train: Optional[int] = None,
    max_test: Optional[int] = None,
    verify: bool = True,
) -> Arrays:
    """
    Retorna X_train, y_train, X_test, y_test do MNIST, com X normalizado em [0, 1].
    X shape: (N, 784). ``verify=False`` desliga a checagem SHA-256 (dados próprios).
    """
    return _load_dataset("mnist", cache_dir, max_train, max_test, verify)


def load_fashion_mnist(
    cache_dir: Optional[Union[str, Path]] = None,
    max_train: Optional[int] = None,
    max_test: Optional[int] = None,
    verify: bool = True,
) -> Arrays:
    """Mesmo formato do MNIST, com 10 classes de roupas (ver ``FASHION_MNIST_CLASSES``)."""
    return _load_dataset("fashion-mnist", cache_dir, max_train, max_test, verify)
