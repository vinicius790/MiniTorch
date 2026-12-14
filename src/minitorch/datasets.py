"""Datasets sintéticos (sem rede) para exemplos e testes, e atalho para o MNIST.

Todas as funções devolvem arrays NumPy (X float64, y int64) e aceitam ``rng``
(ou ``seed``) para reprodutibilidade.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from minitorch.mnist_data import load_fashion_mnist, load_mnist

__all__ = [
    "make_moons",
    "make_circles",
    "make_spirals",
    "make_blobs",
    "make_regression",
    "make_sine_sequences",
    "make_shapes",
    "SHAPE_CLASSES",
    "make_sbm",
    "make_graph_classification",
    "load_mnist",
    "load_fashion_mnist",
]

Arrays = Tuple[np.ndarray, np.ndarray]


def _gen(rng: Optional[np.random.Generator], seed: Optional[int]) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng(seed)


def _shuffle(X: np.ndarray, y: np.ndarray, g: np.random.Generator) -> Arrays:
    perm = g.permutation(len(X))
    return X[perm], y[perm]


def make_moons(
    n_samples: int = 200,
    noise: float = 0.1,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> Arrays:
    """Duas meias-luas entrelaçadas (2 classes, 2 features)."""
    g = _gen(rng, seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    t_out = np.linspace(0, np.pi, n_out)
    t_in = np.linspace(0, np.pi, n_in)
    X = np.vstack(
        [
            np.column_stack([np.cos(t_out), np.sin(t_out)]),
            np.column_stack([1 - np.cos(t_in), 1 - np.sin(t_in) - 0.5]),
        ]
    )
    y = np.concatenate([np.zeros(n_out, dtype=np.int64), np.ones(n_in, dtype=np.int64)])
    X = X + noise * g.standard_normal(X.shape)
    return _shuffle(X, y, g)


def make_circles(
    n_samples: int = 200,
    noise: float = 0.05,
    factor: float = 0.5,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> Arrays:
    """Dois círculos concêntricos (classe 1 = círculo interno de raio ``factor``)."""
    if not 0 < factor < 1:
        raise ValueError(f"factor deve estar em (0, 1); recebeu {factor}")
    g = _gen(rng, seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out
    t_out = np.linspace(0, 2 * np.pi, n_out, endpoint=False)
    t_in = np.linspace(0, 2 * np.pi, n_in, endpoint=False)
    X = np.vstack(
        [
            np.column_stack([np.cos(t_out), np.sin(t_out)]),
            factor * np.column_stack([np.cos(t_in), np.sin(t_in)]),
        ]
    )
    y = np.concatenate([np.zeros(n_out, dtype=np.int64), np.ones(n_in, dtype=np.int64)])
    X = X + noise * g.standard_normal(X.shape)
    return _shuffle(X, y, g)


def make_spirals(
    n_samples: int = 300,
    n_classes: int = 3,
    noise: float = 0.2,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> Arrays:
    """Espirais entrelaçadas (clássico do CS231n) — não linearmente separáveis."""
    g = _gen(rng, seed)
    per = n_samples // n_classes
    X = np.zeros((per * n_classes, 2))
    y = np.zeros(per * n_classes, dtype=np.int64)
    for k in range(n_classes):
        idx = slice(per * k, per * (k + 1))
        r = np.linspace(0.0, 1.0, per)
        t = np.linspace(k * 4.0, (k + 1) * 4.0, per) + noise * g.standard_normal(per)
        X[idx] = np.column_stack([r * np.sin(t), r * np.cos(t)])
        y[idx] = k
    return _shuffle(X, y, g)


def make_blobs(
    n_samples: int = 300,
    centers: int = 3,
    n_features: int = 2,
    std: float = 1.0,
    box: Tuple[float, float] = (-8.0, 8.0),
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> Arrays:
    """Nuvens gaussianas isotrópicas ao redor de ``centers`` centros aleatórios."""
    g = _gen(rng, seed)
    c = g.uniform(box[0], box[1], size=(centers, n_features))
    y = np.arange(n_samples, dtype=np.int64) % centers
    X = c[y] + std * g.standard_normal((n_samples, n_features))
    return _shuffle(X, y, g)


def make_regression(
    n_samples: int = 100,
    n_features: int = 1,
    noise: float = 0.1,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Regressão linear y = X·w + b + ruído. Devolve (X, y (N, 1), w verdadeiro, b verdadeiro)."""
    g = _gen(rng, seed)
    X = g.uniform(-1.0, 1.0, size=(n_samples, n_features))
    w = g.uniform(-3.0, 3.0, size=n_features)
    b = float(g.uniform(-1.0, 1.0))
    y = X @ w + b + noise * g.standard_normal(n_samples)
    return X, y[:, None], w, b


def make_sine_sequences(
    n_sequences: int = 200,
    seq_len: int = 20,
    noise: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> Arrays:
    """Janelas de senoides com fase/frequência aleatórias.

    Devolve X (N, T, 1) e y (N, 1) = próximo valor da série (previsão 1 passo à frente).
    """
    g = _gen(rng, seed)
    phase = g.uniform(0, 2 * np.pi, size=(n_sequences, 1))
    freq = g.uniform(0.5, 1.5, size=(n_sequences, 1))
    t = np.arange(seq_len + 1)[None, :] * 0.3
    series = np.sin(freq * t + phase) + noise * g.standard_normal((n_sequences, seq_len + 1))
    return series[:, :seq_len, None], series[:, seq_len:]


SHAPE_CLASSES = ("quadrado", "cruz", "anel")


def make_shapes(
    n_samples: int = 300,
    size: int = 12,
    noise: float = 0.05,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> Arrays:
    """Imagens (N, 1, size, size) em [0, 1] de três formas — quadrado (contorno), cruz e
    anel — com posição e tamanho aleatórios: um "mini-MNIST" offline para CNNs.

    Classes em ``SHAPE_CLASSES``.
    """
    if size < 8:
        raise ValueError(f"size deve ser >= 8; recebeu {size}")
    g = _gen(rng, seed)
    X = np.zeros((n_samples, 1, size, size))
    y = np.arange(n_samples, dtype=np.int64) % 3
    rows, cols = np.mgrid[0:size, 0:size]
    for i, label in enumerate(y):
        img = X[i, 0]
        if label == 0:  # contorno de quadrado
            side = int(g.integers(size // 3, size - 2))
            r0, c0 = (int(v) for v in g.integers(0, size - side, size=2))
            img[r0 : r0 + side, [c0, c0 + side - 1]] = 1.0
            img[[r0, r0 + side - 1], c0 : c0 + side] = 1.0
        elif label == 1:  # cruz
            arm = int(g.integers(2, size // 2 - 1))
            r, c = (int(v) for v in g.integers(arm, size - arm, size=2))
            img[r, c - arm : c + arm + 1] = 1.0
            img[r - arm : r + arm + 1, c] = 1.0
        else:  # anel
            radius = g.uniform(2.0, size / 2 - 1.5)
            cr, cc = g.uniform(radius, size - 1 - radius, size=2)
            dist = np.sqrt((rows - cr) ** 2 + (cols - cc) ** 2)
            img[np.abs(dist - radius) < 0.7] = 1.0
    X = np.clip(X + noise * g.standard_normal(X.shape), 0.0, 1.0)
    return _shuffle(X, y, g)


def make_sbm(
    block_sizes: Tuple[int, ...] = (40, 40, 40),
    p_in: float = 0.25,
    p_out: float = 0.02,
    feature_dim: int = 8,
    feature_noise: float = 1.0,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grafo de **blocos estocásticos**: nós da mesma comunidade se ligam com
    probabilidade ``p_in`` e de comunidades diferentes com ``p_out``.

    Devolve ``(X, edge_index, y)``: atributos (N, feature_dim) = centro da classe
    + ruído (fracos sozinhos; a estrutura do grafo ajuda), arestas não direcionadas
    nos dois sentidos (2, E) e rótulos (N,). Benchmark clássico para GNNs.
    """
    if not 0.0 <= p_out <= 1.0 or not 0.0 <= p_in <= 1.0:
        raise ValueError("p_in e p_out devem estar em [0, 1]")
    g = _gen(rng, seed)
    y = np.repeat(np.arange(len(block_sizes)), block_sizes).astype(np.int64)
    n = y.size
    probs = np.where(y[:, None] == y[None, :], p_in, p_out)
    upper = np.triu(g.random((n, n)) < probs, k=1)
    src, dst = np.nonzero(upper)
    edge_index = np.concatenate([np.stack([src, dst]), np.stack([dst, src])], axis=1).astype(
        np.int64
    )
    centers = g.normal(size=(len(block_sizes), feature_dim))
    X = centers[y] + feature_noise * g.standard_normal((n, feature_dim))
    return X, edge_index, y


def make_graph_classification(
    n_graphs: int = 200,
    min_nodes: int = 6,
    max_nodes: int = 14,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Grafos pequenos de três famílias — **ciclo** (0), **estrela** (1) e
    **caminho** (2) — com atributo constante 1 em todo nó: só a estrutura distingue
    as classes (pede agregação por soma, como na GIN).

    Devolve ``(grafos, y)`` com ``grafos[i] = (x (n_i, 1), edge_index (2, E_i))``.
    """
    if min_nodes < 4 or max_nodes < min_nodes:
        raise ValueError("exige 4 <= min_nodes <= max_nodes")
    g = _gen(rng, seed)
    graphs: List[Tuple[np.ndarray, np.ndarray]] = []
    y = np.arange(n_graphs, dtype=np.int64) % 3
    for label in y:
        k = int(g.integers(min_nodes, max_nodes + 1))
        nodes = np.arange(k)
        if label == 0:
            src, dst = nodes, np.roll(nodes, -1)
        elif label == 1:
            src, dst = np.zeros(k - 1, dtype=np.int64), nodes[1:]
        else:
            src, dst = nodes[:-1], nodes[1:]
        perm = g.permutation(k)  # numeração aleatória dos nós
        src, dst = perm[src], perm[dst]
        ei = np.concatenate([np.stack([src, dst]), np.stack([dst, src])], axis=1).astype(np.int64)
        graphs.append((np.ones((k, 1)), ei))
    order = g.permutation(n_graphs)
    return [graphs[i] for i in order], y[order]
