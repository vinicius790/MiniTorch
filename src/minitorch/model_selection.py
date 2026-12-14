"""Validadores de partições para avaliação robusta de modelos.

Inclui K-Fold, estratificação, separação temporal e separação por grupos. O módulo
não depende de scikit-learn; os índices retornados são ``numpy.ndarray[int64]``.
"""

from __future__ import annotations

from typing import Any, Iterator, Optional

import numpy as np

__all__ = ["KFold", "StratifiedKFold", "GroupKFold", "TimeSeriesSplit"]


def _n_samples(x: Any) -> int:
    if isinstance(x, (bool, np.bool_)):
        raise TypeError("X não pode ser booleano")
    if isinstance(x, (int, np.integer)):
        n = int(x)
    else:
        try:
            n = len(x)
        except TypeError as exc:
            raise TypeError("X deve ter len() ou ser um inteiro") from exc
    if n < 1:
        raise ValueError("X deve conter ao menos uma amostra")
    return n


def _check_splits(n_splits: int, n_samples: int) -> None:
    if isinstance(n_splits, bool) or not isinstance(n_splits, (int, np.integer)):
        raise TypeError("n_splits deve ser inteiro")
    if n_splits < 2:
        raise ValueError("n_splits deve ser >= 2")
    if n_splits > n_samples:
        raise ValueError(f"n_splits={n_splits} excede o número de amostras ({n_samples})")


class KFold:
    """Divide amostras em ``n_splits`` folds sem sobreposição.

    Cada amostra aparece exatamente uma vez em um conjunto de validação. Quando
    ``shuffle=True``, a permutação é reproduzível com ``random_state``.
    """

    def __init__(
        self, n_splits: int = 5, *, shuffle: bool = False, random_state: Optional[int] = None
    ) -> None:
        self.n_splits = n_splits
        self.shuffle = bool(shuffle)
        self.random_state = random_state

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = _n_samples(X)
        _check_splits(self.n_splits, n)
        indices = np.arange(n, dtype=np.int64)
        if self.shuffle:
            np.random.default_rng(self.random_state).shuffle(indices)
        folds = np.array_split(indices, self.n_splits)
        for fold in range(self.n_splits):
            valid = np.asarray(folds[fold], dtype=np.int64)
            train = np.concatenate([part for i, part in enumerate(folds) if i != fold])
            yield train.copy(), valid.copy()

    def __repr__(self) -> str:
        return f"KFold(n_splits={self.n_splits}, shuffle={self.shuffle})"


class StratifiedKFold(KFold):
    """K-Fold que preserva aproximadamente a proporção de cada classe.

    Cada classe precisa possuir ao menos ``n_splits`` amostras. Essa restrição
    evita folds sem exemplos de uma classe, situação que pode tornar métricas
    como ROC-AUC indefinidas.
    """

    def split(self, X: Any, y: Any, groups: Any = None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = _n_samples(X)
        _check_splits(self.n_splits, n)
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != n:
            raise ValueError(f"y deve ser unidimensional e ter {n} rótulos")
        if np.issubdtype(labels.dtype, np.inexact) and not np.isfinite(labels).all():
            raise ValueError("y não pode conter rótulos NaN ou infinitos")
        classes, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
        if np.any(counts < self.n_splits):
            rare = classes[np.flatnonzero(counts < self.n_splits)]
            raise ValueError(
                "cada classe precisa ter ao menos n_splits amostras; classes insuficientes: "
                f"{rare.tolist()}"
            )
        rng = np.random.default_rng(self.random_state)
        # Calcula quotas por classe em rodízio, evitando concentrar todos os
        # restos de divisão no mesmo fold (ex.: 10 amostras de cada uma de 3 classes).
        ordered = np.sort(inverse)
        allocation = np.asarray(
            [np.bincount(ordered[fold:: self.n_splits], minlength=len(classes))
             for fold in range(self.n_splits)],
            dtype=np.int64,
        )
        buckets: list[list[np.ndarray]] = [[] for _ in range(self.n_splits)]
        for class_id in range(len(classes)):
            indices = np.flatnonzero(inverse == class_id).astype(np.int64)
            if self.shuffle:
                rng.shuffle(indices)
            cursor = 0
            for fold in range(self.n_splits):
                take = int(allocation[fold, class_id])
                buckets[fold].append(indices[cursor : cursor + take])
                cursor += take
        folds = [np.sort(np.concatenate(parts)) for parts in buckets]
        if self.shuffle:
            for part in folds:
                rng.shuffle(part)
        for fold in range(self.n_splits):
            valid = folds[fold]
            train = np.concatenate([part for i, part in enumerate(folds) if i != fold])
            yield train.copy(), valid.copy()

    def __repr__(self) -> str:
        return f"StratifiedKFold(n_splits={self.n_splits}, shuffle={self.shuffle})"


class GroupKFold:
    """K-Fold que mantém todas as amostras de um mesmo grupo no mesmo fold.

    Os grupos maiores são distribuídos primeiro para equilibrar o número de
    amostras. O algoritmo é determinístico e não mistura grupos entre treino e
    validação.
    """

    def __init__(self, n_splits: int = 5) -> None:
        self.n_splits = n_splits

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = _n_samples(X)
        _check_splits(self.n_splits, n)
        if groups is None:
            raise ValueError("groups é obrigatório para GroupKFold")
        group_arr = np.asarray(groups)
        if group_arr.ndim != 1 or len(group_arr) != n:
            raise ValueError(f"groups deve ser unidimensional e ter {n} itens")
        if np.issubdtype(group_arr.dtype, np.inexact) and not np.isfinite(group_arr).all():
            raise ValueError("groups não pode conter NaN ou infinitos")
        try:
            unique, inverse, counts = np.unique(
                group_arr, return_inverse=True, return_counts=True
            )
        except TypeError as exc:
            raise ValueError("groups deve conter identificadores comparáveis") from exc
        if len(unique) < self.n_splits:
            raise ValueError("número de grupos distintos deve ser >= n_splits")
        order = np.argsort(-counts, kind="stable")
        fold_groups: list[list[int]] = [[] for _ in range(self.n_splits)]
        fold_sizes = np.zeros(self.n_splits, dtype=np.int64)
        for group_id in order:
            target = int(np.argmin(fold_sizes))
            fold_groups[target].append(int(group_id))
            fold_sizes[target] += counts[group_id]
        folds = [np.flatnonzero(np.isin(inverse, group_ids)) for group_ids in fold_groups]
        for fold in range(self.n_splits):
            valid = np.asarray(folds[fold], dtype=np.int64)
            train = np.concatenate([part for i, part in enumerate(folds) if i != fold])
            yield train.copy(), valid.copy()

    def __repr__(self) -> str:
        return f"GroupKFold(n_splits={self.n_splits})"


class TimeSeriesSplit:
    """Validação temporal expansiva; nunca treina em amostras posteriores ao teste.

    ``gap`` remove observações imediatamente anteriores à janela de teste. É útil
    para reduzir vazamento por janelas sobrepostas em séries temporais.
    """

    def __init__(
        self,
        n_splits: int = 5,
        *,
        test_size: Optional[int] = None,
        gap: int = 0,
        max_train_size: Optional[int] = None,
    ) -> None:
        self.n_splits = n_splits
        self.test_size = test_size
        self.gap = gap
        self.max_train_size = max_train_size
        if isinstance(gap, bool) or not isinstance(gap, (int, np.integer)) or gap < 0:
            raise ValueError("gap deve ser inteiro >= 0")
        if test_size is not None and (
            isinstance(test_size, bool)
            or not isinstance(test_size, (int, np.integer))
            or test_size < 1
        ):
            raise ValueError("test_size deve ser inteiro >= 1")
        if max_train_size is not None and (
            isinstance(max_train_size, bool)
            or not isinstance(max_train_size, (int, np.integer))
            or max_train_size < 1
        ):
            raise ValueError("max_train_size deve ser inteiro >= 1")

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = _n_samples(X)
        _check_splits(self.n_splits, n)
        test_size = self.test_size or n // (self.n_splits + 1)
        if test_size < 1:
            raise ValueError(
                f"amostras insuficientes para {self.n_splits} splits (test_size = 0); "
                "informe test_size explicitamente"
            )
        first_test = n - self.n_splits * test_size
        if first_test - self.gap < 1:
            raise ValueError("não há amostras suficientes antes das janelas de teste/gap")
        for fold in range(self.n_splits):
            test_start = first_test + fold * test_size
            test_end = min(test_start + test_size, n)
            train_end = test_start - self.gap
            train_start = 0 if self.max_train_size is None else max(
                0, train_end - self.max_train_size
            )
            yield (
                np.arange(train_start, train_end, dtype=np.int64),
                np.arange(test_start, test_end, dtype=np.int64),
            )

    def __repr__(self) -> str:
        return (
            f"TimeSeriesSplit(n_splits={self.n_splits}, test_size={self.test_size}, "
            f"gap={self.gap}, max_train_size={self.max_train_size})"
        )
