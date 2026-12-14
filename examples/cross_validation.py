#!/usr/bin/env python3
"""Demonstra KFold, StratifiedKFold, GroupKFold e TimeSeriesSplit."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minitorch.model_selection import (  # noqa: E402
    GroupKFold,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
)


def main() -> None:
    x = np.arange(60)
    labels = np.repeat([0, 1, 2], 20)
    stratified = StratifiedKFold(n_splits=4, shuffle=True, random_state=10)
    for train_idx, valid_idx in stratified.split(x, labels):
        assert not np.intersect1d(train_idx, valid_idx).size
        print("stratified", len(train_idx), len(valid_idx), np.bincount(labels[valid_idx]))

    groups = np.repeat(np.arange(12), 5)
    for train_idx, valid_idx in GroupKFold(3).split(x, groups=groups):
        assert set(groups[train_idx]).isdisjoint(set(groups[valid_idx]))
    print("group isolation: OK")

    for train_idx, valid_idx in TimeSeriesSplit(n_splits=3, test_size=10, gap=2).split(60):
        assert train_idx.max() < valid_idx.min() - 1
    print("time ordering and gap: OK")
    assert sum(len(valid) for _, valid in KFold(5).split(x)) == len(x)


if __name__ == "__main__":
    main()
