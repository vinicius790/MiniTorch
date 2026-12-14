import numpy as np
import pytest

from minitorch.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit


def _all_valid_indices(splitter, x, y=None, groups=None):
    folds = list(splitter.split(x, y, groups))
    valid = np.concatenate([test for _, test in folds])
    return folds, valid


def test_kfold_partitions_every_sample_once_and_is_deterministic():
    x = np.arange(23)
    splitter = KFold(5, shuffle=True, random_state=19)
    first, valid = _all_valid_indices(splitter, x)
    second = list(splitter.split(x))
    assert np.array_equal(np.sort(valid), np.arange(len(x)))
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(first, second))
    assert max(len(test) for _, test in first) - min(len(test) for _, test in first) <= 1
    for train, test in first:
        assert not np.intersect1d(train, test).size


def test_stratified_kfold_preserves_class_distribution_and_sizes():
    y = np.repeat(np.arange(3), 10)
    folds, valid = _all_valid_indices(StratifiedKFold(3, shuffle=True, random_state=8), y, y)
    assert sorted(len(test) for _, test in folds) == [10, 10, 10]
    for _, test in folds:
        counts = np.bincount(y[test], minlength=3)
        assert counts.max() - counts.min() <= 1
    assert np.array_equal(np.sort(valid), np.arange(len(y)))


def test_stratified_kfold_rejects_rare_classes_and_bad_labels():
    with pytest.raises(ValueError, match="ao menos n_splits"):
        list(StratifiedKFold(3).split(np.arange(5), np.array([0, 0, 0, 1, 1])))
    with pytest.raises(ValueError, match="unidimensional"):
        list(StratifiedKFold(2).split(np.arange(4), np.zeros((4, 1))))


def test_group_kfold_never_splits_groups():
    groups = np.repeat(np.arange(8), [1, 2, 3, 4, 1, 2, 3, 4])
    folds = list(GroupKFold(4).split(np.arange(len(groups)), groups=groups))
    for train, test in folds:
        assert not set(groups[train]).intersection(set(groups[test]))
    assert np.array_equal(
        np.sort(np.concatenate([test for _, test in folds])), np.arange(len(groups))
    )


def test_group_kfold_requires_enough_groups():
    with pytest.raises(ValueError, match="grupos distintos"):
        list(GroupKFold(3).split(np.arange(4), groups=np.array([1, 1, 2, 2])))


def test_timeseries_split_respects_order_gap_and_max_train_size():
    x = np.arange(30)
    folds = list(TimeSeriesSplit(3, test_size=4, gap=2, max_train_size=6).split(x))
    assert len(folds) == 3
    for train, test in folds:
        assert train[-1] + 2 < test[0]
        assert len(train) <= 6
        assert np.all(train < test[0])
        assert np.all(np.diff(test) == 1)


def test_timeseries_split_rejects_impossible_gap():
    with pytest.raises(ValueError, match="amostras suficientes"):
        list(TimeSeriesSplit(4, test_size=4, gap=5).split(np.arange(20)))


def test_splitters_validate_fold_configuration():
    with pytest.raises(ValueError, match="n_splits"):
        list(KFold(1).split(np.arange(5)))
    with pytest.raises(ValueError, match="excede"):
        list(KFold(8).split(np.arange(5)))


def test_splitters_reject_boolean_sample_counts_and_nonfinite_labels_or_groups():
    with pytest.raises(TypeError, match="booleano"):
        list(KFold(2).split(True))
    with pytest.raises(ValueError, match="NaN"):
        list(StratifiedKFold(2).split(np.arange(4), np.array([0.0, 0.0, np.nan, 1.0])))
    with pytest.raises(ValueError, match="NaN"):
        list(GroupKFold(2).split(np.arange(4), groups=np.array([0.0, 1.0, np.nan, 2.0])))


def test_timeseries_split_rejects_fractional_configuration():
    with pytest.raises(ValueError, match="inteiro"):
        TimeSeriesSplit(gap=1.5)
    with pytest.raises(ValueError, match="inteiro"):
        TimeSeriesSplit(test_size=2.5)
    with pytest.raises(ValueError, match="inteiro"):
        TimeSeriesSplit(max_train_size=3.5)
