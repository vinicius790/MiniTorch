"""Samplers, transforms, TransformDataset e o Trainer com seus callbacks."""

from __future__ import annotations

import csv

import numpy as np
import pytest

import minitorch as mt
from minitorch import data, metrics, nn, optim
from minitorch import transforms as T
from minitorch.training import (
    Callback,
    CSVLogger,
    EarlyStopping,
    History,
    LambdaCallback,
    LRSchedulerCallback,
    ModelCheckpoint,
    ProgressPrinter,
    SVGReport,
    Trainer,
)


# ----------------------------------------------------------------- samplers
def test_samplers_and_batch_sampler():
    ds = data.TensorDataset(np.arange(10.0))
    assert list(data.SequentialSampler(ds)) == list(range(10))
    perm = list(data.RandomSampler(ds, seed=0))
    assert sorted(perm) == list(range(10)) and perm != list(range(10))
    rep = list(data.RandomSampler(ds, replacement=True, num_samples=25, seed=1))
    assert len(rep) == 25 and max(rep) < 10
    sub = list(data.SubsetRandomSampler([7, 8, 9], seed=2))
    assert sorted(sub) == [7, 8, 9]
    w = list(data.WeightedRandomSampler([0, 0, 1.0], num_samples=5, seed=3))
    assert w == [2] * 5
    bs = data.BatchSampler(range(7), 3, drop_last=False)
    assert list(bs) == [[0, 1, 2], [3, 4, 5], [6]] and len(bs) == 3
    assert len(data.BatchSampler(range(7), 3, drop_last=True)) == 2
    with pytest.raises(ValueError):
        data.RandomSampler(ds, num_samples=20)
    with pytest.raises(ValueError):
        data.WeightedRandomSampler([-1.0, 2.0], 2)
    with pytest.raises(ValueError):
        data.BatchSampler(range(3), 0, False)


def test_dataloader_with_samplers():
    ds = data.TensorDataset(np.arange(10.0), np.arange(10))
    loader = data.DataLoader(ds, batch_size=4, sampler=data.SubsetRandomSampler([1, 3, 5], seed=0))
    (xb, yb) = next(iter(loader))
    assert sorted(yb.tolist()) == [1.0, 3.0, 5.0] and len(loader) == 1
    bl = data.DataLoader(ds, batch_sampler=data.BatchSampler([9, 8, 7, 6], 2, False))
    assert [b[1].tolist() for b in bl] == [[9.0, 8.0], [7.0, 6.0]] and len(bl) == 2
    balanced = data.DataLoader(
        ds, batch_size=50, sampler=data.WeightedRandomSampler(np.r_[np.ones(9), 9.0], 200, seed=1)
    )
    labels = np.concatenate([b[1].data for b in balanced])
    assert 0.4 < (labels == 9).mean() < 0.6  # o item raro é sobreamostrado
    with pytest.raises(ValueError):
        data.DataLoader(ds, shuffle=True, sampler=data.SequentialSampler(ds))
    with pytest.raises(ValueError):
        data.DataLoader(ds, sampler=data.SequentialSampler(ds), batch_sampler=bl.batch_sampler)


# --------------------------------------------------------------- transforms
def test_transforms_are_correct_and_reproducible():
    img = np.arange(16.0).reshape(1, 4, 4)
    assert np.allclose(T.RandomHorizontalFlip(p=1.0)(img), img[..., ::-1])
    assert np.allclose(T.RandomVerticalFlip(p=1.0)(img), img[:, ::-1, :])
    assert np.allclose(T.RandomHorizontalFlip(p=0.0)(img), img)  # p=0 não inverte
    crop = T.RandomCrop(4, padding=1, rng=np.random.default_rng(0))(img)
    assert crop.shape == (1, 4, 4)
    norm = T.Normalize([1.0], [2.0])(img)
    assert np.allclose(norm, (img - 1) / 2)
    assert np.allclose(T.Normalize(0.5, 0.5)(np.ones(3)), 1.0)
    rot = T.RandomRotation90(rng=np.random.default_rng(1))(img)
    assert sorted(rot.ravel()) == sorted(img.ravel())
    er = T.RandomErasing(p=1.0, scale=(0.25, 0.25), rng=np.random.default_rng(2))(np.ones((4, 4)))
    assert (er == 0).sum() == 4
    noisy = T.GaussianNoise(0.0)(img)
    assert np.allclose(noisy, img)
    pipe = T.Compose([T.Reshape((1, 4, 4)), T.Lambda(lambda x: x * 2)])
    assert pipe(np.ones(16)).shape == (1, 4, 4) and "Reshape" in repr(pipe)
    a = T.Compose([T.RandomCrop(3, rng=np.random.default_rng(5))])(img)
    b = T.Compose([T.RandomCrop(3, rng=np.random.default_rng(5))])(img)
    assert np.allclose(a, b)
    for bad in (
        lambda: T.Normalize(0.0, 0.0),
        lambda: T.RandomHorizontalFlip(p=2),
        lambda: T.RandomCrop(0),
        lambda: T.GaussianNoise(-1),
        lambda: T.RandomErasing(scale=(0.5, 0.1)),
        lambda: T.RandomCrop(9)(img),
        lambda: T.RandomRotation90()(np.zeros((2, 3))),
    ):
        with pytest.raises(ValueError):
            bad()


def test_transform_dataset_applies_per_sample():
    base = data.TensorDataset(np.ones((4, 3)), np.arange(4))
    ds = data.TransformDataset(base, transform=lambda x: x * 10, target_transform=lambda y: y + 1)
    x, y = ds[2]
    assert np.allclose(x, 10) and y == 3 and len(ds) == 4
    xb, yb = next(iter(data.DataLoader(ds, batch_size=4)))
    assert np.allclose(xb.data, 10) and yb.tolist() == [1.0, 2.0, 3.0, 4.0]
    plain = data.TransformDataset([np.zeros(2), np.ones(2)], transform=lambda v: v + 1)
    assert np.allclose(plain[1], 2.0)


# ------------------------------------------------------------------ Trainer
def _setup(seed=0, n=400):
    X, y = mt.datasets.make_moons(n_samples=n, noise=0.1, seed=seed)
    tr, va = data.random_split(data.TensorDataset(X, y), [0.75, 0.25], seed=seed)
    model = nn.Sequential(
        nn.Linear(2, 32, rng=np.random.default_rng(seed)),
        nn.Tanh(),
        nn.Linear(32, 2, rng=np.random.default_rng(seed + 1)),
    )
    train_loader = data.DataLoader(tr, batch_size=32, shuffle=True, seed=seed)
    val_loader = data.DataLoader(va, batch_size=128)
    return model, train_loader, val_loader


def test_trainer_fit_evaluate_predict():
    model, tl, vl = _setup()
    trainer = Trainer(model, optim.Adam(model.parameters(), lr=0.02), nn.CrossEntropyLoss(),
                      metrics={"acc": metrics.accuracy})  # fmt: skip
    hist = trainer.fit(tl, epochs=15, val_loader=vl)
    assert set(hist.history) == {"loss", "acc", "val_loss", "val_acc", "lr"}
    assert len(hist["loss"]) == 15 and hist["loss"][-1] < hist["loss"][0]
    assert hist["val_acc"][-1] >= 0.95
    epoch, best = hist.best("val_acc", mode="max")
    assert best == max(hist["val_acc"]) and 1 <= epoch <= 15
    res = trainer.evaluate(vl)
    assert np.isclose(res["acc"], hist["val_acc"][-1])
    preds = trainer.predict(vl)
    assert preds.shape == (100, 2)
    assert trainer.predict(np.zeros((5, 2)), batch_size=2).shape == (5, 2)
    assert trainer.global_step == 15 * len(tl) and model.training


def test_gradient_accumulation_equals_bigger_batch():
    X = np.random.default_rng(0).standard_normal((8, 3))
    y = np.random.default_rng(1).standard_normal((8, 1))
    ds = data.TensorDataset(X, y)

    def run(batch, accum):
        model = nn.Linear(3, 1, rng=np.random.default_rng(2))
        tr = Trainer(model, optim.SGD(model.parameters(), lr=0.1), nn.MSELoss(),
                     accumulation_steps=accum)  # fmt: skip
        tr.fit(data.DataLoader(ds, batch_size=batch), epochs=1)
        return model.weight.data.copy()

    assert np.allclose(run(8, 1), run(4, 2))  # 2 lotes de 4 acumulados = 1 lote de 8


def test_gradient_accumulation_weights_uneven_final_batch():
    # Um lote efetivo de 5 amostras deve equivaler a 2 + 2 + 1, mesmo
    # quando o último lote é menor que os anteriores.
    X = np.random.default_rng(10).standard_normal((5, 3))
    y = np.random.default_rng(11).standard_normal((5, 1))
    ds = data.TensorDataset(X, y)

    def run(batch, accum):
        model = nn.Linear(3, 1, rng=np.random.default_rng(12))
        trainer = Trainer(
            model,
            optim.SGD(model.parameters(), lr=0.1),
            nn.MSELoss(),
            accumulation_steps=accum,
        )
        trainer.fit(data.DataLoader(ds, batch_size=batch), epochs=1)
        return model.weight.data.copy(), model.bias.data.copy()

    full = run(5, 1)
    accumulated = run(2, 3)
    assert np.allclose(full[0], accumulated[0], rtol=1e-6, atol=1e-7)
    assert np.allclose(full[1], accumulated[1], rtol=1e-6, atol=1e-7)


def test_early_stopping_restores_best_weights():
    model, tl, vl = _setup()
    snapshots = {}
    fake = iter([0.5, 0.4, 0.45, 0.46, 0.47, 0.48, 0.2])  # piora após a época 2

    class FakeMetric(Callback):
        def on_epoch_end(self, trainer, epoch, logs):
            logs["custom"] = next(fake)
            snapshots[epoch] = trainer.model.state_dict()

    es = EarlyStopping("custom", mode="min", patience=3)
    trainer = Trainer(model, optim.SGD(model.parameters(), lr=0.1), nn.CrossEntropyLoss(),
                      callbacks=[FakeMetric(), es])  # fmt: skip
    hist = trainer.fit(tl, epochs=10)
    assert es.stopped_epoch == 5 and len(hist["loss"]) == 5 and es.best_epoch == 2
    final = model.state_dict()
    assert all(np.allclose(final[k], snapshots[2][k]) for k in final)  # pesos da época 2
    with pytest.raises(KeyError):
        Trainer(model, optim.SGD(model.parameters()), nn.CrossEntropyLoss(),
                callbacks=[EarlyStopping("nao_existe")]).fit(tl, epochs=1)  # fmt: skip


def test_checkpoint_csv_scheduler_and_printer(tmp_path):
    model, tl, vl = _setup()
    opt = optim.SGD(model.parameters(), lr=0.1)
    ckpt = ModelCheckpoint(tmp_path / "ck_{epoch:02d}.npz", monitor="val_acc", mode="max")
    full = ModelCheckpoint(tmp_path / "full.npz", save_best_only=False, include_optimizer=True)
    csv_path = tmp_path / "log.csv"
    lines = []
    sched = LRSchedulerCallback(optim.lr_scheduler.StepLR(opt, 1, gamma=0.5))
    trainer = Trainer(model, opt, nn.CrossEntropyLoss(), metrics={"acc": metrics.accuracy},
                      callbacks=[ckpt, full, CSVLogger(csv_path), sched,
                                 ProgressPrinter(every=2, printer=lines.append)])  # fmt: skip
    hist = trainer.fit(tl, epochs=4, val_loader=vl)
    assert hist["lr"] == [0.1, 0.05, 0.025, 0.0125]  # lr registrado antes do step da época
    assert ckpt.saved and ckpt.best_path.endswith(".npz")
    restored = mt.load(ckpt.best_path)
    assert set(restored) == set(model.state_dict())
    assert any(k.startswith("optim.") for k in mt.load(full.best_path))
    with open(csv_path, encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0][0] == "epoch" and len(rows) == 5 and "val_acc" in rows[0]
    assert len(lines) == 2 and lines[-1].startswith("época   4/4")


def test_plateau_and_batch_schedulers_and_lambda_callback():
    model, tl, vl = _setup()
    opt = optim.SGD(model.parameters(), lr=0.1)
    plateau = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=0)
    seen = []
    cb = LambdaCallback(on_epoch_end=lambda tr, e, logs: seen.append(e))
    Trainer(model, opt, nn.CrossEntropyLoss(), metrics={"acc": metrics.accuracy},
            callbacks=[LRSchedulerCallback(plateau, monitor="val_acc"), cb]).fit(tl, 3, vl)  # fmt: skip
    assert seen == [1, 2, 3]
    opt2 = optim.SGD(model.parameters(), lr=1.0)
    onecycle = optim.lr_scheduler.OneCycleLR(opt2, max_lr=1.0, total_steps=len(tl) * 2 + 1)
    Trainer(model, opt2, nn.CrossEntropyLoss(),
            callbacks=[LRSchedulerCallback(onecycle, interval="batch")]).fit(tl, 2)  # fmt: skip
    assert onecycle.last_epoch == len(tl) * 2
    with pytest.raises(ValueError):
        LRSchedulerCallback(plateau, interval="batch")
    with pytest.raises(ValueError):
        LRSchedulerCallback(onecycle, interval="step")


def test_trainer_validation_and_verbose(capsys):
    model, tl, vl = _setup(n=40)
    with pytest.raises(ValueError):
        Trainer(model, optim.SGD(model.parameters()), nn.MSELoss(), accumulation_steps=0)
    with pytest.raises(ValueError):
        Trainer(model, optim.SGD(model.parameters()), nn.MSELoss(), grad_clip_norm=0)
    tr = Trainer(model, optim.SGD(model.parameters(), lr=0.1), nn.CrossEntropyLoss(),
                 grad_clip_norm=0.5)  # fmt: skip
    tr.fit(tl, epochs=2, verbose=True)
    assert "época   2/2" in capsys.readouterr().out
    with pytest.raises(ValueError):
        tr.fit(tl, epochs=0)
    with pytest.raises(ValueError):
        tr.fit([np.zeros(2)], epochs=1)  # lote sem alvo
    with pytest.raises(ValueError):
        tr.evaluate([])
    with pytest.raises(ValueError):
        EarlyStopping(patience=0)
    with pytest.raises(ValueError):
        ModelCheckpoint("x.npz", mode="avg")
    with pytest.raises(ValueError):
        ProgressPrinter(every=0)
    h = History()
    with pytest.raises(ValueError):
        h.best("loss", mode="avg")


def test_dataloader_state_dict_restores_next_epoch_and_transform_rng(tmp_path):
    values = np.arange(24.0).reshape(8, 1, 3, 1)

    def make_loader(prefetch):
        aug = T.Compose(
            [
                T.RandomVerticalFlip(p=0.5, rng=np.random.default_rng(101)),
                T.GaussianNoise(0.1, rng=np.random.default_rng(102)),
            ]
        )
        ds = data.TransformDataset(data.TensorDataset(values), transform=aug)
        return data.DataLoader(ds, batch_size=3, shuffle=True, seed=103, prefetch=prefetch)

    original = make_loader(prefetch=2)
    list(original)  # conclui uma época; o estado representa a próxima.
    state_path = tmp_path / "loader-state.npz"
    original.save_state(state_path)
    expected = [batch[0].data.copy() for batch in original]

    restored = make_loader(prefetch=0)
    restored.load_state(state_path)
    actual = [batch[0].data.copy() for batch in restored]
    assert len(actual) == len(expected)
    assert all(np.array_equal(a, b) for a, b in zip(actual, expected, strict=True))


def test_dataloader_state_rejects_mismatched_dataset_or_active_iterator(tmp_path):
    a = data.DataLoader(data.TensorDataset(np.arange(8.0)), batch_size=3, shuffle=True, seed=7)
    b = data.DataLoader(data.TensorDataset(np.arange(8.0) + 1), batch_size=3, shuffle=True, seed=7)
    state = a.state_dict()
    with pytest.raises(ValueError, match="dataset"):
        b.load_state_dict(state)
    iterator = iter(a)
    next(iterator)
    with pytest.raises(RuntimeError, match="entre épocas"):
        a.state_dict()
    iterator.close()
    assert a.state_dict()["format"] == 1


def test_dataloader_sampler_state_and_atomic_invalid_load(tmp_path):
    ds = data.TensorDataset(np.arange(12.0))
    sampler1 = data.RandomSampler(ds, seed=19)
    loader1 = data.DataLoader(ds, batch_size=4, sampler=sampler1)
    list(loader1)
    state = loader1.state_dict()
    expected = [batch[0].data.copy() for batch in loader1]

    sampler2 = data.RandomSampler(ds, seed=999)
    loader2 = data.DataLoader(ds, batch_size=4, sampler=sampler2)
    loader2.load_state_dict(state)
    actual = [batch[0].data.copy() for batch in loader2]
    assert all(np.array_equal(a, b) for a, b in zip(actual, expected, strict=True))

    bad = tmp_path / "bad-state.npz"
    np.savez(bad, state=np.asarray("not-json"))
    before = loader2.state_dict()
    with pytest.raises(ValueError, match="inválido"):
        loader2.load_state(bad)
    after = loader2.state_dict()
    assert before == after


def test_random_sampler_state_dict_rejects_configuration_mismatch():
    a = data.RandomSampler(range(10), seed=3)
    list(a)
    state = a.state_dict()
    b = data.RandomSampler(range(10), replacement=True, num_samples=10, seed=3)
    with pytest.raises(ValueError, match="incompatível"):
        b.load_state_dict(state)


def test_all_builtin_sampler_state_protocols_and_invalid_payloads():
    ds = data.TensorDataset(np.arange(12.0))

    sequential = data.SequentialSampler(ds)
    sequential_state = sequential.state_dict()
    data.SequentialSampler(ds).load_state_dict(sequential_state)
    with pytest.raises(ValueError):
        sequential.load_state_dict({"type": "SequentialSampler", "n": 99})
    with pytest.raises(ValueError):
        sequential.load_state_dict(None)

    subset_a = data.SubsetRandomSampler([1, 3, 5, 7], seed=10)
    list(subset_a)
    subset_state = subset_a.state_dict()
    expected_subset = list(subset_a)
    subset_b = data.SubsetRandomSampler([1, 3, 5, 7], seed=999)
    subset_b.load_state_dict(subset_state)
    assert list(subset_b) == expected_subset
    with pytest.raises(ValueError):
        subset_b.load_state_dict({"type": "SubsetRandomSampler", "indices": [1, 2]})
    with pytest.raises(ValueError):
        subset_b.load_state_dict(None)

    weighted_a = data.WeightedRandomSampler([1, 2, 3, 4], 8, seed=11)
    list(weighted_a)
    weighted_state = weighted_a.state_dict()
    expected_weighted = list(weighted_a)
    weighted_b = data.WeightedRandomSampler([1, 2, 3, 4], 8, seed=12)
    weighted_b.load_state_dict(weighted_state)
    assert list(weighted_b) == expected_weighted
    with pytest.raises(ValueError):
        weighted_b.load_state_dict(None)

    batch_a = data.BatchSampler(data.RandomSampler(ds, seed=13), 3, drop_last=False)
    list(batch_a)
    batch_state = batch_a.state_dict()
    expected_batches = list(batch_a)
    batch_b = data.BatchSampler(data.RandomSampler(ds, seed=14), 3, drop_last=False)
    batch_b.load_state_dict(batch_state)
    assert list(batch_b) == expected_batches
    with pytest.raises(ValueError):
        batch_b.load_state_dict(None)

    sequence_batch = data.BatchSampler([4, 2, 0], 2, drop_last=False)
    sequence_state = sequence_batch.state_dict()
    sequence_batch.load_state_dict(sequence_state)
    with pytest.raises(ValueError):
        data.BatchSampler([4, 1, 0], 2, drop_last=False).load_state_dict(sequence_state)


def test_dataloader_rejects_non_mapping_state_before_mutation():
    loader = data.DataLoader(data.TensorDataset(np.arange(6.0)), batch_size=2, shuffle=True, seed=3)
    before = loader.state_dict()
    with pytest.raises(ValueError, match="dicionário"):
        loader.load_state_dict(["not", "a", "mapping"])
    assert loader.state_dict() == before


def test_trainer_rejects_non_integer_and_non_finite_configuration():
    model = nn.Linear(2, 1)
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    for bad in (True, 1.5, 0):
        with pytest.raises(ValueError):
            Trainer(model, optimizer, lambda out, target: out.sum(), accumulation_steps=bad)
    for bad in (float("nan"), float("inf"), 0.0, True):
        with pytest.raises(ValueError):
            Trainer(model, optimizer, lambda out, target: out.sum(), grad_clip_norm=bad)
    for bad in (True, 1.5, 0):
        with pytest.raises(ValueError):
            EarlyStopping(patience=bad)
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError):
            EarlyStopping(min_delta=bad)
    for bad in (True, 1.5, 0):
        with pytest.raises(ValueError):
            ProgressPrinter(every=bad)
    for bad in (True, 1.5, -1):
        with pytest.raises(ValueError):
            SVGReport("ignored.html", every=bad)


def test_trainer_fit_rejects_non_integer_epochs():
    model = nn.Linear(2, 1)
    trainer = Trainer(model, optim.SGD(model.parameters(), lr=0.1), lambda out, target: out.sum())
    for bad in (True, 1.5, 0):
        with pytest.raises(ValueError, match="epochs"):
            trainer.fit([], epochs=bad)
