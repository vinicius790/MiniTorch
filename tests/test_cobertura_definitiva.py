"""Testes dos caminhos de validação, de representação e de leitura que faltavam (sem rede)."""

import gzip
import inspect
import struct
from pathlib import Path

import numpy as np
import pytest

import minitorch as mt
from minitorch import mnist_data, serialization, train_mnist, tune
from minitorch.optim import lr_scheduler as ls
from minitorch.tensor import Tensor, get_default_dtype, set_default_dtype
from minitorch.transforms import (
    GaussianNoise,
    Normalize,
    RandomCrop,
    RandomErasing,
    RandomHorizontalFlip,
    RandomRotation90,
    RandomVerticalFlip,
)


def _sgd(lr=0.1):
    p1 = mt.nn.Parameter(np.ones(2))
    p2 = mt.nn.Parameter(np.ones(2))
    return mt.optim.SGD([{"params": [p1]}, {"params": [p2]}], lr=lr)


# ------------------------------------------------------------- lr_scheduler
def test_per_group_value_must_match_number_of_groups():
    opt = _sgd()
    with pytest.raises(ValueError, match="esperado 2 valores"):
        ls.CyclicLR(opt, base_lr=[0.1], max_lr=[0.2, 0.3])


def test_base_scheduler_requires_subclass_implementation():
    # o construtor já chama step(), que exige _lr_at implementado na subclasse
    with pytest.raises(NotImplementedError):
        ls.LRScheduler(mt.optim.SGD([mt.nn.Parameter(np.ones(1))], lr=0.1))


@pytest.mark.parametrize(
    "kwargs,mensagem",
    [
        ({"start_factor": 0.0}, "start_factor"),
        ({"total_iters": 0}, "total_iters"),
    ],
)
def test_linear_lr_validates_factors(kwargs, mensagem):
    with pytest.raises(ValueError, match=mensagem):
        ls.LinearLR(_sgd(), **kwargs)


def test_cosine_warm_restarts_with_multiplier_restarts_on_schedule():
    opt = mt.optim.SGD([mt.nn.Parameter(np.ones(1))], lr=0.1)
    s = ls.CosineAnnealingWarmRestarts(opt, T_0=2, T_mult=2)
    lrs = [opt.param_groups[0]["lr"]]
    for _ in range(6):
        s.step()
        lrs.append(opt.param_groups[0]["lr"])
    # reinícios nas épocas 0, 2 e 6 (ciclos de 2, 4 e 8 épocas)
    for epoca in (0, 2, 6):
        assert np.isclose(lrs[epoca], 0.1)


def test_cyclic_lr_rejects_zero_step_size():
    with pytest.raises(ValueError, match="step_size"):
        ls.CyclicLR(_sgd(), base_lr=0.01, max_lr=0.1, step_size_up=0)


def test_one_cycle_validates_steps_and_pct():
    opt = mt.optim.SGD([mt.nn.Parameter(np.ones(1))], lr=0.1)
    with pytest.raises(ValueError, match="total_steps"):
        ls.OneCycleLR(opt, max_lr=0.1, total_steps=1)
    with pytest.raises(ValueError, match="pct_start"):
        ls.OneCycleLR(opt, max_lr=0.1, total_steps=10, pct_start=1.0)


def test_sequential_lr_validates_composition():
    opt = mt.optim.SGD([mt.nn.Parameter(np.ones(1))], lr=0.1)
    outro = mt.optim.SGD([mt.nn.Parameter(np.ones(1))], lr=0.1)
    a, b, c = (ls.StepLR(opt, step_size=2) for _ in range(3))
    with pytest.raises(ValueError, match="len\\(milestones\\)"):
        ls.SequentialLR(opt, [a, b, c], milestones=[1])
    with pytest.raises(ValueError, match="mesmo otimizador"):
        ls.SequentialLR(opt, [a, ls.StepLR(outro, step_size=2)], milestones=[1])
    with pytest.raises(ValueError, match="crescentes"):
        ls.SequentialLR(opt, [a, b, c], milestones=[3, 1])


@pytest.mark.parametrize(
    "kwargs,mensagem",
    [
        ({"mode": "up"}, "mode"),
        ({"factor": 1.5}, "factor"),
        ({"patience": -1}, "patience"),
    ],
)
def test_reduce_on_plateau_validates_arguments(kwargs, mensagem):
    with pytest.raises(ValueError, match=mensagem):
        ls.ReduceLROnPlateau(_sgd(), **kwargs)


# ----------------------------------------------------------------- nn: conv e lineares
def test_conv_reprs_show_dilation_groups_and_output_padding():
    r = repr(mt.nn.Conv2d(4, 4, 3, dilation=2, groups=2))
    assert "dilation=2" in r and "groups=2" in r
    assert "output_padding=1" in repr(mt.nn.ConvTranspose2d(2, 3, 3, stride=2, output_padding=1))


def test_conv_rejects_zero_stride():
    with pytest.raises(ValueError, match="canais/kernel/stride"):
        mt.nn.Conv2d(2, 3, 3, stride=0)


def test_bilinear_validates_and_supports_no_bias():
    with pytest.raises(ValueError, match="todas as dimensões"):
        mt.nn.Bilinear(2, 0, 3)
    assert mt.nn.Bilinear(2, 2, 3, bias=False).bias is None


def test_unflatten_repr():
    assert "unflattened_size=(2, 2)" in repr(mt.nn.Unflatten(1, (2, 2)))


# --------------------------------------------------------------------- transforms
def test_normalize_scalar_and_per_channel_paths():
    x = np.ones((1, 2, 2))
    assert np.allclose(Normalize(0.5, 0.5)(x), 1.0)
    x2 = np.ones((2, 4, 4))
    out = Normalize([0.1, 0.2], [1.0, 2.0])(x2)
    assert np.allclose(out[0], 0.9) and np.allclose(out[1], 0.4)
    assert repr(Normalize(0.5, 0.5)) == "Normalize(mean=0.5, std=0.5)"


def test_random_erasing_with_zero_probability_returns_copy():
    x = np.ones((1, 8, 8))
    out = RandomErasing(p=0.0, scale=(0.02, 0.33))(x)
    assert np.array_equal(out, x) and out is not x


@pytest.mark.parametrize(
    "objeto,esperado",
    [
        (RandomHorizontalFlip(p=0.5), "RandomHorizontalFlip(p=0.5)"),
        (RandomVerticalFlip(p=0.5), "RandomVerticalFlip(p=0.5)"),
        (RandomRotation90(), "RandomRotation90()"),
        (GaussianNoise(std=0.1), "GaussianNoise(std=0.1)"),
        (RandomErasing(p=0.5, scale=(0.02, 0.33)), "RandomErasing(p=0.5, scale=(0.02, 0.33))"),
    ],
)
def test_transform_reprs(objeto, esperado):
    assert repr(objeto) == esperado


def test_random_crop_repr():
    assert "RandomCrop(size=" in repr(RandomCrop(size=4, padding=1))


# -------------------------------------------------------------------- SAM e módulos
def test_sam_validation_and_steps_handle_missing_gradients():
    p1 = mt.nn.Parameter(np.ones(2))
    p2 = mt.nn.Parameter(np.ones(2))
    sam = mt.optim.SAM([p1, p2], mt.optim.SGD, lr=0.1, rho=0.05)
    with pytest.raises(ValueError, match="rho"):
        sam._validate({"rho": -1.0})
    p1.grad = np.ones(2)  # p2 continua sem gradiente
    assert sam._grad_norm() > 0
    sam.first_step()
    sam.second_step(zero_grad=True)


def test_register_buffer_converts_and_requires_super_init():
    m = mt.nn.Module()
    m.register_buffer("buf", [1.0, 2.0])
    assert isinstance(m._buffers["buf"], np.ndarray)

    class Mal(mt.nn.Module):
        def __init__(self):
            self.register_buffer("b", np.ones(2))

    with pytest.raises(AttributeError, match="super"):
        Mal()


def test_save_removes_temporary_file_when_writing_fails(tmp_path, monkeypatch):
    def falha(*args, **kwargs):
        raise RuntimeError("disco cheio simulado")

    monkeypatch.setattr(serialization.zipfile, "ZipFile", falha)
    with pytest.raises(RuntimeError, match="disco cheio"):
        mt.save({"a": np.ones(3)}, tmp_path / "pesos.npz")
    assert list(tmp_path.glob("*.tmp")) == []


# ----------------------------------------------------------------- tune
def test_tune_base_distribution_is_abstract():
    with pytest.raises(NotImplementedError):
        tune._Dist().sample(np.random.default_rng(0))


def test_grid_search_rejects_string_options():
    with pytest.raises(TypeError, match="deve ser uma lista ou Choice"):
        tune.grid_search(lambda config: 0.0, {"a": "xy"})


# ----------------------------------------------------------------- dados
def test_base_dataset_is_abstract():
    with pytest.raises(NotImplementedError):
        mt.data.Dataset()[0]
    with pytest.raises(NotImplementedError):
        len(mt.data.Dataset())


# ----------------------------------------------------------------- formato IDX (sem rede)
def _gz(path: Path, payload: bytes) -> Path:
    with gzip.open(path, "wb") as f:
        f.write(payload)
    return path


def test_idx_image_reader_rejects_bad_files(tmp_path):
    truncado = _gz(tmp_path / "t.gz", b"\x00\x00")
    with pytest.raises(ValueError, match="truncado"):
        mnist_data._read_images(truncado)
    magico = _gz(tmp_path / "m.gz", struct.pack(">IIII", 1234, 1, 2, 2) + b"\x00" * 4)
    with pytest.raises(ValueError, match="magic number"):
        mnist_data._read_images(magico)
    curto = _gz(tmp_path / "c.gz", struct.pack(">IIII", 2051, 2, 2, 2) + b"\x00" * 3)
    with pytest.raises(ValueError, match="esperado 8 bytes"):
        mnist_data._read_images(curto)


def test_idx_label_reader_rejects_bad_files(tmp_path):
    truncado = _gz(tmp_path / "t.gz", b"\x00")
    with pytest.raises(ValueError, match="truncado"):
        mnist_data._read_labels(truncado)
    magico = _gz(tmp_path / "m.gz", struct.pack(">II", 9999, 2) + b"\x00\x01")
    with pytest.raises(ValueError, match="magic number"):
        mnist_data._read_labels(magico)
    curto = _gz(tmp_path / "c.gz", struct.pack(">II", 2049, 5) + b"\x00\x01")
    with pytest.raises(ValueError, match="esperado 5 rótulos"):
        mnist_data._read_labels(curto)


def test_load_detects_checksum_mismatch_without_network(tmp_path, monkeypatch):
    arquivo = _gz(tmp_path / "rotulos.gz", struct.pack(">II", 2049, 2) + b"\x00\x01")
    monkeypatch.setattr(mnist_data, "_download", lambda *a, **k: arquivo)
    with pytest.raises(OSError):  # o arquivo é removido e não existe mais na segunda tentativa
        mnist_data._load("rotulos.gz", tmp_path, mnist_data._read_labels, sha256="0" * 64)


# ----------------------------------------------------------------- train_mnist (helpers)
def test_train_mnist_builders_cover_all_names():
    rng = np.random.default_rng(0)
    modelo = train_mnist.build_model("mlp", 8, rng)
    assert isinstance(modelo, mt.nn.Module)
    with pytest.raises(ValueError, match="modelo desconhecido"):
        train_mnist.build_model("xyz", 8, rng)
    otim = train_mnist.build_optimizer("rmsprop", modelo, 0.01, 0.0)
    assert isinstance(otim, mt.optim.RMSprop)
    with pytest.raises(ValueError, match="otimizador desconhecido"):
        train_mnist.build_optimizer("xyz", modelo, 0.01, 0.0)
    sched = train_mnist.build_scheduler("step", otim, 9)
    assert isinstance(sched, ls.StepLR)
    with pytest.raises(ValueError, match="scheduler desconhecido"):
        train_mnist.build_scheduler("xyz", otim, 9)


def test_train_mnist_rejects_unknown_dataset(tmp_path):
    assinatura = inspect.signature(train_mnist.train)
    kwargs = {}
    for p in assinatura.parameters.values():
        kwargs[p.name] = None if p.default is inspect.Parameter.empty else p.default
    kwargs["dataset"] = "xyz"
    kwargs["cache_dir"] = str(tmp_path)
    anterior = get_default_dtype()
    try:
        with pytest.raises(ValueError, match="dataset desconhecido"):
            train_mnist.train(**kwargs)
    finally:
        set_default_dtype(anterior)
