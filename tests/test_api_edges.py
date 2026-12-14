"""Ramos de API menos exercitados: handles, registro manual, validações e reprs."""

from __future__ import annotations

import numpy as np
import pytest

import minitorch as mt
from minitorch import data, nn, optim
from minitorch.tensor import Tensor


def test_removable_handle_context_manager():
    m = nn.Linear(2, 2, rng=np.random.default_rng(0))
    with m.register_forward_hook(lambda mod, inp, out: out * 0):
        assert np.allclose(m(Tensor(np.ones((1, 2)))).data, 0.0)
    assert not np.allclose(m(Tensor(np.ones((1, 2)))).data, 0.0)  # hook removido na saída


def test_register_parameter_and_add_module_none():
    m = nn.Module()
    m.register_parameter("w", nn.Parameter(np.ones(3)))
    assert [n for n, _ in m.named_parameters()] == ["w"]
    with pytest.raises(TypeError):
        m.register_parameter("x", Tensor([1.0]))  # Tensor comum não é Parameter
    m.add_module("child", None)
    assert m.child is None and list(m.children()) == []
    with pytest.raises(KeyError):
        m.add_module("a.b", nn.ReLU())
    with pytest.raises(TypeError):
        m.add_module("", nn.ReLU())
    with pytest.raises(KeyError):
        m.register_buffer("w", np.zeros(1))  # nome já usado por um parâmetro
    assert "w" in dir(m)


def test_module_without_forward_and_shared_submodule():
    with pytest.raises(NotImplementedError):
        nn.Module()(1)
    shared = nn.Linear(2, 2)
    seq = nn.Sequential(shared, shared)
    assert len(list(seq.named_modules())) == 2  # raiz + compartilhado (uma vez)
    assert len(seq.state_dict()) == 4  # state_dict lista cada nome


def test_zero_grad_keep_tensors_and_frozen_counts():
    m = nn.Linear(2, 1)
    m(Tensor(np.ones((1, 2)))).sum().backward()
    m.zero_grad(set_to_none=False)
    assert np.allclose(m.weight.grad, 0.0)
    m.weight.requires_grad_(False)
    assert m.num_parameters(trainable_only=True) == 1
    with pytest.raises(TypeError):
        m.to(np.int32)


def test_layer_validations():
    with pytest.raises(ValueError):
        nn.Conv2d(1, 0, 3)
    with pytest.raises(ValueError):
        nn.BatchNorm1d(0)
    with pytest.raises(ValueError):
        nn.BatchNorm1d(2, momentum=2.0)
    with pytest.raises(ValueError):
        nn.BatchNorm1d(2)(Tensor(np.ones((2, 2, 2, 2))))  # 4D no BatchNorm1d
    with pytest.raises(ValueError):
        nn.Embedding(0, 2)
    with pytest.raises(ValueError):
        nn.Embedding(3, 2, padding_idx=5)
    assert nn.Embedding(3, 2, padding_idx=-1).padding_idx == 2
    with pytest.raises(ValueError):
        nn.RNNCell(0, 2)
    with pytest.raises(ValueError):
        nn.LSTMCell(2, 3)(Tensor(np.ones((1, 5))))


def test_batchnorm_reset_and_layernorm_without_affine():
    bn = nn.BatchNorm1d(2)
    bn(Tensor(np.random.default_rng(0).standard_normal((8, 2))))
    bn.reset_running_stats()
    assert np.allclose(bn.running_mean, 0) and int(bn.num_batches_tracked) == 0
    ln = nn.LayerNorm((2, 3), elementwise_affine=False)
    assert list(ln.parameters()) == [] and ln(Tensor(np.ones((4, 2, 3)))).shape == (4, 2, 3)
    assert "elementwise_affine=False" in repr(ln)


def test_reprs_are_informative():
    assert repr(nn.Dropout(0.3)) == "Dropout(p=0.3)"
    assert "negative_slope=0.2" in repr(nn.LeakyReLU(0.2))
    assert "padding_idx=0" in repr(nn.Embedding(4, 2, padding_idx=0))
    assert "batch_first=True" in repr(nn.GRU(2, 3, batch_first=True))
    assert "kernel_size=2" in repr(nn.MaxPool2d(2)) and "kernel_size=3" in repr(nn.AvgPool2d(3))
    assert "label_smoothing=0.1" in repr(nn.CrossEntropyLoss(label_smoothing=0.1))
    assert "Parameter containing" in repr(nn.Parameter(np.zeros(1)))
    lstm = nn.LSTM(2, 3)
    assert lstm.input_size == 2 and lstm.hidden_size == 3


def test_optimizer_validations():
    p = [nn.Parameter(np.zeros(1))]
    with pytest.raises(ValueError):
        optim.SGD(p, momentum=-1)
    with pytest.raises(ValueError):
        optim.Adam(p, eps=-1)
    with pytest.raises(ValueError):
        optim.RMSprop(p, alpha=1.0)
    with pytest.raises(ValueError):
        optim.RMSprop(p, momentum=-0.1)
    with pytest.raises(ValueError):
        optim.Adagrad(p, lr_decay=-1)
    with pytest.raises(KeyError):
        optim.SGD(p).load_state_dict({})
    with pytest.raises(ValueError):
        optim.SGD(p).load_state_dict({"lr": 0.1, "state.3.momentum_buffer": np.zeros(1)})
    with pytest.raises(ValueError):
        optim.lr_scheduler.CosineAnnealingLR(optim.SGD(p), T_max=0)
    with pytest.raises(ValueError):
        optim.lr_scheduler.LinearLR(optim.SGD(p), start_factor=0)
    with pytest.raises(ValueError):
        optim.lr_scheduler.ReduceLROnPlateau(optim.SGD(p), mode="avg")


def test_sgd_weight_decay_without_momentum_and_rmsprop_weight_decay():
    p = nn.Parameter(np.array([1.0]))
    p.grad = np.array([0.0])
    optim.RMSprop([p], lr=0.1, weight_decay=1.0).step()
    assert p.data[0] < 1.0
    q = nn.Parameter(np.array([1.0]))
    q.grad = np.array([0.0])
    optim.Adagrad([q], lr=0.1, weight_decay=1.0).step()
    assert q.data[0] < 1.0


def test_data_edge_cases():
    with pytest.raises(ValueError):
        data.TensorDataset(np.array(1.0))
    with pytest.raises(ValueError):
        data.ConcatDataset([])
    ds = data.TensorDataset(np.arange(4.0))
    assert ds[1] == (1.0,)
    with pytest.raises(NotImplementedError):
        len(data.Dataset())
    with pytest.raises(NotImplementedError):
        data.Dataset()[0]


def test_functional_validations():
    x = Tensor(np.ones((1, 1, 4, 4)))
    with pytest.raises(ValueError):
        mt.F.max_pool2d(x, 2, padding=2)  # padding > kernel // 2
    with pytest.raises(ValueError):
        mt.F.avg_pool2d(x, 5)
    with pytest.raises(ValueError):
        mt.F.max_pool2d(Tensor(np.ones((4, 4))), 2)
    with pytest.raises(ValueError):
        mt.F.cross_entropy(Tensor(np.ones((2, 2))), [0, 1], reduction="avg")
    with pytest.raises(ValueError):
        mt.F.cross_entropy(Tensor(np.ones((2, 2))), [0, 1], label_smoothing=1.0)
    with pytest.raises(ValueError):
        mt.F.nll_loss(Tensor(np.ones((2, 2))), [0, 2])
    with pytest.raises(ValueError):
        mt.F.nll_loss(Tensor(np.ones(2)), [0])
    with pytest.raises(ValueError):
        mt.F.binary_cross_entropy(Tensor([1.5]), [1.0])
    with pytest.raises(ValueError):
        mt.F.binary_cross_entropy(Tensor([0.5]), [1.0, 0.0])
    with pytest.raises(ValueError):
        mt.F.binary_cross_entropy_with_logits(Tensor([0.5]), [1.0, 0.0])
    with pytest.raises(ValueError):
        mt.F.smooth_l1_loss(Tensor([1.0]), [0.0], beta=-1)
    assert mt.F.smooth_l1_loss(Tensor([1.0]), [0.0], beta=0).item() == 1.0
    with pytest.raises(ValueError):
        mt.F.huber_loss(Tensor([1.0]), [0.0], delta=0)
    with pytest.raises(ValueError):
        mt.F.softplus(Tensor([1.0]), beta=0)
    with pytest.raises(ValueError):
        mt.F.gelu(Tensor([1.0]), approximate="fast")
    with pytest.raises(ValueError):
        mt.F.dropout(Tensor([1.0]), p=2.0)
    with pytest.raises(ValueError):
        mt.F.pad(Tensor([1.0]), -1)
    with pytest.raises(ValueError):
        mt.F.one_hot([-1])
    with pytest.raises(ValueError):
        mt.F.one_hot([3], num_classes=2)
    assert mt.F.one_hot([0, 2]).shape == (2, 3)
    with pytest.raises(ValueError):
        mt.F.batch_norm(Tensor(np.ones(3)), None, None)
    with pytest.raises(ValueError):
        mt.F.batch_norm(Tensor(np.ones((2, 3))), None, None, training=False)
    assert mt.F.kl_div(Tensor(np.zeros((1, 2))), np.array([[0.5, 0.5]]), "sum").item() < 0
    assert mt.F.linear(Tensor(np.ones((1, 2))), Tensor(np.ones((3, 2)))).shape == (1, 3)
    assert mt.F.matmul(Tensor(np.ones((1, 2))), Tensor(np.ones((2, 1)))).item() == 2.0
    assert mt.F.binary_cross_entropy(Tensor([0.5]), [1.0], reduction="none").shape == (1,)
