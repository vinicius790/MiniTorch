"""Módulos nn: registro, state_dict, buffers, hooks, contêineres, camadas e init."""

from __future__ import annotations

import math

import numpy as np
import pytest

import minitorch as mt
from minitorch import nn
from minitorch.autograd import gradcheck
from minitorch.tensor import Tensor


def rng(seed=0):
    return np.random.default_rng(seed)


class TwoLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8, rng=rng(1))
        self.bn = nn.BatchNorm1d(8)
        self.fc2 = nn.Linear(8, 2, rng=rng(2))

    def forward(self, x):
        return self.fc2(self.bn(self.fc1(x)).relu())


# ---------------------------------------------------------------- registro
def test_named_parameters_buffers_modules():
    m = TwoLayer()
    names = [n for n, _ in m.named_parameters()]
    assert names == ["fc1.weight", "fc1.bias", "bn.weight", "bn.bias", "fc2.weight", "fc2.bias"]
    assert [n for n, _ in m.named_buffers()] == [
        "bn.running_mean",
        "bn.running_var",
        "bn.num_batches_tracked",
    ]
    assert [n for n, _ in m.named_modules()] == ["", "fc1", "bn", "fc2"]
    assert len(list(m.children())) == 3
    assert m.num_parameters() == 4 * 8 + 8 + 8 + 8 + 8 * 2 + 2
    assert list(m.parameters(recurse=False)) == []


def test_state_dict_roundtrip_and_strictness(tmp_path):
    a, b = TwoLayer(), TwoLayer()
    x = Tensor(rng(3).standard_normal((16, 4)))
    a(x)  # atualiza running stats do BN
    b.fc1.weight.data += 1.0
    b.load_state_dict(a.state_dict())
    a.eval()
    b.eval()
    assert np.allclose(a(x).data, b(x).data)
    path = mt.save(a.state_dict(), tmp_path / "m")
    assert path.suffix == ".npz"
    c = TwoLayer()
    c.load_state_dict(mt.load(path))
    c.eval()
    assert np.allclose(c(x).data, a(x).data)
    sd = a.state_dict()
    sd.pop("fc2.bias")
    with pytest.raises(KeyError):
        c.load_state_dict(sd)
    res = c.load_state_dict(sd, strict=False)
    assert res.missing_keys == ["fc2.bias"] and res.unexpected_keys == []
    sd = a.state_dict()
    sd["fc1.weight"] = np.zeros((2, 2))
    with pytest.raises(ValueError, match="shape"):
        c.load_state_dict(sd)


def test_state_dict_is_a_copy():
    m = nn.Linear(2, 2)
    sd = m.state_dict()
    sd["weight"][...] = 123.0
    assert not np.allclose(m.weight.data, 123.0)


def test_train_eval_propagates_and_freeze():
    m = TwoLayer()
    m.eval()
    assert all(not mod.training for mod in m.modules())
    m.train()
    assert all(mod.training for mod in m.modules())
    m.requires_grad_(False)
    assert m.num_parameters(trainable_only=True) == 0
    m.requires_grad_(True)


def test_forward_hooks():
    m = nn.Linear(3, 2, rng=rng())
    calls = []
    h1 = m.register_forward_pre_hook(lambda mod, inp: calls.append("pre"))
    h2 = m.register_forward_hook(lambda mod, inp, out: out * 0.0)
    out = m(Tensor(np.ones((1, 3))))
    assert calls == ["pre"] and np.allclose(out.data, 0.0)
    h1.remove()
    h2.remove()
    assert not np.allclose(m(Tensor(np.ones((1, 3)))).data, 0.0)


def test_apply_and_to_dtype():
    m = TwoLayer()
    m.apply(lambda mod: nn.init.zeros_(mod.bias) if isinstance(mod, nn.Linear) else None)
    assert np.allclose(m.fc1.bias.data, 0.0)
    m.float()
    assert m.fc1.weight.dtype == np.float32 and m.bn.running_mean.dtype == np.float32
    m.double()
    assert m.fc1.weight.dtype == np.float64


def test_register_buffer_and_delattr():
    m = nn.Module()
    m.register_buffer("stats", np.zeros(3))
    m.stats = m.stats + 1
    assert np.allclose(m.state_dict()["stats"], 1.0)
    with pytest.raises(KeyError):
        m.register_buffer("a.b", None)
    m.w = nn.Parameter(np.ones(2))
    del m.w
    assert list(m.parameters()) == []
    with pytest.raises(TypeError):
        m.add_module("x", 3)


# --------------------------------------------------------------- contêineres
def test_sequential_indexing_and_append():
    seq = nn.Sequential(nn.Linear(2, 3, rng=rng()), nn.ReLU(), nn.Linear(3, 1, rng=rng()))
    assert len(seq) == 3 and isinstance(seq[1], nn.ReLU)
    assert isinstance(seq[:2], nn.Sequential) and len(seq[:2]) == 2
    seq.append(nn.Sigmoid())
    out = seq(Tensor(np.ones((4, 2))))
    assert out.shape == (4, 1) and (out.data > 0).all() and (out.data < 1).all()
    assert [type(m).__name__ for m in seq] == ["Linear", "ReLU", "Linear", "Sigmoid"]


def test_sequential_from_ordered_dict():
    from collections import OrderedDict

    seq = nn.Sequential(OrderedDict([("enc", nn.Linear(2, 2)), ("act", nn.Tanh())]))
    assert [n for n, _ in seq.named_children()] == ["enc", "act"]


def test_module_list_and_dict():
    ml = nn.ModuleList([nn.Linear(2, 2) for _ in range(3)])
    assert len(ml) == 3 and len(list(ml.parameters())) == 6
    ml.insert(0, nn.Identity())
    assert isinstance(ml[0], nn.Identity) and len(ml) == 4
    del ml[0]
    ml[0] = nn.Linear(2, 2)
    assert len(ml) == 3 and len(list(ml.parameters())) == 6
    md = nn.ModuleDict({"a": nn.Linear(2, 2), "b": nn.ReLU()})
    assert "a" in md and list(md.keys()) == ["a", "b"] and len(md) == 2
    md["c"] = nn.Tanh()
    assert isinstance(md.pop("c"), nn.Tanh) and len(md) == 2
    with pytest.raises(NotImplementedError):
        ml(Tensor(1.0))


# ----------------------------------------------------------------- camadas
def test_linear_validation_and_repr():
    lin = nn.Linear(3, 2, bias=False)
    assert repr(lin) == "Linear(in_features=3, out_features=2, bias=False)"
    with pytest.raises(ValueError):
        lin(Tensor(np.ones((1, 4))))
    with pytest.raises(ValueError):
        nn.Linear(0, 2)


def test_activation_modules_match_functional():
    x = Tensor(np.linspace(-3, 3, 13))
    pairs = [
        (nn.ReLU(), mt.F.relu(x)),
        (nn.LeakyReLU(0.2), mt.F.leaky_relu(x, 0.2)),
        (nn.ELU(), mt.F.elu(x)),
        (nn.GELU(), mt.F.gelu(x)),
        (nn.SiLU(), mt.F.silu(x)),
        (nn.Sigmoid(), x.sigmoid()),
        (nn.Tanh(), x.tanh()),
        (nn.Softplus(), mt.F.softplus(x)),
        (nn.Softmax(), x.softmax()),
        (nn.LogSoftmax(), x.log_softmax()),
    ]
    for mod, ref in pairs:
        assert np.allclose(mod(x).data, ref.data), type(mod).__name__


def test_gelu_matches_exact_erf():
    xs = np.linspace(-4, 4, 41)
    exact = np.array([0.5 * v * (1 + math.erf(v / math.sqrt(2))) for v in xs])
    assert np.allclose(mt.F.gelu(Tensor(xs)).data, exact, atol=1e-6)
    assert np.allclose(mt.F.gelu(Tensor(xs), approximate="tanh").data, exact, atol=1e-3)
    from minitorch.functional import _erf

    assert np.max(np.abs(_erf(xs) - np.array([math.erf(v) for v in xs]))) < 2e-7


def test_dropout_train_eval():
    d = nn.Dropout(0.5, rng=rng(0))
    x = Tensor(np.ones((1000,)))
    y = d(x)
    kept = y.data != 0
    assert 0.4 < kept.mean() < 0.6 and np.allclose(y.data[kept], 2.0)
    d.eval()
    assert d(x) is x
    assert np.allclose(nn.Dropout(1.0)(x).data, 0.0)
    with pytest.raises(ValueError):
        nn.Dropout(1.5)


def test_batchnorm_running_stats_and_eval():
    bn = nn.BatchNorm1d(3, momentum=0.5)
    x = Tensor(rng(1).standard_normal((50, 3)) * 2 + 5)
    out = bn(x)
    assert np.allclose(out.data.mean(axis=0), 0.0, atol=1e-7)
    assert np.allclose(out.data.var(axis=0), 1.0, atol=1e-3)
    assert np.allclose(bn.running_mean, 0.5 * x.data.mean(axis=0))
    assert np.allclose(bn.running_var, 0.5 + 0.5 * x.data.var(axis=0, ddof=1))
    assert int(bn.num_batches_tracked) == 1
    bn.eval()
    ev = bn(x)
    expected = (x.data - bn.running_mean) / np.sqrt(bn.running_var + bn.eps)
    assert np.allclose(ev.data, expected)
    with pytest.raises(ValueError):
        bn.train()(Tensor(np.ones((1, 3))))  # 1 valor por canal em treino
    with pytest.raises(ValueError):
        bn(Tensor(np.ones((4, 5))))  # canais errados


def test_batchnorm2d_and_no_tracking():
    bn = nn.BatchNorm2d(2, affine=False, track_running_stats=False)
    x = Tensor(rng(2).standard_normal((4, 2, 3, 3)))
    out = bn.eval()(x)  # sem running stats: usa estatísticas do lote mesmo em eval
    assert np.allclose(out.data.mean(axis=(0, 2, 3)), 0.0, atol=1e-7)
    assert list(bn.parameters()) == [] and bn.state_dict() == {}
    full = nn.BatchNorm2d(2)
    assert gradcheck(lambda t: full(t), [Tensor(x.data.copy(), requires_grad=True)])


def test_layernorm():
    ln = nn.LayerNorm(4)
    x = Tensor(rng(3).standard_normal((2, 3, 4)) * 3 + 1, requires_grad=True)
    out = ln(x)
    assert np.allclose(out.data.mean(axis=-1), 0.0, atol=1e-7)
    assert gradcheck(lambda t: ln(t), [x])
    with pytest.raises(ValueError):
        ln(Tensor(np.ones((2, 5))))


def test_conv_pool_flatten_shapes():
    net = nn.Sequential(
        nn.Conv2d(1, 4, 3, padding=1, rng=rng()),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(4, 8, 3, stride=2, rng=rng()),
        nn.AvgPool2d(2, stride=1),
        nn.Flatten(),
    )
    out = net(Tensor(rng(4).standard_normal((2, 1, 12, 12))))
    # 12 → conv(p1) 12 → pool 6 → conv(k3,s2) 2 → avgpool(k2,s1) 1
    assert out.shape == (2, 8)
    assert "Conv2d(1, 4, kernel_size=3" in repr(net)


def test_unflatten_and_identity():
    x = Tensor(np.arange(12.0).reshape(2, 6))
    assert nn.Unflatten(1, (2, 3))(x).shape == (2, 2, 3)
    assert nn.Identity()(x) is x
    with pytest.raises(ValueError):
        nn.Unflatten(1, (4, 4))(x)


def test_embedding_module():
    emb = nn.Embedding(10, 4, padding_idx=0, rng=rng())
    assert np.allclose(emb.weight.data[0], 0.0)
    out = emb(Tensor(np.array([[1, 0], [3, 3]]), dtype=np.int64))
    assert out.shape == (2, 2, 4)
    out.sum().backward()
    assert np.allclose(emb.weight.grad[0], 0.0) and np.allclose(emb.weight.grad[3], 2.0)
    with pytest.raises(IndexError):
        emb(np.array([10]))


@pytest.mark.parametrize("cls", [nn.RNN, nn.LSTM, nn.GRU])
def test_sequence_modules(cls):
    m = cls(3, 5, batch_first=True, rng=rng())
    x = Tensor(rng(1).standard_normal((2, 7, 3)))
    out, state = m(x)
    assert out.shape == (2, 7, 5)
    h = state[0] if isinstance(state, tuple) else state
    # estado no formato do PyTorch: (num_layers · direções, N, H)
    assert h.shape == (1, 2, 5) and np.allclose(out.data[:, -1], h.data[0])
    out.sum().backward()
    assert all(p.grad is not None for p in m.parameters())
    with pytest.raises(ValueError):
        m(Tensor(np.ones((2, 3))))


def test_rnn_cell_relu_and_validation():
    cell = nn.RNNCell(2, 3, nonlinearity="relu", bias=False, rng=rng())
    assert (cell(Tensor(np.ones((4, 2)))).data >= 0).all()
    with pytest.raises(ValueError):
        nn.RNNCell(2, 3, nonlinearity="sigmoid")


def test_loss_modules_match_functional():
    logits = Tensor(rng(5).standard_normal((4, 3)))
    y = np.array([0, 2, 1, 2])
    assert np.isclose(nn.CrossEntropyLoss()(logits, y).item(), mt.F.cross_entropy(logits, y).item())
    assert np.isclose(
        nn.NLLLoss()(logits.log_softmax(axis=1), y).item(), mt.F.cross_entropy(logits, y).item()
    )
    pred, tgt = Tensor([1.0, 2.0]), np.array([0.0, 4.0])
    assert np.isclose(nn.MSELoss()(pred, tgt).item(), 2.5)
    assert np.isclose(nn.L1Loss(reduction="sum")(pred, tgt).item(), 3.0)
    assert np.isclose(nn.HuberLoss(delta=1.0)(pred, tgt).item(), (0.5 + 1.5) / 2)
    assert np.isclose(nn.SmoothL1Loss(beta=1.0)(pred, tgt).item(), (0.5 + 1.5) / 2)
    p = Tensor([0.2, 0.9])
    t = np.array([0.0, 1.0])
    assert (
        np.isclose(nn.BCELoss()(p, t).item(), -(np.log(0.8) + np.log(0.9)) / 2)
        and nn.BCEWithLogitsLoss(pos_weight=2.0)(Tensor([0.0]), np.array([1.0])).item() > 0
    )
    with pytest.raises(ValueError):
        nn.MSELoss(reduction="avg")
    with pytest.raises(ValueError):
        nn.KLDivLoss(reduction="x")


# --------------------------------------------------------------------- init
def test_init_functions_statistics():
    w = nn.Parameter(np.zeros((400, 300)))
    nn.init.xavier_uniform_(w, rng=rng())
    lim = math.sqrt(6 / 700)
    assert np.abs(w.data).max() <= lim and np.isclose(w.data.std(), lim / math.sqrt(3), rtol=0.05)
    nn.init.kaiming_normal_(w, nonlinearity="relu", rng=rng())
    assert np.isclose(w.data.std(), math.sqrt(2 / 300), rtol=0.05)
    nn.init.kaiming_uniform_(w, mode="fan_out", rng=rng())
    nn.init.xavier_normal_(w, gain=nn.init.calculate_gain("tanh"), rng=rng())
    nn.init.normal_(w, 1.0, 0.1, rng=rng())
    assert np.isclose(w.data.mean(), 1.0, atol=0.01)
    nn.init.constant_(w, 3.0)
    assert np.allclose(w.data, 3.0)
    q = nn.Parameter(np.zeros((5, 3)))
    nn.init.orthogonal_(q, rng=rng())
    assert np.allclose(q.data.T @ q.data, np.eye(3), atol=1e-10)
    e = nn.Parameter(np.zeros((3, 3)))
    assert np.allclose(nn.init.eye_(e).data, np.eye(3))
    assert nn.init.calculate_gain("relu") == math.sqrt(2)
    with pytest.raises(ValueError):
        nn.init.calculate_gain("swish")
    with pytest.raises(ValueError):
        nn.init.xavier_uniform_(nn.Parameter(np.zeros(3)))


def test_init_keeps_array_identity():
    p = nn.Parameter(np.zeros((2, 2)))
    before = p.data
    nn.init.ones_(p)
    assert p.data is before and np.allclose(before, 1.0)


# -------------------------------------------------------------------- utils
def test_clip_grad_norm_and_value():
    a, b = nn.Parameter(np.zeros(2)), nn.Parameter(np.zeros(1))
    a.grad, b.grad = np.array([3.0, 0.0]), np.array([4.0])
    total = nn.utils.clip_grad_norm_([a, b], 1.0)
    assert np.isclose(total, 5.0)
    assert np.isclose(np.sqrt((a.grad**2).sum() + (b.grad**2).sum()), 1.0, atol=1e-5)
    a.grad = np.array([3.0, -9.0])
    assert np.isclose(nn.utils.clip_grad_norm_(a, 100.0, norm_type=math.inf), 9.0)
    nn.utils.clip_grad_value_(a, 2.0)
    assert np.allclose(a.grad, [2.0, -2.0])
    assert nn.utils.clip_grad_norm_([nn.Parameter(np.zeros(1))], 1.0) == 0.0
    a.grad = np.array([np.inf, 0.0])
    with pytest.raises(RuntimeError):
        nn.utils.clip_grad_norm_(a, 1.0, error_if_nonfinite=True)


def test_clip_grad_norm_materializes_generators_and_uses_stable_scaling():
    a, b = nn.Parameter(np.zeros(2)), nn.Parameter(np.zeros(1))
    a.grad = np.array([3.0, 4.0])
    b.grad = np.array([12.0])
    total = nn.utils.clip_grad_norm_((p for p in (a, b)), 1.0)
    assert total == pytest.approx(13.0)
    assert np.linalg.norm(np.concatenate([a.grad, b.grad])) == pytest.approx(1.0)

    huge = nn.Parameter(np.zeros(2))
    huge.grad = np.array([1e200, 1e200])
    norm = nn.utils.clip_grad_norm_(iter([huge]), 1.0)
    assert norm == pytest.approx(np.sqrt(2.0) * 1e200)
    assert np.linalg.norm(huge.grad) == pytest.approx(1.0)


def test_gradient_clipping_rejects_invalid_limits_and_norms():
    p = nn.Parameter(np.zeros(2))
    p.grad = np.array([1.0, -2.0])
    for bad_norm in (0.0, -1.0, float("nan"), -math.inf):
        with pytest.raises(ValueError):
            nn.utils.clip_grad_norm_(p, 1.0, norm_type=bad_norm)
    with pytest.raises(ValueError):
        nn.utils.clip_grad_norm_(p, float("nan"))
    with pytest.raises(TypeError):
        nn.utils.clip_grad_norm_(p, 1.0, error_if_nonfinite=1)
    with pytest.raises(ValueError):
        nn.utils.clip_grad_value_(p, float("nan"))


def test_nonfinite_gradient_is_not_silently_rewritten_when_not_raising():
    p = nn.Parameter(np.zeros(2))
    p.grad = np.array([np.inf, 1.0])
    norm = nn.utils.clip_grad_norm_(p, 1.0, error_if_nonfinite=False)
    assert math.isinf(norm)
    assert np.isinf(p.grad[0]) and p.grad[1] == 1.0


def test_parameters_vector_roundtrip():
    m = nn.Linear(3, 2, rng=rng())
    vec = nn.utils.parameters_to_vector(m.parameters())
    assert vec.shape == (8,)
    nn.utils.vector_to_parameters(np.arange(8.0), m.parameters())
    assert np.allclose(m.weight.data.ravel(), np.arange(6.0)) and np.allclose(m.bias.data, [6, 7])
    with pytest.raises(ValueError):
        nn.utils.vector_to_parameters(np.zeros(3), m.parameters())


def test_nn_functional_alias():
    from minitorch.nn import functional as NF

    assert NF.cross_entropy is mt.F.cross_entropy and "conv2d" in NF.__all__


def test_summary_restores_mixed_training_modes_even_after_eval_forward():
    class NestedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.active = nn.Sequential(nn.Linear(3, 3), nn.Dropout(0.2))
            self.frozen = nn.Sequential(nn.Linear(3, 3), nn.Dropout(0.2))

        def forward(self, x):
            return self.active(x) + self.frozen(x)

    model = NestedModel()
    model.train()
    model.frozen.eval()
    before = {name: module.training for name, module in model.named_modules()}
    report = nn.utils.summary(model, np.ones((2, 3), dtype=np.float32))
    after = {name: module.training for name, module in model.named_modules()}
    assert "Parâmetros:" in report
    assert after == before
