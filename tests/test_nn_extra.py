"""Convoluções novas (1D, dilatada, agrupada, transposta), pooling adaptativo,
interpolação, normalizações, ativações e perdas novas, decoder do Transformer,
poda e ``summary``."""

from __future__ import annotations

import math

import numpy as np
import pytest

import minitorch as mt
from minitorch import functional as F
from minitorch import nn
from minitorch.autograd import gradcheck
from minitorch.tensor import Tensor


def rng(seed=0):
    return np.random.default_rng(seed)


def T(*shape, seed=0):
    return Tensor(rng(seed).standard_normal(shape), requires_grad=True)


# --------------------------------------------------------------- convolução
def _ref_conv1d(x, w, stride=1, padding=0, dilation=1):
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding)))
    n, _, length = xp.shape
    o, _, k = w.shape
    span = dilation * (k - 1) + 1
    out_len = (length - span) // stride + 1
    out = np.zeros((n, o, out_len))
    for t in range(out_len):
        window = xp[:, :, t * stride : t * stride + span : dilation]  # (N, C, k)
        out[:, :, t] = np.einsum("nck,ock->no", window, w)
    return out


@pytest.mark.parametrize("stride,padding,dilation", [(1, 0, 1), (2, 1, 1), (1, 2, 2), (2, 0, 3)])
def test_conv1d_matches_reference_and_gradients(stride, padding, dilation):
    x, w, b = T(2, 3, 11, seed=1), T(4, 3, 3, seed=2), T(4, seed=3)
    out = F.conv1d(x, w, b, stride, padding, dilation)
    ref = _ref_conv1d(x.data, w.data, stride, padding, dilation) + b.data[:, None]
    assert np.allclose(out.data, ref)
    assert gradcheck(lambda x, w, b: F.conv1d(x, w, b, stride, padding, dilation), [x, w, b])


def test_conv2d_dilation_groups_same_padding_rect_kernel():
    x = T(2, 4, 7, 6, seed=4)
    w = T(6, 2, 3, 2, seed=5)  # groups=2: 4 canais → 6, kernel retangular 3x2
    out = F.conv2d(x, w, None, stride=1, padding=(1, 0), dilation=(2, 1), groups=2)
    # cada grupo é uma convolução independente
    a = F.conv2d(x[:, :2], w[:3], padding=(1, 0), dilation=(2, 1))
    b = F.conv2d(x[:, 2:], w[3:], padding=(1, 0), dilation=(2, 1))
    assert np.allclose(out.data, np.concatenate([a.data, b.data], axis=1))
    assert gradcheck(lambda x, w: F.conv2d(x, w, padding=(1, 0), dilation=(2, 1), groups=2), [x, w])
    same = F.conv2d(x, T(5, 4, 3, 3, seed=6), padding="same", dilation=2)
    assert same.shape == (2, 5, 7, 6)
    depthwise = nn.Conv2d(4, 4, 3, padding=1, groups=4, rng=rng())
    assert depthwise.weight.shape == (4, 1, 3, 3) and depthwise(x).shape == (2, 4, 7, 6)
    assert "groups=4" in repr(depthwise)
    with pytest.raises(ValueError):
        F.conv2d(x, T(5, 4, 2, 2), padding="same")  # kernel par
    with pytest.raises(ValueError):
        F.conv2d(x, T(5, 4, 3, 3), stride=2, padding="same")
    with pytest.raises(ValueError):
        F.conv2d(x, T(6, 2, 3, 3), groups=3)
    with pytest.raises(ValueError):
        F.conv2d(x, T(5, 4, 3, 3), padding="full")
    with pytest.raises(ValueError):
        F.conv2d(x, T(5, 4, 3))  # pesos 3D


@pytest.mark.parametrize("stride,padding", [(1, 0), (2, 1), (2, 0), (3, 1)])
def test_conv_transpose_is_the_adjoint_of_conv(stride, padding):
    x = Tensor(rng(7).standard_normal((2, 3, 7, 7)))
    w = Tensor(rng(8).standard_normal((4, 3, 3, 3)))  # conv: 3 → 4 canais
    y_shape = F.conv2d(x, w, stride=stride, padding=padding).shape
    y = Tensor(rng(9).standard_normal(y_shape))
    # escolhe output_padding para a transposta devolver exatamente o shape de x
    op = 7 - ((y_shape[2] - 1) * stride - 2 * padding + 3)
    xt = F.conv_transpose2d(y, w, stride=stride, padding=padding, output_padding=op)
    assert xt.shape == x.shape
    lhs = float((F.conv2d(x, w, stride=stride, padding=padding).data * y.data).sum())
    rhs = float((x.data * xt.data).sum())
    assert np.isclose(lhs, rhs)  # ⟨conv(x), y⟩ = ⟨x, convᵀ(y)⟩


def test_conv_transpose_gradients_and_module():
    x, w, b = T(2, 3, 4, 4, seed=10), T(3, 2, 3, 3, seed=11), T(2, seed=12)
    assert gradcheck(
        lambda x, w, b: F.conv_transpose2d(x, w, b, stride=2, padding=1, output_padding=1),
        [x, w, b],
    )
    up = nn.ConvTranspose2d(3, 5, 4, stride=2, padding=1, rng=rng())
    assert up(Tensor(np.ones((1, 3, 7, 7)))).shape == (1, 5, 14, 14)  # dobra a resolução
    with pytest.raises(ValueError):
        F.conv_transpose2d(x, w, output_padding=1)  # output_padding >= stride
    with pytest.raises(ValueError):
        F.conv_transpose2d(x, T(2, 2, 3, 3))


def test_conv1d_module_and_pools_1d():
    conv = nn.Conv1d(2, 3, 3, padding="same", rng=rng())
    x = T(4, 2, 10, seed=13)
    assert conv(x).shape == (4, 3, 10) and "Conv1d" in repr(nn.Sequential(conv))
    assert F.max_pool1d(x, 2).shape == (4, 2, 5)
    assert np.allclose(F.avg_pool1d(x, 2).data, x.data.reshape(4, 2, 5, 2).mean(-1))
    assert gradcheck(lambda t: F.max_pool1d(t, 3, 2, 1), [x])
    assert gradcheck(lambda t: F.avg_pool1d(t, 3, 2, 1), [x])
    assert nn.MaxPool1d(2)(x).shape == nn.AvgPool1d(2)(x).shape == (4, 2, 5)
    with pytest.raises(ValueError):
        F.max_pool1d(Tensor(np.ones((2, 3))), 2)


def test_rectangular_and_adaptive_pooling():
    x = Tensor(rng(14).permutation(2 * 2 * 6 * 9).reshape(2, 2, 6, 9) / 10.0, requires_grad=True)
    assert F.max_pool2d(x, (2, 3)).shape == (2, 2, 3, 3)
    assert gradcheck(lambda t: F.max_pool2d(t, (2, 3), (1, 2)), [x])
    g = F.adaptive_avg_pool2d(x, 1)
    assert np.allclose(g.data[..., 0, 0], x.data.mean(axis=(2, 3)))
    exact = F.adaptive_avg_pool2d(x, (3, 3))
    assert np.allclose(exact.data, x.data.reshape(2, 2, 3, 2, 3, 3).mean(axis=(3, 5)))
    uneven = F.adaptive_max_pool2d(x, (4, 5))  # 6x9 → 4x5: janelas que se sobrepõem
    assert uneven.shape == (2, 2, 4, 5)
    for fn in (
        lambda t: F.adaptive_avg_pool2d(t, (4, 5)),
        lambda t: F.adaptive_max_pool2d(t, (3, 3)),
        lambda t: F.adaptive_max_pool2d(t, (4, 5)),
    ):
        assert gradcheck(fn, [x])
    assert nn.AdaptiveAvgPool2d((2, 2))(x).shape == (2, 2, 2, 2)
    assert "output_size" in repr(nn.AdaptiveMaxPool2d(1))
    with pytest.raises(ValueError):
        F.adaptive_avg_pool2d(x, 0)


def test_interpolate_matches_pytorch_values():
    x = Tensor(np.array([[[[1.0, 2.0], [3.0, 4.0]]]]), requires_grad=True)
    near = F.interpolate(x, scale_factor=2)
    assert np.allclose(near.data[0, 0], np.kron([[1, 2], [3, 4]], np.ones((2, 2))))
    bil = F.interpolate(x, size=4, mode="bilinear")
    expected = [
        [1.0, 1.25, 1.75, 2.0],
        [1.5, 1.75, 2.25, 2.5],
        [2.5, 2.75, 3.25, 3.5],
        [3.0, 3.25, 3.75, 4.0],
    ]  # saída do torch.nn.functional.interpolate(..., align_corners=False)
    assert np.allclose(bil.data[0, 0], expected)
    ac = F.interpolate(x, size=3, mode="bilinear", align_corners=True)
    assert np.allclose(ac.data[0, 0], [[1, 1.5, 2], [2, 2.5, 3], [3, 3.5, 4]])
    y = T(1, 2, 3, 4, seed=15)
    assert gradcheck(lambda t: F.interpolate(t, size=(5, 7), mode="bilinear"), [y])
    assert gradcheck(lambda t: F.interpolate(t, scale_factor=(2, 1.5)), [y])
    assert nn.Upsample(scale_factor=2, mode="bilinear")(y).shape == (1, 2, 6, 8)
    with pytest.raises(ValueError):
        F.interpolate(y, size=2, scale_factor=2)
    with pytest.raises(ValueError):
        F.interpolate(y, size=2, mode="bicubic")
    with pytest.raises(ValueError):
        nn.Upsample(size=2, mode="area")


def test_pixel_shuffle_roundtrip():
    x = T(2, 8, 3, 3, seed=16)
    y = F.pixel_shuffle(x, 2)
    assert y.shape == (2, 2, 6, 6)
    assert np.allclose(F.pixel_unshuffle(y, 2).data, x.data)
    assert gradcheck(lambda t: F.pixel_shuffle(t, 2), [x])
    assert nn.PixelUnshuffle(2)(nn.PixelShuffle(2)(x)).shape == x.shape
    with pytest.raises(ValueError):
        F.pixel_shuffle(T(1, 3, 2, 2), 2)


# ----------------------------------------------------------- normalização
def test_group_and_instance_norm():
    x = T(3, 6, 4, 4, seed=17)
    gn = F.group_norm(x, 3)
    per_group = gn.data.reshape(3, 3, -1)
    assert np.allclose(per_group.mean(axis=-1), 0, atol=1e-7)
    assert np.allclose(per_group.var(axis=-1), 1, atol=1e-3)
    w, b = T(6, seed=18), T(6, seed=19)
    assert gradcheck(lambda x, w, b: F.group_norm(x, 2, w, b), [x, w, b])
    inorm = F.instance_norm(x)
    assert np.allclose(inorm.data.mean(axis=(2, 3)), 0, atol=1e-7)
    assert nn.GroupNorm(2, 6)(x).shape == x.shape and nn.InstanceNorm2d(6)(x).shape == x.shape
    assert list(nn.InstanceNorm2d(6).parameters()) == []
    assert len(list(nn.InstanceNorm2d(6, affine=True).parameters())) == 2
    with pytest.raises(ValueError):
        nn.GroupNorm(4, 6)
    with pytest.raises(ValueError):
        nn.GroupNorm(2, 6)(T(2, 4, 3))
    with pytest.raises(ValueError):
        nn.InstanceNorm2d(6)(T(2, 6, 3))


# --------------------------------------------------------------- ativações
ACTS = {
    "relu6": (F.relu6, lambda x: np.clip(x, 0, 6)),
    "hardtanh": (F.hardtanh, lambda x: np.clip(x, -1, 1)),
    "hardsigmoid": (F.hardsigmoid, lambda x: np.clip(x + 3, 0, 6) / 6),
    "hardswish": (F.hardswish, lambda x: x * np.clip(x + 3, 0, 6) / 6),
    "selu": (
        F.selu,
        lambda x: 1.0507009873554805 * np.where(
            x > 0, x, 1.6732632423543772 * np.expm1(np.minimum(x, 0))
        ),
    ),
    "mish": (F.mish, lambda x: x * np.tanh(np.logaddexp(0, x))),
    "softsign": (F.softsign, lambda x: x / (1 + np.abs(x))),
    "logsigmoid": (F.logsigmoid, lambda x: -np.logaddexp(0, -x)),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(ACTS))
def test_new_activations(name):
    fn, ref = ACTS[name]
    x = Tensor(np.linspace(-7.3, 7.1, 25), requires_grad=True)  # longe das quinas
    assert np.allclose(fn(x).data, ref(x.data))
    assert gradcheck(fn, [x])


def test_prelu_glu_and_modules():
    x = T(4, 3, 5, seed=20)
    w = Tensor(np.array([0.1, 0.2, 0.3]), requires_grad=True)
    out = F.prelu(x, w)
    ref = np.where(x.data > 0, x.data, x.data * w.data[None, :, None])
    assert np.allclose(out.data, ref)
    assert gradcheck(lambda x, w: F.prelu(x, w), [x, w])
    prelu = nn.PReLU(3)
    assert prelu(x).shape == x.shape and len(list(prelu.parameters())) == 1
    with pytest.raises(ValueError):
        F.prelu(x, Tensor(np.ones(2)))
    g = T(2, 6, seed=21)
    assert np.allclose(F.glu(g).data, g.data[:, :3] / (1 + np.exp(-g.data[:, 3:])))
    assert gradcheck(F.glu, [g])
    with pytest.raises(ValueError):
        F.glu(T(2, 5))
    for mod in (nn.SELU(), nn.ReLU6(), nn.Hardtanh(-2, 2), nn.Hardsigmoid(), nn.Hardswish(),
                nn.Mish(), nn.Softsign(), nn.LogSigmoid(), nn.GLU()):  # fmt: skip
        assert mod(g).shape[0] == 2
    with pytest.raises(ValueError):
        F.hardtanh(g, 1.0, -1.0)


# ------------------------------------------------------------------ perdas
def test_ranking_and_embedding_losses():
    x1, x2 = T(6, seed=22), T(6, seed=23)
    y = np.array([1, -1, 1, 1, -1, -1.0])
    mr = F.margin_ranking_loss(x1, x2, y, margin=0.3)
    assert np.isclose(mr.item(), np.maximum(0, -y * (x1.data - x2.data) + 0.3).mean())
    assert gradcheck(lambda a, b: F.margin_ranking_loss(a, b, y, 0.3), [x1, x2])
    d = Tensor(np.abs(rng(24).standard_normal(6)) + 0.1, requires_grad=True)
    he = F.hinge_embedding_loss(d, y, margin=1.0)
    assert np.isclose(he.item(), np.where(y == 1, d.data, np.maximum(0, 1 - d.data)).mean())
    a, b = T(6, 4, seed=25), T(6, 4, seed=26)
    ce = F.cosine_embedding_loss(a, b, y, margin=0.1)
    cos = (a.data * b.data).sum(1) / np.linalg.norm(a.data, axis=1) / np.linalg.norm(b.data, axis=1)
    assert np.isclose(ce.item(), np.where(y == 1, 1 - cos, np.maximum(0, cos - 0.1)).mean())
    assert gradcheck(lambda a, b: F.cosine_embedding_loss(a, b, y, 0.1), [a, b])
    with pytest.raises(ValueError):
        F.margin_ranking_loss(x1, x2, np.zeros(6))  # alvo deve ser ±1


def test_triplet_and_multi_margin():
    a, p, n = T(5, 3, seed=27), T(5, 3, seed=28), T(5, 3, seed=29)
    loss = F.triplet_margin_loss(a, p, n, margin=0.5)
    dp = np.linalg.norm(a.data - p.data + 1e-6, axis=1)
    dn = np.linalg.norm(a.data - n.data + 1e-6, axis=1)
    assert np.isclose(loss.item(), np.maximum(dp - dn + 0.5, 0).mean())
    assert gradcheck(lambda a, p, n: F.triplet_margin_loss(a, p, n, 0.5), [a, p, n])
    logits = T(4, 5, seed=30)
    y = np.array([0, 3, 4, 1])
    mm = F.multi_margin_loss(logits, y)
    x = logits.data
    ref = np.mean([
        sum(max(0, 1 - x[i, y[i]] + x[i, j]) for j in range(5) if j != y[i]) / 5 for i in range(4)
    ])  # fmt: skip
    assert np.isclose(mm.item(), ref)
    assert gradcheck(lambda t: F.multi_margin_loss(t, y, p=2), [logits])
    with pytest.raises(ValueError):
        F.multi_margin_loss(logits, y, p=3)
    with pytest.raises(ValueError):
        F.multi_margin_loss(logits, np.array([0, 9, 1, 1]))


def test_probabilistic_losses():
    pred, tgt = T(6, seed=31), rng(32).standard_normal(6)
    var = Tensor(np.abs(rng(33).standard_normal(6)) + 0.2, requires_grad=True)
    g = F.gaussian_nll_loss(pred, tgt, var)
    ref = 0.5 * (np.log(var.data) + (pred.data - tgt) ** 2 / var.data)
    assert np.isclose(g.item(), ref.mean())
    full = F.gaussian_nll_loss(pred, tgt, var, full=True).item()
    assert np.isclose(full, ref.mean() + 0.5 * math.log(2 * math.pi))
    assert gradcheck(lambda p, v: F.gaussian_nll_loss(p, tgt, v), [pred, var])
    with pytest.raises(ValueError):
        F.gaussian_nll_loss(pred, tgt, -1.0)
    counts = np.array([0.0, 1, 3, 2, 0, 5])
    pois = F.poisson_nll_loss(pred, counts)
    assert np.isclose(pois.item(), (np.exp(pred.data) - counts * pred.data).mean())
    rate = Tensor(np.abs(rng(34).standard_normal(6)) + 0.5, requires_grad=True)
    assert gradcheck(lambda r: F.poisson_nll_loss(r, counts, log_input=False), [rate])
    logits, t = T(8, seed=35), (rng(36).random(8) > 0.5).astype(float)
    focal = F.sigmoid_focal_loss(logits, t, alpha=-1, gamma=0.0)  # γ=0, sem α → BCE
    assert np.isclose(focal.item(), F.binary_cross_entropy_with_logits(logits, t).item())
    assert gradcheck(lambda z: F.sigmoid_focal_loss(z, t), [logits])


def test_new_loss_modules_and_basic_functions():
    a, b = T(4, 3, seed=37), T(4, 3, seed=38)
    y = np.array([1, -1, 1, -1.0])
    assert nn.MarginRankingLoss(0.1)(a[:, 0], b[:, 0], y).item() >= 0
    assert nn.HingeEmbeddingLoss()(a[:, 0].abs(), y).item() >= 0
    assert nn.CosineEmbeddingLoss()(a, b, y).item() >= 0
    assert nn.TripletMarginLoss()(a, b, b * 2).item() >= 0
    assert nn.MultiMarginLoss()(a, np.array([0, 1, 2, 0])).item() >= 0
    assert nn.GaussianNLLLoss()(a, b.data, np.ones((4, 3))).item() == pytest.approx(
        0.5 * ((a.data - b.data) ** 2).mean()
    )
    assert np.isfinite(nn.PoissonNLLLoss()(a, np.ones((4, 3))).item())
    assert nn.FocalLoss()(a, (b.data > 0).astype(float)).item() >= 0
    nrm = F.normalize(a, axis=1)
    assert np.allclose(np.linalg.norm(nrm.data, axis=1), 1.0)
    assert gradcheck(lambda t: F.normalize(t, axis=1), [a])
    dist = F.pairwise_distance(a, b)
    assert np.allclose(dist.data, np.linalg.norm(a.data - b.data + 1e-6, axis=1))


def test_bilinear_layer():
    x1, x2 = T(3, 4, seed=39), T(3, 5, seed=40)
    w, bias = T(2, 4, 5, seed=41), T(2, seed=42)
    out = F.bilinear(x1, x2, w, bias)
    assert np.allclose(out.data, np.einsum("ni,kij,nj->nk", x1.data, w.data, x2.data) + bias.data)
    assert gradcheck(lambda a, b, w: F.bilinear(a, b, w), [x1, x2, w])
    layer = nn.Bilinear(4, 5, 2, rng=rng())
    assert layer(x1, x2).shape == (3, 2) and "in1_features=4" in repr(layer)
    with pytest.raises(ValueError):
        layer(x1, T(2, 5))


# ------------------------------------------------------------ Transformer
def test_transformer_decoder_and_full_model():
    dec_layer = nn.TransformerDecoderLayer(8, 2, 16, dropout=0.0, batch_first=True, rng=rng(1))
    tgt, memory = T(2, 5, 8, seed=43), T(2, 7, 8, seed=44)
    out = dec_layer(tgt, memory, tgt_is_causal=True)
    assert out.shape == (2, 5, 8)
    mask = nn.Transformer.generate_square_subsequent_mask(5)
    assert mask[0, 1] == -np.inf and mask[1, 0] == 0.0
    assert np.allclose(dec_layer(tgt, memory, tgt_mask=mask).data, out.data)  # aditiva = causal
    assert gradcheck(lambda t, m: dec_layer(t, m, tgt_is_causal=True), [tgt, memory])
    pre = nn.TransformerDecoderLayer(8, 2, 16, 0.0, "gelu", batch_first=True, norm_first=True)
    assert pre(tgt, memory).shape == (2, 5, 8)
    decoder = nn.TransformerDecoder(dec_layer, 2, norm=nn.LayerNorm(8))
    assert decoder(tgt, memory).shape == (2, 5, 8)
    model = nn.Transformer(8, 2, 2, 2, 16, dropout=0.0, batch_first=True, rng=rng(2))
    y = model(T(2, 7, 8, seed=45), tgt, tgt_is_causal=True)
    assert y.shape == (2, 5, 8) and "d_model=8" in repr(model)
    y.sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    with pytest.raises(ValueError):
        nn.TransformerDecoderLayer(8, 2, activation="swish")
    with pytest.raises(ValueError):
        nn.TransformerDecoder(dec_layer, 0)


# ------------------------------------------------------------------ poda
def test_l1_pruning_masks_forward_and_gradients():
    lin = nn.Linear(10, 4, rng=rng(3))
    weight_obj = lin.weight
    opt = mt.optim.SGD(lin.parameters(), lr=0.1)
    nn.prune.l1_unstructured(lin, "weight", amount=0.5)
    assert nn.prune.is_pruned(lin, "weight") and nn.prune.is_pruned(lin)
    assert lin.weight_orig is weight_obj  # otimizador continua válido
    mask = lin.weight_mask
    assert mask.sum() == 20 and np.isclose(nn.prune.sparsity(lin.weight), 0.5)
    kept = np.abs(weight_obj.data[mask == 1]).min()
    assert kept >= np.abs(weight_obj.data[mask == 0]).max()  # podou os menores |w|
    x = Tensor(rng(4).standard_normal((3, 10)))
    out = lin(x)
    assert np.allclose(out.data, x.data @ (weight_obj.data * mask).T + lin.bias.data)
    out.sum().backward()
    assert np.allclose(weight_obj.grad[mask == 0], 0.0)
    opt.step()
    assert np.allclose(lin(x).data, x.data @ (weight_obj.data * mask).T + lin.bias.data)
    assert set(lin.state_dict()) == {"bias", "weight_orig", "weight_mask"}
    nn.prune.l1_unstructured(lin, "weight", amount=0.5)  # poda iterativa: 50% dos vivos
    assert lin.weight_mask.sum() == 10
    nn.prune.remove(lin, "weight")
    assert lin.weight is weight_obj and not nn.prune.is_pruned(lin)
    assert (weight_obj.data == 0).sum() == 30 and "weight_orig" not in lin.state_dict()


def test_random_and_global_pruning_and_errors():
    a, b = nn.Linear(10, 10, rng=rng(5)), nn.Linear(10, 2, rng=rng(6))
    b.weight.data *= 100  # pesos grandes: a poda global deve preservá-los
    nn.prune.global_unstructured([(a, "weight"), (b, "weight")], amount=0.5)
    assert a.weight_mask.sum() + b.weight_mask.sum() == 60
    assert b.weight_mask.sum() == 20  # nenhum peso grande foi podado
    model = nn.Sequential(a, nn.ReLU(), b)
    # 60 pesos podados + 12 biases (inicializados em zero) de 132 parâmetros
    assert np.isclose(nn.prune.sparsity(model), (60 + 12) / 132)
    c = nn.Linear(10, 10, rng=rng(7))
    nn.prune.random_unstructured(c, "weight", amount=7, rng=rng(8))
    assert c.weight_mask.sum() == 93
    with pytest.raises(ValueError):
        nn.prune.l1_unstructured(nn.Linear(2, 2), amount=1.5)
    with pytest.raises(ValueError):
        nn.prune.l1_unstructured(nn.Linear(2, 2), amount=9)
    with pytest.raises(TypeError):
        nn.prune.l1_unstructured(nn.Linear(2, 2), "nao_existe")
    with pytest.raises(TypeError):
        nn.prune.l1_unstructured(nn.Linear(2, 2), amount="metade")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        nn.prune.remove(nn.Linear(2, 2))
    with pytest.raises(ValueError):
        nn.prune.global_unstructured([], 0.5)
    assert nn.prune.sparsity(np.zeros(0)) == 0.0


# ---------------------------------------------------------------- summary
def test_summary_table():
    model = nn.Sequential(
        nn.Conv2d(1, 4, 3, padding=1, rng=rng()),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(4 * 4 * 4, 10, rng=rng()),
    )
    model.train()
    text = nn.utils.summary(model, np.zeros((2, 1, 8, 8)))
    assert "Conv2d" in text and "(2, 4, 8, 8)" in text and "(2, 10)" in text
    assert f"{model.num_parameters():,}" in text and "MB" in text
    assert model.training  # o modo original é restaurado
    lstm_text = nn.utils.summary(nn.LSTM(3, 5, batch_first=True), np.zeros((2, 4, 3)))
    assert "LSTM" in lstm_text and "(2, 4, 5)" in lstm_text
    shallow = nn.utils.summary(nn.Sequential(nn.Sequential(nn.Linear(2, 2))), np.zeros((1, 2)),
                               max_depth=1)  # fmt: skip
    assert "Linear" not in shallow
