"""Explicabilidade (saliência, IG, SmoothGrad, Grad-CAM, oclusão) e ataques (FGSM, PGD)."""

from __future__ import annotations

import numpy as np
import pytest

from minitorch import adversarial as A
from minitorch import datasets, explain, models, nn, optim
from minitorch import functional as F
from minitorch.tensor import Tensor


def _linear_model():
    lin = nn.Linear(4, 3, rng=np.random.default_rng(0))
    return lin


def test_saliency_of_linear_model_is_the_weight_row():
    lin = _linear_model()
    x = np.random.default_rng(1).normal(size=(5, 4))
    sal = explain.saliency(lin, x, target=2, absolute=False)
    np.testing.assert_allclose(sal, np.tile(lin.weight.data[2], (5, 1)))
    np.testing.assert_allclose(explain.saliency(lin, x, target=2), np.abs(sal))
    np.testing.assert_allclose(explain.input_x_gradient(lin, x, target=2), x * sal)
    default = explain.saliency(lin, x, absolute=False)  # alvo = classe prevista
    pred = lin(Tensor(x)).data.argmax(1)
    np.testing.assert_allclose(default, lin.weight.data[pred])


def test_integrated_gradients_completeness():
    model = nn.Sequential(
        nn.Linear(4, 8, rng=np.random.default_rng(0)),
        nn.Tanh(),
        nn.Linear(8, 3, rng=np.random.default_rng(1)),
    )
    x = np.random.default_rng(2).normal(size=(6, 4))
    attr, delta = explain.integrated_gradients(model, x, target=1, steps=200, return_delta=True)
    assert attr.shape == x.shape
    assert np.abs(delta).max() < 1e-4  # Σ atribuições = f(x) − f(0)
    base = np.full(4, 0.5)
    attr_b, delta_b = explain.integrated_gradients(
        model, x, target=np.arange(6) % 3, baseline=base, steps=200, return_delta=True
    )
    assert np.abs(delta_b).max() < 1e-4
    lin = _linear_model()  # modelo linear: IG = (x − x′)·w exatamente
    np.testing.assert_allclose(
        explain.integrated_gradients(lin, x, target=0, steps=1), x * lin.weight.data[0]
    )
    with pytest.raises(ValueError):
        explain.integrated_gradients(lin, x, steps=0)


def test_smoothgrad_reduces_to_saliency_without_noise():
    model = nn.Sequential(
        nn.Linear(4, 8, rng=np.random.default_rng(0)),
        nn.Tanh(),
        nn.Linear(8, 2, rng=np.random.default_rng(1)),
    )
    x = np.random.default_rng(2).normal(size=(3, 4))
    np.testing.assert_allclose(
        explain.smoothgrad(model, x, target=1, noise_level=0.0, n_samples=3),
        explain.saliency(model, x, target=1),
    )
    sg = explain.smoothgrad(model, x, target=1, n_samples=20, rng=np.random.default_rng(0))
    assert sg.shape == x.shape and np.all(sg >= 0)
    assert (
        explain.smoothgrad(model, x, absolute=False, rng=np.random.default_rng(0)).shape == x.shape
    )


def _shapes_cnn():
    X, y = datasets.make_shapes(150, size=12, seed=0)
    rng = np.random.default_rng(0)
    conv = nn.Conv2d(1, 6, 3, padding=1, rng=rng)
    net = nn.Sequential(
        conv, nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(6 * 36, 3, rng=rng)
    )
    opt = optim.Adam(net.parameters(), lr=0.01)
    for _ in range(40):
        opt.zero_grad()
        F.cross_entropy(net(Tensor(X)), y).backward()
        opt.step()
    return net, conv, X, y


def test_grad_cam_and_occlusion_on_cnn():
    net, conv, X, y = _shapes_cnn()
    net.train()
    cam = explain.grad_cam(net, conv, X[:4])
    assert cam.shape == (4, 12, 12) and cam.min() >= 0 and cam.max() <= 1
    assert net.training  # modo restaurado
    raw = explain.grad_cam(net, conv, X[:2], target=0, upsample=False, normalize=False)
    assert raw.shape == (2, 12, 12)
    pool = net[2]
    small = explain.grad_cam(net, pool, X[:2], upsample=False)
    assert small.shape == (2, 6, 6)
    big = explain.grad_cam(net, pool, X[:2])
    assert big.shape == (2, 12, 12)
    occ = explain.occlusion(net, X[:2], window=4, stride=4)
    assert occ.shape == (2, 12, 12) and np.isfinite(occ).all()
    with pytest.raises(ValueError):
        explain.grad_cam(net, net[4], X[:2])  # Linear: ativação 2-D
    with pytest.raises(ValueError):
        explain.occlusion(net, X[:2, 0, 0])
    with pytest.raises(ValueError):
        explain.occlusion(net, X[:2], window=0)
    with pytest.raises(ValueError):
        explain.saliency(lambda t: t.sum(axis=1), np.ones((2, 3)))


def _moons_model():
    X, y = datasets.make_moons(300, noise=0.1, seed=0)
    model = models.MLP(2, [32, 32], 2, rng=np.random.default_rng(0))
    opt = optim.Adam(model.parameters(), lr=0.02)
    for _ in range(200):
        opt.zero_grad()
        F.cross_entropy(model(Tensor(X)), y).backward()
        opt.step()
    return model, X, y


def test_fgsm_and_pgd_reduce_accuracy_within_budget():
    model, X, y = _moons_model()
    clean = float((model(Tensor(X)).data.argmax(1) == y).mean())
    assert clean > 0.95
    eps = 0.3
    x_fgsm = A.fgsm(model, X, y, eps)
    assert np.abs(x_fgsm - X).max() <= eps + 1e-12
    x_pgd = A.pgd(model, X, y, eps, steps=20, rng=np.random.default_rng(0))
    assert np.abs(x_pgd - X).max() <= eps + 1e-12
    acc_fgsm = A.adversarial_accuracy(model, X, y, "fgsm", epsilon=eps)
    acc_pgd = A.adversarial_accuracy(
        model, X, y, "pgd", epsilon=eps, steps=20, rng=np.random.default_rng(0)
    )
    assert acc_pgd <= acc_fgsm < clean - 0.2
    x_l2 = A.pgd(model, X, y, 0.5, norm="l2", steps=20, rng=np.random.default_rng(0))
    assert np.sqrt(((x_l2 - X) ** 2).sum(1)).max() <= 0.5 + 1e-9
    assert A.fgsm(model, X, y, 0.0).tolist() == X.tolist()


def test_targeted_attack_and_clipping():
    model, X, y = _moons_model()
    target = 1 - y
    x_t = A.pgd(model, X, target, 0.5, steps=30, targeted=True, rng=np.random.default_rng(0))
    hit = (model(Tensor(x_t)).data.argmax(1) == target).mean()
    assert hit > 0.6
    x_c = A.fgsm(model, X, y, 5.0, clip=(-1.0, 1.0))
    assert x_c.min() >= -1.0 and x_c.max() <= 1.0
    x_ct = A.fgsm(model, X, target, 0.1, targeted=True)
    assert x_ct.shape == X.shape
    x_nr = A.pgd(model, X, y, 0.2, random_start=False, steps=2, clip=(-2.0, 3.0))
    assert np.abs(x_nr - X).max() <= 0.2 + 1e-12
    for bad in (dict(norm="l1"), dict(steps=0)):
        with pytest.raises(ValueError):
            A.pgd(model, X, y, 0.1, **bad)
    with pytest.raises(ValueError):
        A.fgsm(model, X, y, -1.0)
    with pytest.raises(ValueError):
        A.adversarial_accuracy(model, X, y, "cw", epsilon=0.1)
