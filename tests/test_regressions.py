"""Regressões: bugs corrigidos e validações de entrada."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from minitorch import F, nn, optim
from minitorch.clip import clip_grad
from minitorch.data import DataLoader, Dataset, TensorDataset
from minitorch.mse import mse
from minitorch.schedule import step_lr
from minitorch.tensor import Tensor, is_grad_enabled, no_grad


# ------------------------------------------------------------------ reduções
class TestReductions:
    def test_sum_negative_axis_tuple(self):
        x = Tensor(np.ones((2, 3, 4)), requires_grad=True)
        w = Tensor(np.array([1.0, 5.0]))
        (x.sum(axis=(-1, -2)) * w).sum().backward()
        expected = np.broadcast_to(np.array([1.0, 5.0])[:, None, None], (2, 3, 4))
        assert np.allclose(x.grad, expected)

    def test_mean_negative_axis_tuple(self):
        x = Tensor(np.ones((2, 3, 4)), requires_grad=True)
        w = Tensor(np.array([12.0, 24.0]))
        (x.mean(axis=(-1, -2)) * w).sum().backward()
        expected = np.broadcast_to(np.array([1.0, 2.0])[:, None, None], (2, 3, 4))
        assert np.allclose(x.grad, expected)

    def test_sum_keepdims_and_single_negative_axis(self):
        x = Tensor(np.ones((2, 3)), requires_grad=True)
        x.sum(axis=-1, keepdims=True).sum().backward()
        assert np.allclose(x.grad, np.ones((2, 3)))

    def test_max_global_is_scalar(self):
        x = Tensor(np.array([[1.0, 5.0, 2.0], [0.0, 3.0, 4.0]]), requires_grad=True)
        m = x.max()
        assert m.shape == ()
        m.backward()
        expected = np.zeros((2, 3))
        expected[0, 1] = 1.0
        assert np.allclose(x.grad, expected)

    def test_max_axis_splits_ties(self):
        x = Tensor(np.array([[1.0, 3.0, 3.0]]), requires_grad=True)
        x.max(axis=1).sum().backward()
        assert np.allclose(x.grad, [[0.0, 0.5, 0.5]])


# ----------------------------------------------------------------- pow/clone
class TestPowCloneItem:
    def test_pow_grad_base(self):
        x = Tensor([2.0], requires_grad=True)
        (x**3).sum().backward()
        assert np.allclose(x.grad, [12.0])

    def test_pow_grad_exponent(self):
        y = Tensor([3.0], requires_grad=True)
        (Tensor([2.0]) ** y).sum().backward()
        assert np.allclose(y.grad, [8.0 * np.log(2.0)])

    def test_pow_at_zero_emits_no_numpy_warning(self):
        x = Tensor([0.0], requires_grad=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (x**0.5).sum().backward()
        assert np.isinf(x.grad).all()

    def test_clone_stays_in_graph_and_copies_data(self):
        x = Tensor([1.0, 2.0], requires_grad=True)
        c = x.clone()
        assert c.requires_grad and c.data is not x.data
        (c * 3).sum().backward()
        assert np.allclose(x.grad, [3.0, 3.0])

    def test_item_rejects_non_scalar(self):
        with pytest.raises(ValueError):
            Tensor([1.0, 2.0]).item()
        assert Tensor([[4.0]]).item() == 4.0


# ------------------------------------------------------------------ no_grad
class TestNoGrad:
    def test_ops_not_recorded_inside(self):
        x = Tensor([1.0, 2.0], requires_grad=True)
        with no_grad():
            y = (x * 2).sum()
            assert not is_grad_enabled()
        assert not y.requires_grad and y._ctx is None
        assert is_grad_enabled()
        assert (x * 2).requires_grad

    def test_nested_and_exception_restore_state(self):
        with no_grad():
            with no_grad():
                pass
            assert not is_grad_enabled()
        assert is_grad_enabled()
        with pytest.raises(RuntimeError):
            with no_grad():
                raise RuntimeError("boom")
        assert is_grad_enabled()

    def test_model_forward_has_no_graph(self):
        model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
        with no_grad():
            out = model(Tensor(np.ones((5, 3))))
        assert not out.requires_grad and out._ctx is None


# -------------------------------------------------------------- functional
class TestFunctionalValidation:
    def test_cross_entropy_accepts_ndarray_targets(self):
        logits = Tensor(np.zeros((2, 3)), requires_grad=True)
        loss = F.cross_entropy(logits, np.array([0, 2]))
        assert np.isclose(loss.item(), np.log(3.0))

    def test_cross_entropy_rejects_bad_inputs(self):
        with pytest.raises(ValueError):
            F.cross_entropy(Tensor(np.zeros((2, 3))), np.array([0, 3]))  # fora de [0, C)
        with pytest.raises(ValueError):
            F.cross_entropy(Tensor(np.zeros((2, 3))), np.array([0, -1]))
        with pytest.raises(ValueError):
            F.cross_entropy(Tensor(np.zeros((2, 3))), np.array([0]))  # N errado
        with pytest.raises(ValueError):
            F.cross_entropy(Tensor(np.zeros(3)), np.array([0]))  # logits 1-D

    def test_mse_loss_accepts_ndarray_target(self):
        pred = Tensor([1.0, 2.0], requires_grad=True)
        assert np.isclose(F.mse_loss(pred, np.array([1.0, 4.0])).item(), 2.0)

    def test_conv2d_rejects_bad_shapes(self):
        x = Tensor(np.zeros((1, 2, 4, 4)))
        with pytest.raises(ValueError):
            F.conv2d(x, Tensor(np.zeros((1, 3, 3, 3))))  # canais incompatíveis
        with pytest.raises(ValueError):
            F.conv2d(x, Tensor(np.zeros((1, 2, 5, 5))))  # kernel > entrada
        with pytest.raises(ValueError):
            F.conv2d(Tensor(np.zeros((2, 4, 4))), Tensor(np.zeros((1, 2, 3, 3))))  # não 4D
        with pytest.raises(ValueError):
            F.conv2d(x, Tensor(np.zeros((1, 2, 3, 3))), stride=0)


# ---------------------------------------------------------------------- nn
class TestModule:
    def test_attribute_set_to_none_unregisters_parameter(self):
        lin = nn.Linear(2, 2)
        assert len(list(lin.parameters())) == 2
        lin.bias = None
        assert len(list(lin.parameters())) == 1
        assert lin(Tensor(np.ones((1, 2)))).shape == (1, 2)

    def test_missing_super_init_is_reported(self):
        class Bad(nn.Module):
            def __init__(self):  # esquece super().__init__()
                self.w = nn.Parameter(np.zeros(2))

        with pytest.raises(AttributeError):
            Bad()

    def test_shared_parameters_are_not_duplicated(self):
        shared = nn.Linear(2, 2)
        seq = nn.Sequential(shared, nn.ReLU(), shared)
        assert len(list(seq.parameters())) == 2

    def test_nested_repr_is_indented(self):
        r = repr(nn.Sequential(nn.Sequential(nn.Linear(2, 2))))
        assert "\n    (0): Linear(" in r

    def test_linear_and_conv_rng_is_reproducible(self):
        a = nn.Linear(3, 4, rng=np.random.default_rng(1))
        b = nn.Linear(3, 4, rng=np.random.default_rng(1))
        assert np.array_equal(a.weight.data, b.weight.data)
        c = nn.Conv2d(1, 2, 3, rng=np.random.default_rng(2))
        d = nn.Conv2d(1, 2, 3, rng=np.random.default_rng(2))
        assert np.array_equal(c.weight.data, d.weight.data)


# ------------------------------------------------------------------- optim
class TestOptim:
    def test_empty_params_and_negative_lr_rejected(self):
        with pytest.raises(ValueError):
            optim.SGD([], lr=0.1)
        with pytest.raises(ValueError):
            optim.Adam([nn.Parameter(np.zeros(1))], lr=-1.0)

    def test_sgd_momentum_math(self):
        p = nn.Parameter(np.array([1.0]))
        opt = optim.SGD([p], lr=0.1, momentum=0.9)
        p.grad = np.array([1.0])
        opt.step()
        assert np.allclose(p.data, [0.9])
        opt.step()  # v = 0.9*1 + 1 = 1.9 → p = 0.9 - 0.19
        assert np.allclose(p.data, [0.71])

    def test_adam_first_step_is_lr_sized(self):
        p = nn.Parameter(np.array([1.0]))
        p.grad = np.array([0.5])
        optim.Adam([p], lr=0.1).step()
        assert np.allclose(p.data, [0.9], atol=1e-6)


# -------------------------------------------------------------------- data
class _Squares(Dataset):
    def __len__(self):
        return 5

    def __getitem__(self, i):
        return np.array([i, i * i], dtype=float), i


class TestData:
    def test_generic_dataset_path(self):
        batches = list(DataLoader(_Squares(), batch_size=2))
        assert len(batches) == 3
        assert batches[0][0].shape == (2, 2)
        assert np.allclose(batches[2][1].data, [4])

    def test_shuffle_is_reproducible_with_seed(self):
        ds = TensorDataset(np.arange(20.0).reshape(10, 2), np.arange(10))
        a = [b[1].data.tolist() for b in DataLoader(ds, batch_size=4, shuffle=True, seed=3)]
        b = [b[1].data.tolist() for b in DataLoader(ds, batch_size=4, shuffle=True, seed=3)]
        assert a == b
        assert sorted(sum(a, [])) == list(range(10))

    def test_drop_last(self):
        ds = TensorDataset(np.zeros((10, 2)))
        loader = DataLoader(ds, batch_size=4, drop_last=True)
        assert len(loader) == 2 and len(list(loader)) == 2

    def test_validation_errors(self):
        with pytest.raises(ValueError):
            TensorDataset()
        with pytest.raises(ValueError):
            TensorDataset(np.zeros((3, 2)), np.zeros(4))
        with pytest.raises(ValueError):
            DataLoader(TensorDataset(np.zeros((3, 2))), batch_size=0)


# ------------------------------------------------------- clip / mse / schedule
class TestSmallUtils:
    def test_clip_grad_scalars_and_arrays(self):
        assert np.allclose(clip_grad([3.0, 4.0], 1.0), [0.6, 0.8])
        out = clip_grad([np.array([3.0, 0.0]), np.array([0.0, 4.0])], 2.5)
        assert np.allclose(out[0], [1.5, 0.0]) and np.allclose(out[1], [0.0, 2.0])

    def test_clip_grad_noop_cases(self):
        assert clip_grad([0.3, 0.4], 1.0) == [0.3, 0.4]
        assert clip_grad([0.0, 0.0], 1.0) == [0.0, 0.0]
        with pytest.raises(ValueError):
            clip_grad([1.0], -1.0)

    def test_mse(self):
        assert mse([1, 2], [1, 4]) == 2.0
        assert mse([], []) == 0.0
        with pytest.raises(ValueError):
            mse([1], [1, 2])

    def test_step_lr(self):
        assert step_lr(1.0, 0) == 1.0
        assert np.isclose(step_lr(1.0, 10), 0.1)
        assert np.isclose(step_lr(1.0, 25), 0.01)
        with pytest.raises(ValueError):
            step_lr(1.0, 3, step=0)
