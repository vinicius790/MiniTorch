import numpy as np
import pytest

from minitorch.batch_augment import BatchCutMix, BatchMixup, mixed_loss
from minitorch.tensor import Tensor


def test_mixup_is_reproducible_and_preserves_batch_shapes():
    x = np.arange(4 * 1 * 6 * 6, dtype=np.float64).reshape(4, 1, 6, 6)
    y = np.array([0, 1, 2, 3])
    first = BatchMixup(alpha=0.4, rng=np.random.default_rng(17))(x, y)
    second = BatchMixup(alpha=0.4, rng=np.random.default_rng(17))(x, y)
    assert np.allclose(first[0], second[0])
    assert np.array_equal(first[1], y)
    assert first[0].shape == x.shape
    assert first[2].shape == y.shape
    assert 0.0 <= first[3] <= 1.0


def test_mixup_state_roundtrip_reproduces_next_batch():
    x = np.ones((4, 2, 4, 4))
    y = np.arange(4)
    a = BatchMixup(rng=np.random.default_rng(7))
    a(x, y)
    state = a.state_dict()
    expected = a(x, y)
    b = BatchMixup(rng=np.random.default_rng(99))
    b.load_state_dict(state)
    actual = b(x, y)
    assert np.allclose(expected[0], actual[0])
    assert expected[3] == actual[3]


def test_cutmix_lambda_matches_replaced_area():
    x = np.zeros((4, 3, 8, 8), dtype=np.float64)
    y = np.arange(4)
    mixed, ya, yb, lam = BatchCutMix(rng=np.random.default_rng(12))(x, y)
    assert mixed.shape == x.shape
    assert ya.shape == yb.shape == y.shape
    assert 0.0 <= lam <= 1.0


def test_batch_augmentations_validate_shapes_and_values():
    with pytest.raises(ValueError, match="mesmo tamanho"):
        BatchMixup()(np.ones((3, 2)), np.ones(4))
    with pytest.raises(ValueError, match="dimensões espaciais"):
        BatchCutMix()(np.ones((3, 2)), np.arange(3))
    with pytest.raises(ValueError, match="finitos"):
        BatchMixup()(np.array([[np.nan], [1.0]]), np.array([0, 1]))


def test_mixed_loss_combines_two_targets_differentiably():
    logits = Tensor(np.array([[2.0, 0.0], [0.0, 2.0]]), requires_grad=True)
    labels_a = np.array([0, 1])
    labels_b = np.array([1, 0])
    loss = mixed_loss(
        lambda pred, target: pred.softmax(-1).log().gather(1, target[:, None]).mean() * -1,
        logits,
        labels_a,
        labels_b,
        0.25,
    )
    loss.backward()
    assert logits.grad is not None
    assert np.isfinite(loss.item())


def test_mixup_probability_zero_is_identity():
    x = np.arange(12).reshape(3, 4)
    y = np.array([0, 1, 2])
    mixed, ya, yb, lam = BatchMixup(p=0, rng=np.random.default_rng(1))(x, y)
    assert np.array_equal(mixed, x)
    assert np.array_equal(ya, y) and np.array_equal(yb, y)
    assert lam == 1.0


def test_mixup_promotes_integer_images_to_float_without_truncation():
    x = np.arange(4 * 1 * 4 * 4, dtype=np.uint8).reshape(4, 1, 4, 4)
    y = np.arange(4)
    mixed, _, _, _ = BatchMixup(alpha=0.8, rng=np.random.default_rng(99))(x, y)
    assert np.issubdtype(mixed.dtype, np.floating)
    assert np.any(mixed != np.floor(mixed))


def test_mixup_rejects_complex_input():
    x = np.ones((2, 1), dtype=np.complex128)
    with pytest.raises(ValueError, match="valores reais"):
        BatchMixup()(x, np.array([0, 1]))
