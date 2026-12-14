import numpy as np
import pytest

from minitorch.models import UNet, VisionTransformer
from minitorch.nn import DepthwiseSeparableConv2d, InvertedResidual, StochasticDepth
from minitorch.optim import Adafactor
from minitorch.tensor import Tensor


def test_adafactor_updates_matrix_with_factored_state_and_restores():
    p = Tensor(np.ones((4, 6)), requires_grad=True)
    optimizer = Adafactor([p], lr=0.01, scale_parameter=False, relative_step=False)
    p.grad = np.ones_like(p.data)
    optimizer.step()
    state = optimizer.state_dict()
    assert state["state.0.exp_avg_sq_row"].shape == (4, 1)
    assert state["state.0.exp_avg_sq_col"].shape == (1, 6)
    restored_p = Tensor(np.ones((4, 6)), requires_grad=True)
    restored = Adafactor([restored_p], lr=0.01, scale_parameter=False, relative_step=False)
    restored.load_state_dict(state)
    assert np.allclose(restored.state[0]["exp_avg_sq_row"], optimizer.state[0]["exp_avg_sq_row"])


def test_adafactor_uses_full_state_for_vectors_and_supports_momentum():
    p = Tensor(np.ones(5), requires_grad=True)
    optimizer = Adafactor([p], lr=0.02, beta1=0.9, weight_decay=0.01, scale_parameter=False)
    p.grad = np.arange(1, 6, dtype=np.float64)
    optimizer.step()
    assert optimizer.state[0]["exp_avg_sq"].shape == p.shape
    assert optimizer.state[0]["exp_avg"].shape == p.shape


def test_adafactor_rejects_invalid_gradients_and_hyperparameters():
    p = Tensor(np.ones((2, 2)), requires_grad=True)
    with pytest.raises(ValueError):
        Adafactor([p], clip_threshold=0)
    optimizer = Adafactor([p])
    p.grad = np.full_like(p.data, np.nan)
    with pytest.raises(FloatingPointError):
        optimizer.step()


def test_adafactor_rejects_corrupt_factored_state_shape():
    p = Tensor(np.ones((3, 4)), requires_grad=True)
    opt = Adafactor([p])
    state = opt.state_dict()
    state["state.0.exp_avg_sq_row"] = np.zeros((99, 1))
    with pytest.raises(ValueError, match="shape .* incompatível"):
        opt.load_state_dict(state)


def test_vit_forward_backward_and_shape_contract():
    model = VisionTransformer(
        image_size=8, patch_size=4, in_channels=1, num_classes=3,
        embed_dim=16, depth=2, num_heads=4, rng=np.random.default_rng(4),
    )
    x = Tensor(np.random.default_rng(2).normal(size=(2, 1, 8, 8)))
    logits = model(x)
    assert logits.shape == (2, 3)
    logits.sum().backward()
    assert model.class_token.grad is not None
    assert model.patch_embed.projection.weight.grad is not None
    with pytest.raises(ValueError, match="espera imagem"):
        model(Tensor(np.zeros((2, 1, 12, 12))))


def test_vit_rejects_invalid_architecture_dimensions():
    with pytest.raises(ValueError, match="divisível"):
        VisionTransformer(image_size=10, patch_size=4)
    with pytest.raises(ValueError, match="divisível por num_heads"):
        VisionTransformer(image_size=8, patch_size=4, embed_dim=15, num_heads=4)


def test_unet_forward_backward_and_divisibility_contract():
    model = UNet(
        in_channels=1, num_classes=2, base_channels=4, depth=2, rng=np.random.default_rng(3)
    )
    x = Tensor(np.random.default_rng(1).normal(size=(2, 1, 16, 20)))
    output = model(x)
    assert output.shape == (2, 2, 16, 20)
    output.sum().backward()
    assert model.head.weight.grad is not None
    with pytest.raises(ValueError, match="divisíveis"):
        model(Tensor(np.zeros((1, 1, 15, 16))))


def test_stochastic_depth_is_identity_in_eval_and_shape_preserving_in_train():
    layer = StochasticDepth(0.5, rng=np.random.default_rng(10))
    x = Tensor(np.ones((16, 4, 3)))
    layer.eval()
    assert np.array_equal(layer(x).data, x.data)
    layer.train()
    y = layer(x)
    assert y.shape == x.shape
    assert set(np.unique(y.data)).issubset({0.0, 2.0})


def test_stochastic_depth_rejects_probability_one():
    with pytest.raises(ValueError):
        StochasticDepth(1.0)


def test_depthwise_separable_and_inverted_residual_preserve_expected_shapes():
    rng = np.random.default_rng(51)
    x = Tensor(rng.normal(size=(2, 4, 12, 12)))
    separable = DepthwiseSeparableConv2d(4, 7, kernel_size=3, padding=1, rng=rng)
    y = separable(x)
    assert y.shape == (2, 7, 12, 12)
    block = InvertedResidual(4, 4, stride=1, expansion=2, rng=rng)
    z = block(x)
    assert z.shape == x.shape
    z.mean().backward()
    assert block.layers[0].weight.grad is not None


def test_mobilenetv2_forward_backward_and_input_validation():
    from minitorch.models import MobileNetV2

    model = MobileNetV2(
        num_classes=5, in_channels=1, width_mult=0.25, dropout=0.0, rng=np.random.default_rng(52)
    )
    x = Tensor(np.random.default_rng(53).normal(size=(2, 1, 32, 32)))
    logits = model(x)
    assert logits.shape == (2, 5)
    logits.mean().backward()
    assert model.classifier.weight.grad is not None
    with pytest.raises(ValueError, match="espera"):
        model(Tensor(np.zeros((2, 3, 32, 32))))
