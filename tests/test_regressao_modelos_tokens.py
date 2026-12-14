"""Índices de tokens fracionários são erro (antes eram truncados); MobileNetV2 usa a regra do torchvision."""

import numpy as np
import pytest

from minitorch.models import GPT, MobileNetV2, TransformerLM


def _gpt():
    return GPT(
        vocab_size=10, block_size=8, d_model=8, n_heads=2, n_layers=1, rng=np.random.default_rng(0)
    )


def _lm():
    return TransformerLM(
        vocab_size=10, d_model=8, n_heads=2, n_layers=1, rng=np.random.default_rng(0)
    )


@pytest.mark.parametrize("make", [_gpt, _lm])
def test_fractional_token_id_is_rejected(make):
    with pytest.raises(ValueError, match="inteiros"):
        make()(np.array([[1.0, 2.7, 3.0]]))


@pytest.mark.parametrize("make", [_gpt, _lm])
def test_integral_float_token_ids_are_accepted(make):
    m = make()
    assert np.allclose(m(np.array([[1.0, 2.0, 3.0]])).data, m(np.array([[1, 2, 3]])).data)


@pytest.mark.parametrize("make", [_gpt, _lm])
def test_generate_rejects_fractional_prompt(make):
    with pytest.raises(ValueError, match="inteiros"):
        make().generate(np.array([[1.5, 2.0]]), max_new_tokens=1, rng=np.random.default_rng(0))


def test_mobilenet_channels_match_torchvision_rule():
    stem = MobileNetV2(num_classes=3, width_mult=0.85, rng=np.random.default_rng(0)).stem[0]
    assert stem.out_channels == 32  # 27.2 cairia para 24 (< 90%): torchvision soma 8


def test_mobilenet_head_keeps_1280_below_width_one():
    head = MobileNetV2(num_classes=3, width_mult=0.5, rng=np.random.default_rng(0)).head[0]
    assert head.out_channels == 1280


def test_mobilenet_head_scales_above_width_one():
    head = MobileNetV2(num_classes=3, width_mult=1.4, rng=np.random.default_rng(0)).head[0]
    assert head.out_channels == 1792
