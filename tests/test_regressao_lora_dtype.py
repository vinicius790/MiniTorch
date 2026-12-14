"""LoRA não promove os pesos de float32 para float64 ao mesclar/desfazer."""

import numpy as np

from minitorch import nn
from minitorch.nn.lora import LoRALinear


def _lin32():
    lin = nn.Linear(4, 3, rng=np.random.default_rng(0))
    lin.to(np.float32)
    return lin


def test_merge_keeps_base_dtype():
    lin = _lin32()
    m = LoRALinear(lin, r=2, alpha=4)
    m.lora_B.data[...] = 0.1
    m.merge()
    assert lin.weight.data.dtype == np.float32


def test_unmerge_restores_and_keeps_dtype():
    lin = _lin32()
    before = lin.weight.data.copy()
    m = LoRALinear(lin, r=2, alpha=4)
    m.lora_B.data[...] = 0.1
    m.merge()
    m.unmerge()
    assert lin.weight.data.dtype == np.float32
    assert np.allclose(lin.weight.data, before, atol=1e-6)


def test_adapters_use_model_dtype():
    m = LoRALinear(_lin32(), r=2)
    assert m.lora_A.data.dtype == np.float32 and m.lora_B.data.dtype == np.float32
