"""Blocos de LLMs modernos: RMSNorm, RoPE, SwiGLU, GQA, KV-cache, TransformerLM e LoRA."""

from __future__ import annotations

import numpy as np
import pytest

from minitorch import functional as F
from minitorch import models, nn, optim
from minitorch.autograd import gradcheck
from minitorch.nn.llm import GroupedQueryAttention, KVCache, RotaryEmbedding, SwiGLU, apply_rotary
from minitorch.nn.lora import (
    LoRALinear,
    apply_lora,
    lora_state_dict,
    mark_only_lora_as_trainable,
    merge_lora,
    unmerge_lora,
)
from minitorch.tensor import Tensor

RNG = np.random.default_rng(0)


def _leaf(shape, seed=0):
    return Tensor(np.random.default_rng(seed).normal(size=shape), requires_grad=True)


# --------------------------------------------------------------------- RMSNorm
def test_rms_norm_formula_and_gradcheck():
    x = _leaf((3, 5))
    w = _leaf((5,), seed=1)
    out = F.rms_norm(x, 5, w, eps=1e-6).data
    ref = x.data / np.sqrt((x.data**2).mean(-1, keepdims=True) + 1e-6) * w.data
    np.testing.assert_allclose(out, ref)
    assert gradcheck(lambda a, b: F.rms_norm(a, 5, b), [x, w])
    layer = nn.RMSNorm(5)
    np.testing.assert_allclose(np.sqrt((layer(x).data ** 2).mean(-1)), 1.0, atol=1e-5)
    assert "eps" in repr(layer) and nn.RMSNorm(5, elementwise_affine=False).weight is None
    with pytest.raises(ValueError):
        F.rms_norm(x, 4)


# ------------------------------------------------------------------------ RoPE
def test_rope_preserves_norm_and_is_relative():
    rope = RotaryEmbedding(8)
    q = np.random.default_rng(1).normal(size=(1, 8))
    k = np.random.default_rng(2).normal(size=(1, 8))
    rq = rope(Tensor(np.repeat(q, 10, 0)))  # mesma consulta em 10 posições
    np.testing.assert_allclose(np.linalg.norm(rq.data, axis=-1), np.linalg.norm(q), rtol=1e-12)

    def score(m, n):
        a = rope(Tensor(q), offset=m).data
        b = rope(Tensor(k), offset=n).data
        return float((a @ b.T).item())

    assert score(3, 1) == pytest.approx(score(10, 8), rel=1e-10)  # só m - n importa
    assert score(0, 0) == pytest.approx(float((q @ k.T).item()), rel=1e-12)
    assert score(3, 1) != pytest.approx(score(3, 2))


def test_rope_gradcheck_and_validation():
    rope = RotaryEmbedding(4)
    x = _leaf((2, 3, 4))
    assert gradcheck(lambda t: rope(t, offset=2), [x])
    cos, sin = rope.angles(3)
    assert gradcheck(lambda t: apply_rotary(t, cos, sin), [x])
    with pytest.raises(ValueError):
        RotaryEmbedding(5)
    with pytest.raises(ValueError):
        rope(Tensor(np.ones((2, 6))))
    assert "dim=4" in repr(rope)


# ---------------------------------------------------------------------- SwiGLU
def test_swiglu_formula():
    ff = SwiGLU(6, rng=np.random.default_rng(0))
    assert ff.hidden == 16  # 8/3·6 = 16 (múltiplo de 8)
    x = np.random.default_rng(1).normal(size=(2, 6))
    a = x @ ff.w1.weight.data.T
    b = x @ ff.w3.weight.data.T
    ref = (a / (1 + np.exp(-a)) * b) @ ff.w2.weight.data.T
    np.testing.assert_allclose(ff(Tensor(x)).data, ref, rtol=1e-12)
    assert SwiGLU(4, hidden=10).hidden == 10 and "hidden=10" in repr(SwiGLU(4, hidden=10))


# ------------------------------------------------------------------------- GQA
def test_gqa_with_equal_heads_matches_manual_attention():
    attn = GroupedQueryAttention(8, 2, rope=False, rng=np.random.default_rng(0))
    x = np.random.default_rng(1).normal(size=(1, 4, 8))
    q = x @ attn.q_proj.weight.data.T
    k = x @ attn.k_proj.weight.data.T
    v = x @ attn.v_proj.weight.data.T
    heads = []
    for h in range(2):
        sl = slice(4 * h, 4 * h + 4)
        s = q[0, :, sl] @ k[0, :, sl].T / 2.0
        s = np.where(np.tril(np.ones((4, 4), bool)), s, -np.inf)
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        heads.append(p @ v[0, :, sl])
    ref = np.concatenate(heads, 1) @ attn.o_proj.weight.data.T
    np.testing.assert_allclose(attn(Tensor(x)).data[0], ref, rtol=1e-10)


def test_gqa_shares_kv_heads_and_is_causal():
    attn = GroupedQueryAttention(16, 4, n_kv_heads=2, rng=np.random.default_rng(0))
    assert attn.k_proj.out_features == 8  # 2 cabeças K/V × head_dim 4
    x = np.random.default_rng(1).normal(size=(2, 5, 16))
    full = attn(Tensor(x)).data
    x2 = x.copy()
    x2[:, 3:] += 10.0  # mudar o futuro não altera as posições anteriores
    np.testing.assert_allclose(attn(Tensor(x2)).data[:, :3], full[:, :3], rtol=1e-10)
    mqa = GroupedQueryAttention(16, 4, n_kv_heads=1)
    assert mqa(Tensor(x)).shape == (2, 5, 16)
    assert "n_kv_heads=1" in repr(mqa)


def test_gqa_gradcheck_and_padding_mask():
    attn = GroupedQueryAttention(8, 4, n_kv_heads=2, rng=np.random.default_rng(0))
    x = _leaf((1, 3, 8))
    assert gradcheck(lambda t: attn(t), [x])
    kpm = np.array([[False, False, True]])
    a = attn(Tensor(x.data), key_padding_mask=kpm, is_causal=False).data
    xb = x.data.copy()
    xb[0, 2] = 99.0  # a posição mascarada não influencia as outras como chave
    b = attn(Tensor(xb), key_padding_mask=kpm, is_causal=False).data
    np.testing.assert_allclose(a[0, :2], b[0, :2], rtol=1e-10)
    with pytest.raises(ValueError):
        attn(Tensor(x.data), key_padding_mask=np.zeros((1, 2), bool))


def test_gqa_validation():
    with pytest.raises(ValueError):
        GroupedQueryAttention(10, 3)
    with pytest.raises(ValueError):
        GroupedQueryAttention(8, 4, n_kv_heads=3)
    with pytest.raises(ValueError):
        GroupedQueryAttention(8, 2)(Tensor(np.ones((2, 8))))


def test_kv_cache_incremental_equals_full_forward():
    attn = GroupedQueryAttention(16, 4, n_kv_heads=2, rng=np.random.default_rng(0))
    x = np.random.default_rng(1).normal(size=(2, 6, 16))
    full = attn(Tensor(x)).data
    cache = KVCache()
    parts = [attn(Tensor(x[:, :2]), cache=cache).data]  # prefill de 2 tokens
    for t in range(2, 6):
        parts.append(attn(Tensor(x[:, t : t + 1]), cache=cache).data)
    np.testing.assert_allclose(np.concatenate(parts, 1), full, rtol=1e-10, atol=1e-12)
    assert cache.length == 6 and "length=6" in repr(cache)
    cache.reset()
    assert cache.length == 0


# ---------------------------------------------------------------- TransformerLM
def _lm(**kw):
    cfg = dict(vocab_size=11, d_model=16, n_heads=4, n_layers=2, n_kv_heads=2, max_seq_len=12)
    cfg.update(kw)
    return models.TransformerLM(**cfg, rng=np.random.default_rng(0))


def test_lm_incremental_logits_equal_full_logits():
    lm = _lm()
    lm.eval()
    idx = np.random.default_rng(1).integers(0, 11, size=(2, 7))
    full = lm(idx).data
    caches = lm.new_caches()
    steps = [lm(idx[:, :3], caches).data]
    for t in range(3, 7):
        steps.append(lm(idx[:, t : t + 1], caches).data)
    np.testing.assert_allclose(np.concatenate(steps, 1), full, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("tie", [True, False])
def test_lm_generate_with_cache_equals_without(tie):
    lm = _lm(tie_weights=tie)
    prompt = np.array([[1, 2, 3], [4, 5, 6]])
    a = lm.generate(prompt, 15, top_k=1, use_cache=True)  # passa da janela de 12
    b = lm.generate(prompt, 15, top_k=1, use_cache=False)
    np.testing.assert_array_equal(a, b)
    s1 = lm.generate([1, 2], 8, temperature=0.9, rng=np.random.default_rng(5))
    s2 = lm.generate([1, 2], 8, temperature=0.9, rng=np.random.default_rng(5), use_cache=False)
    np.testing.assert_array_equal(s1, s2)
    assert lm.training


def test_lm_weight_tying_and_training():
    tied, untied = _lm(), _lm(tie_weights=False)
    assert tied.num_parameters() == untied.num_parameters() - 11 * 16
    seq = np.tile(np.arange(11), 4)
    x = np.stack([seq[i : i + 8] for i in range(20)])
    y = np.stack([seq[i + 1 : i + 9] for i in range(20)])
    opt = optim.AdamW(tied.parameters(), lr=1e-2)
    first = tied.loss(x, y).item()
    assert first == pytest.approx(np.log(11), rel=0.1)
    for _ in range(60):
        opt.zero_grad()
        loss = tied.loss(x, y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.2
    out = tied.generate([0, 1, 2], 5, top_k=1)
    np.testing.assert_array_equal(out[0], [0, 1, 2, 3, 4, 5, 6, 7])


def test_lm_validation():
    with pytest.raises(ValueError):
        models.TransformerLM(0)
    lm = _lm()
    with pytest.raises(ValueError):
        lm(np.zeros(3, dtype=int))
    with pytest.raises(ValueError):
        lm(np.zeros((1, 3), dtype=int), caches=[KVCache()])


# ------------------------------------------------------------------------ LoRA
def test_lora_starts_identical_and_trains_only_adapters():
    base = nn.Linear(6, 4, rng=np.random.default_rng(0))
    w0 = base.weight.data.copy()
    lora = LoRALinear(base, r=2, alpha=4, rng=np.random.default_rng(1))
    x = Tensor(np.random.default_rng(2).normal(size=(5, 6)))
    np.testing.assert_allclose(lora(x).data, x.data @ w0.T)
    assert not base.weight.requires_grad and not base.bias.requires_grad
    opt = optim.SGD([p for p in lora.parameters() if p.requires_grad], lr=0.1)
    target = Tensor(np.random.default_rng(3).normal(size=(5, 4)))
    for _ in range(20):
        opt.zero_grad()
        F.mse_loss(lora(x), target).backward()
        opt.step()
    np.testing.assert_array_equal(base.weight.data, w0)
    assert np.abs(lora.lora_B.data).sum() > 0
    assert lora.in_features == 6 and lora.out_features == 4 and "r=2" in repr(lora)


def test_lora_merge_unmerge_roundtrip():
    lora = LoRALinear(
        nn.Linear(5, 3, rng=np.random.default_rng(0)), r=2, rng=np.random.default_rng(1)
    )
    lora.lora_B.data = np.random.default_rng(2).normal(size=(3, 2))
    x = Tensor(np.random.default_rng(3).normal(size=(4, 5)))
    before = lora(x).data
    w0 = lora.base.weight.data.copy()
    lora.merge()
    lora.merge()  # idempotente
    np.testing.assert_allclose(lora(x).data, before, rtol=1e-12)
    np.testing.assert_allclose(lora.base.weight.data, w0 + lora.delta_weight())
    lora.unmerge()
    lora.unmerge()
    np.testing.assert_allclose(lora.base.weight.data, w0, rtol=1e-12)
    np.testing.assert_allclose(lora(x).data, before, rtol=1e-12)


def test_apply_lora_to_transformer_lm():
    lm = _lm()
    names = apply_lora(lm, ("q_proj", "v_proj"), r=2, alpha=4, rng=np.random.default_rng(0))
    assert names == [
        "blocks.0.attn.q_proj",
        "blocks.0.attn.v_proj",
        "blocks.1.attn.q_proj",
        "blocks.1.attn.v_proj",
    ]
    trainable = [n for n, p in lm.named_parameters() if p.requires_grad]
    assert trainable and all(n.endswith(("lora_A", "lora_B")) for n in trainable)
    sd = lora_state_dict(lm)
    assert len(sd) == 8 and all(k.endswith(("lora_A", "lora_B")) for k in sd)
    idx = np.array([[1, 2, 3, 4]])
    for m in lm.modules():
        if isinstance(m, LoRALinear):
            m.lora_B.data = np.full(m.lora_B.shape, 0.05)
    before = lm(idx).data
    assert merge_lora(lm) == 4
    np.testing.assert_allclose(lm(idx).data, before, rtol=1e-10)
    assert unmerge_lora(lm) == 4
    mark_only_lora_as_trainable(lm, bias="all")
    with pytest.raises(ValueError):
        mark_only_lora_as_trainable(lm, bias="xyz")
    with pytest.raises(ValueError):
        apply_lora(_lm(), ("nao_existe",))
    with pytest.raises(TypeError):
        LoRALinear(nn.Conv2d(1, 1, 3))
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(2, 2), r=0)
