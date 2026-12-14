#!/usr/bin/env python3
"""Mini-LLM moderno (RMSNorm + RoPE + SwiGLU + GQA), KV-cache e ajuste fino com LoRA.

1. Treina um ``TransformerLM`` para continuar a sequência "abcdefgh..." (ciclo).
2. Gera com e sem KV-cache: mesmo resultado, o cache evita recalcular o prefixo.
3. Ajusta com LoRA (só adaptadores de posto 4 em q/v) para um ciclo **invertido**,
   mescla os adaptadores e confere que a saída mesclada é idêntica.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minitorch import models, optim  # noqa: E402
from minitorch.nn.lora import apply_lora, lora_state_dict, merge_lora  # noqa: E402

ALPHABET = "abcdefgh"


def windows(seq: np.ndarray, length: int) -> tuple:
    x = np.stack([seq[i : i + length] for i in range(len(seq) - length)])
    y = np.stack([seq[i + 1 : i + length + 1] for i in range(len(seq) - length)])
    return x, y


def train(
    model: models.TransformerLM, x: np.ndarray, y: np.ndarray, steps: int, lr: float
) -> float:
    params = [p for p in model.parameters() if p.requires_grad]
    opt = optim.AdamW(params, lr=lr, weight_decay=0.0)
    for _ in range(steps):
        opt.zero_grad()
        loss = model.loss(x, y)
        loss.backward()
        opt.step()
    return loss.item()


def decode(ids: np.ndarray) -> str:
    return "".join(ALPHABET[i] for i in ids)


def main() -> None:
    v = len(ALPHABET)
    lm = models.TransformerLM(
        v,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        max_seq_len=16,
        rng=np.random.default_rng(0),
    )
    fwd = np.tile(np.arange(v), 6)
    x, y = windows(fwd, 12)
    print(f"parâmetros: {lm.num_parameters():,} | perda inicial {lm.loss(x, y).item():.3f}")
    print(f"perda após treino: {train(lm, x, y, 80, 1e-2):.4f}")

    prompt = np.array([0, 1, 2])
    t0 = time.perf_counter()
    with_cache = lm.generate(prompt, 24, top_k=1, use_cache=True)
    t1 = time.perf_counter()
    no_cache = lm.generate(prompt, 24, top_k=1, use_cache=False)
    t2 = time.perf_counter()
    print(f"com KV-cache: {decode(with_cache[0])}  ({(t1 - t0) * 1000:.0f} ms)")
    print(f"sem cache:    {decode(no_cache[0])}  ({(t2 - t1) * 1000:.0f} ms)")
    assert np.array_equal(with_cache, no_cache)
    assert decode(with_cache[0]).startswith("abcdefghabcdefgh")

    total = lm.num_parameters()
    names = apply_lora(lm, ("q_proj", "v_proj", "w2"), r=4, alpha=8, rng=np.random.default_rng(1))
    trainable = lm.num_parameters(trainable_only=True)
    print(
        f"\nLoRA em {len(names)} camadas: {trainable:,} parâmetros treináveis ({trainable / total:.1%} do modelo)"
    )
    rev = np.tile(np.arange(v)[::-1], 6)
    xr, yr = windows(rev, 12)
    print(
        f"perda no ciclo invertido: antes {lm.loss(xr, yr).item():.3f}, depois {train(lm, xr, yr, 120, 2e-2):.4f}"
    )
    before = lm(xr[:2]).data
    merge_lora(lm)
    np.testing.assert_allclose(lm(xr[:2]).data, before, rtol=1e-9, atol=1e-10)
    out = decode(lm.generate(np.array([7, 6, 5]), 13, top_k=1)[0])
    print(f"geração após LoRA (mesclado): {out}")
    print(f"tamanho dos adaptadores: {sum(a.size for a in lora_state_dict(lm).values()):,} números")
    assert out.startswith("hgfedcbahgfedcba")


if __name__ == "__main__":
    main()
