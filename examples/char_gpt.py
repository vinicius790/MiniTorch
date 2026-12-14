#!/usr/bin/env python3
"""Mini-GPT de caracteres treinado no próprio README do projeto (sem download).

Tokenizador de caracteres → janelas (X, Y deslocado) → GPT decoder-only com
atenção causal → geração autorregressiva com temperatura e top-k. Em ~120
passos a perda cai de ~log(vocab) para menos de 3 e o texto gerado já imita
palavras e a pontuação do markdown.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, models, optim, text  # noqa: E402

BLOCK = 24


def main(steps: int = 120) -> float:
    corpus = (ROOT / "README.md").read_text(encoding="utf-8")[:4000]
    tok = text.CharTokenizer.fit(corpus)
    ds = text.make_lm_dataset(tok.encode(corpus), BLOCK, stride=3)
    loader = data.DataLoader(ds, batch_size=32, shuffle=True, seed=0)
    gpt = models.GPT(tok.vocab_size, BLOCK, d_model=32, n_heads=4, n_layers=2,
                     rng=np.random.default_rng(0))  # fmt: skip
    opt = optim.AdamW(gpt.parameters(), lr=5e-3, weight_decay=0.01)
    print(f"vocabulário: {tok.vocab_size} caracteres | janelas: {len(ds)} | "
          f"parâmetros: {gpt.num_parameters():,}")  # fmt: skip

    losses: list = []
    while len(losses) < steps:
        for xb, yb in loader:
            opt.zero_grad()
            loss = gpt.loss(xb, yb)
            loss.backward()
            mt.nn.utils.clip_grad_norm_(gpt.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            if len(losses) % 40 == 0:
                print(f"passo {len(losses):4d}  perda={np.mean(losses[-20:]):.3f}")
            if len(losses) >= steps:
                break

    prompt = "MiniTorch "
    out = gpt.generate(tok.encode(prompt), 60, temperature=0.7, top_k=8,
                       rng=np.random.default_rng(1))  # fmt: skip
    sample = tok.decode(out[0]).replace("\n", " ")
    print("amostra:", sample.encode("cp1252", errors="replace").decode("cp1252"))
    final = float(np.mean(losses[-10:]))
    assert final < losses[0] - 1.0, "a perda deveria cair bastante"
    return final


if __name__ == "__main__":
    main()
