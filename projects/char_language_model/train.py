#!/usr/bin/env python3
"""Treina um pequeno GPT por caracteres em corpus local, sem downloads."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import minitorch as mt  # noqa: E402
from minitorch import data, models, optim, text  # noqa: E402
from minitorch.experiment import ExperimentRun  # noqa: E402
from minitorch.reproducibility import seed_everything  # noqa: E402


def run(*, steps: int = 100, seed: int = 23, output: Path | str = ROOT / "runs",
        corpus_path: Optional[Path | str] = None, block_size: int = 24) -> dict:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps deve ser um inteiro >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed deve ser um inteiro >= 0")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 4:
        raise ValueError("block_size deve ser um inteiro >= 4")
    source = Path(corpus_path).resolve() if corpus_path is not None else ROOT / "README.md"
    corpus = source.read_text(encoding="utf-8")
    if len(corpus) < block_size + 2:
        raise ValueError(f"corpus precisa ter pelo menos {block_size + 2} caracteres")
    tok = text.CharTokenizer.fit(corpus)
    ids = tok.encode(corpus)
    dataset = text.make_lm_dataset(ids, block_size, stride=max(1, block_size // 4))
    if len(dataset) < 2:
        raise ValueError("corpus gera menos de duas janelas; reduza block_size")
    loader = data.DataLoader(dataset, batch_size=min(24, len(dataset)), shuffle=True, seed=seed)
    rng = np.random.default_rng(seed)
    model = models.GPT(tok.vocab_size, block_size, d_model=32, n_heads=4, n_layers=2, rng=rng)
    seed_everything(seed, model)
    config = {
        "task": "character_language_model",
        "corpus": str(source),
        "corpus_chars": len(corpus),
        "vocab_size": tok.vocab_size,
        "block_size": block_size,
        "steps": steps,
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 2,
        "seed": seed,
    }
    with ExperimentRun(output, "character-gpt", config, seed=seed) as experiment:
        optimizer = optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
        history: list[float] = []
        iterator = iter(loader)
        for step in range(steps):
            try:
                xb, yb = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                xb, yb = next(iterator)
            optimizer.zero_grad()
            loss = model.loss(xb, yb)
            loss.backward()
            mt.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            history.append(float(loss.item()))
        prompt = corpus[: min(8, len(corpus))]
        prompt_ids = tok.encode(prompt)
        generated = model.generate(prompt_ids, 80, temperature=0.8, top_k=min(12, tok.vocab_size),
                                   rng=np.random.default_rng(seed + 1))
        sample = tok.decode(generated[0])
        result = {
            "initial_loss": history[0],
            "final_loss": float(np.mean(history[-min(10, len(history)):])),
            "loss_decreased": bool(np.mean(history[-min(10, len(history)):]) < history[0]),
            "steps": steps,
            "parameters": model.num_parameters(),
            "sample": sample,
        }
        mt.save(model.state_dict(), experiment.path_for("model.npz"))
        experiment.write_json(
            "tokenizer.json", {"type": "character", "itos": tok.itos, "unk": tok.unk}
        )
        experiment.write_json("metrics.json", result)
        (experiment.path_for("sample.txt")).write_text(sample, encoding="utf-8")
        for artifact in ("model.npz", "tokenizer.json", "metrics.json", "sample.txt"):
            experiment.record_artifact(artifact)
        return {"run_dir": str(experiment.path), **result}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--block-size", type=int, default=24)
    args = parser.parse_args(argv)
    result = run(steps=args.steps, seed=args.seed, output=args.output,
                 corpus_path=args.corpus, block_size=args.block_size)
    result["sample"] = result["sample"][:300]
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
