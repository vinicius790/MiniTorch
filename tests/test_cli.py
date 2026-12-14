"""Linha de comando ``python -m minitorch`` e o módulo de benchmark."""

from __future__ import annotations

import json

import pytest

import minitorch as mt
from minitorch.__main__ import main
from minitorch.bench import benchmark_step, run


def test_info(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert f"MiniTorch {mt.__version__}" in out and "camadas nn" in out
    assert "distribuições: 10" in out and "DQN" in out


def test_profile_command(tmp_path, capsys):
    trace = tmp_path / "t.json"
    assert (
        main(
            [
                "profile",
                "--model",
                "lm",
                "--batch",
                "8",
                "--rows",
                "5",
                "--shapes",
                "--trace",
                str(trace),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "operação" in out and "MatMul" in out and trace.exists()
    assert main(["profile", "--model", "cnn", "--batch", "4", "--sort", "memory"]) == 0


def test_train_lm_char_and_bpe(tmp_path, capsys):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("abc abd abe " * 40, encoding="utf-8")
    save = tmp_path / "gpt.npz"
    code = main(
        ["train-lm", "--text", str(corpus), "--steps", "12", "--block", "8", "--d-model", "16",
         "--heads", "2", "--layers", "1", "--generate", "10", "--prompt", "ab",
         "--log-every", "6", "--save", str(save)]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and "passo    12/12" in out and "--- amostra ---" in out
    assert save.exists() and "tok_emb.weight" in mt.load(save)
    tok = json.loads((tmp_path / "gpt.tokenizer.json").read_text(encoding="utf-8"))
    assert tok["type"] == "char"
    main(["train-lm", "--text", str(corpus), "--tokenizer", "bpe", "--vocab", "12",
          "--steps", "3", "--block", "4", "--d-model", "8", "--heads", "2", "--layers", "1",
          "--generate", "3", "--max-chars", "200"])  # fmt: skip
    assert "(bpe)" in capsys.readouterr().out


def test_bench_command_and_module(capsys):
    assert main(["bench", "--repeats", "1", "--batch", "8", "--models", "mlp"]) == 0
    assert "mlp" in capsys.readouterr().out
    rows = run(repeats=1, batch=8, names=("gpt", "lm"), dtypes=("float32",))
    assert [r["modelo"] for r in rows] == ["gpt", "lm"] and rows[0]["ms_por_passo"] > 0
    assert mt.get_default_dtype() == "float64"  # restaurado
    calls = []
    assert benchmark_step(lambda: calls.append(1), repeats=3) >= 0 and len(calls) == 4


def test_train_mnist_help_and_bad_command(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["train-mnist", "--help"])
    assert exc.value.code == 0 and "--model" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["nao-existe"])
