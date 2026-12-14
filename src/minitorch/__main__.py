"""Linha de comando do MiniTorch: ``python -m minitorch <comando>`` (ou ``minitorch``).

Comandos:
    info         versão, ambiente e inventário da biblioteca
    doctor       diagnostica runtime e integrações opcionais
    train-mnist  treina MLP/CNN no MNIST/Fashion-MNIST (veja --help)
    train-lm     treina um mini-GPT num arquivo de texto e gera amostras
    bench        micro-benchmarks de passos de treino
    profile      tempo e memória por operação de um passo de treino
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np


def _cmd_info(_: argparse.Namespace) -> int:
    import minitorch as mt
    from minitorch import distributions, functional, metrics, models, nn, optim, rl
    from minitorch.optim import lr_scheduler

    skip = ("Module", "Parameter", "RemovableHandle", "IncompatibleKeys", "KVCache")
    layers = [n for n in nn.__all__ if n[0].isupper() and n not in skip]
    dists = [n for n in distributions.__all__ if n[0].isupper() and n != "Distribution"]
    agents = [n for n in ("REINFORCE", "DQN", "A2C") if n in rl.__all__] + ["Q-learning"]
    print(f"MiniTorch {mt.__version__}")
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | {platform.system()}")
    print(f"dtype padrão: {mt.get_default_dtype()}")
    print(f"camadas nn: {len(layers)} | funções em functional: {len(functional.__all__)}")
    print(
        f"otimizadores: {len([o for o in optim.__all__ if o[0].isupper()]) - 1} | "
        f"schedulers: {len(lr_scheduler.__all__) - 1} (+ SWALR em optim.swa_utils)"
    )
    print(
        f"modelos prontos: {len(models.__all__)} | distribuições: {len(dists)} | métricas: {len(metrics.__all__)}"
    )
    print(f"agentes de RL: {', '.join(agents)}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from minitorch.reproducibility import environment_report

    report = environment_report()
    report["optional_dependencies"] = {
        "tokenizers": importlib.util.find_spec("tokenizers") is not None,
        "gymnasium": importlib.util.find_spec("gymnasium") is not None,
        "pandas": importlib.util.find_spec("pandas") is not None,
        "torch": importlib.util.find_spec("torch") is not None,
        "hypothesis": importlib.util.find_spec("hypothesis") is not None,
        "ruff": importlib.util.find_spec("ruff") is not None,
        "mypy": importlib.util.find_spec("mypy") is not None,
        "pyperf": importlib.util.find_spec("pyperf") is not None,
        "pip_audit": importlib.util.find_spec("pip_audit") is not None,
    }
    valid_python = sys.version_info >= (3, 11)
    valid_numpy = tuple(int(part) for part in np.__version__.split(".")[:2]) >= (1, 24)
    report["checks"] = {"python_supported": valid_python, "numpy_supported": valid_numpy}
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"MiniTorch {report['minitorch']}")
        print(f"Python: {report['python']} ({'OK' if valid_python else 'fora do suporte'})")
        print(f"NumPy:  {report['numpy']} ({'OK' if valid_numpy else 'fora do mínimo'})")
        print(f"Sistema: {report['platform']}")
        print("\nExtras/ferramentas detectados:")
        for name, available in report["optional_dependencies"].items():
            print(f"  {'disponível' if available else 'ausente':<12} {name}")
        print("\nObservação: extras ausentes não impedem o uso do runtime básico NumPy-only.")
    return 0 if valid_python and valid_numpy else 1


def _cmd_profile(args: argparse.Namespace) -> int:
    from minitorch import profiler
    from minitorch.bench import _make_step

    step = _make_step(args.model, args.batch)
    step()  # aquecimento (fora do perfil)
    with profiler.profile(record_shapes=args.shapes) as prof:
        step()
    print(
        f"modelo={args.model} | batch={args.batch} | um passo de treino (forward + backward + Adam)"
    )
    print(prof.table(sort_by=args.sort, row_limit=args.rows))
    if args.trace:
        print(f"trace salvo em {prof.export_chrome_trace(args.trace)}")
    return 0


def _cmd_train_mnist(argv: List[str]) -> int:
    from minitorch.train_mnist import main as train_main

    train_main(argv)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from minitorch.bench import run

    print(f"NumPy {np.__version__} | batch={args.batch} | repetições={args.repeats}")
    print(f"{'modelo':<6} {'dtype':<8} {'ms/passo':>9} {'amostras/s':>11}")
    for row in run(args.repeats, args.batch, tuple(args.models)):
        print(
            f"{row['modelo']:<6} {row['dtype']:<8} {row['ms_por_passo']:>9.1f} "
            f"{row['amostras_por_s']:>11.0f}"
        )
    return 0


def _cmd_train_lm(args: argparse.Namespace) -> int:
    import minitorch as mt
    from minitorch import data, models, optim, text

    corpus = Path(args.text).read_text(encoding="utf-8")
    if args.max_chars:
        corpus = corpus[: args.max_chars]
    if args.tokenizer == "bpe":
        tok = text.BPETokenizer.train(corpus, args.vocab)
    else:
        tok = text.CharTokenizer.fit(corpus)
    ids = tok.encode(corpus)
    ds = text.make_lm_dataset(ids, args.block, stride=args.stride)
    loader = data.DataLoader(ds, batch_size=args.batch_size, shuffle=True, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    gpt = models.GPT(tok.vocab_size, args.block, args.d_model, args.heads, args.layers, rng=rng)
    opt = optim.AdamW(gpt.parameters(), lr=args.lr, weight_decay=0.01)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    print(
        f"tokens: {len(ids):,} | vocabulário: {tok.vocab_size} ({args.tokenizer}) | "
        f"janelas: {len(ds):,} | parâmetros: {gpt.num_parameters():,}"
    )
    step, recent = 0, []
    while step < args.steps:
        for xb, yb in loader:
            opt.zero_grad()
            loss = gpt.loss(xb, yb)
            loss.backward()
            mt.nn.utils.clip_grad_norm_(gpt.parameters(), 1.0)
            opt.step()
            sched.step()
            recent = (recent + [loss.item()])[-20:]
            step += 1
            if step % args.log_every == 0 or step == args.steps:
                print(f"passo {step:5d}/{args.steps}  perda={np.mean(recent):.3f}  lr={opt.lr:.2e}")
            if step >= args.steps:
                break
    prompt_ids = tok.encode(args.prompt) if args.prompt else ids[:1]
    out = gpt.generate(
        prompt_ids,
        args.generate,
        args.temperature,
        args.top_k,
        rng=np.random.default_rng(args.seed),
    )
    sample = tok.decode(out[0])
    enc = sys.stdout.encoding or "utf-8"
    print("--- amostra ---")
    print(sample.encode(enc, errors="replace").decode(enc))
    if args.save:
        state = dict(gpt.state_dict())
        path = mt.save(state, args.save)
        tok_path = Path(path).with_suffix(".tokenizer.json")
        tok_path.write_text(json.dumps(tok.to_dict(), ensure_ascii=False), encoding="utf-8")
        print(f"modelo salvo em {path} e tokenizador em {tok_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="minitorch", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="versão, ambiente e inventário").set_defaults(fn=_cmd_info)
    p_doctor = sub.add_parser("doctor", help="diagnostica runtime e extras opcionais")
    p_doctor.add_argument("--json", action="store_true", help="emite relatório JSON")
    p_doctor.set_defaults(fn=_cmd_doctor)

    # train-mnist repassa os argumentos ao script de treino (tratado em main())
    sub.add_parser("train-mnist", help="treina MLP/CNN no MNIST (veja train-mnist --help)")

    p_bench = sub.add_parser("bench", help="micro-benchmarks")
    p_bench.add_argument("--repeats", type=int, default=10)
    p_bench.add_argument("--batch", type=int, default=128)
    p_bench.add_argument("--models", nargs="+", default=["mlp", "cnn", "gpt"],
                         choices=["mlp", "cnn", "gpt", "lm"])  # fmt: skip
    p_bench.set_defaults(fn=_cmd_bench)

    p_prof = sub.add_parser("profile", help="profiler de um passo de treino")
    p_prof.add_argument("--model", choices=["mlp", "cnn", "gpt", "lm"], default="mlp")
    p_prof.add_argument("--batch", type=int, default=64)
    p_prof.add_argument("--rows", type=int, default=12, help="linhas da tabela")
    p_prof.add_argument(
        "--sort", default="total", choices=["total", "forward", "backward", "calls", "memory"]
    )
    p_prof.add_argument("--shapes", action="store_true", help="agrupa também por shapes")
    p_prof.add_argument("--trace", default=None, help="grava um trace do Chrome (.json)")
    p_prof.set_defaults(fn=_cmd_profile)

    p_lm = sub.add_parser("train-lm", help="treina um mini-GPT num arquivo de texto")
    p_lm.add_argument("--text", required=True, help="arquivo .txt/.md de treino (UTF-8)")
    p_lm.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
    p_lm.add_argument("--vocab", type=int, default=256, help="tamanho do vocabulário BPE")
    p_lm.add_argument("--max-chars", type=int, default=0, help="usa só os N primeiros caracteres")
    p_lm.add_argument("--block", type=int, default=32)
    p_lm.add_argument("--stride", type=int, default=1)
    p_lm.add_argument("--d-model", type=int, default=64)
    p_lm.add_argument("--heads", type=int, default=4)
    p_lm.add_argument("--layers", type=int, default=2)
    p_lm.add_argument("--batch-size", type=int, default=32)
    p_lm.add_argument("--lr", type=float, default=3e-3)
    p_lm.add_argument("--steps", type=int, default=500)
    p_lm.add_argument("--log-every", type=int, default=50)
    p_lm.add_argument("--prompt", default="")
    p_lm.add_argument("--generate", type=int, default=200, help="tokens a gerar")
    p_lm.add_argument("--temperature", type=float, default=0.8)
    p_lm.add_argument("--top-k", type=int, default=None)
    p_lm.add_argument("--seed", type=int, default=0)
    p_lm.add_argument("--save", default=None, help="salva o state_dict (.npz) e o tokenizador")
    p_lm.set_defaults(fn=_cmd_train_lm)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "train-mnist":  # inclusive "--help", que o argparse engoliria
        return _cmd_train_mnist(argv[1:])
    args = build_parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
