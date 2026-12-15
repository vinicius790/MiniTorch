#!/usr/bin/env python3
"""Execute a verifiable, deterministic shard matrix of the MiniTorch test suite.

The full suite is split into bounded groups to make failures diagnosable.
Examples run through ``tools/run_examples.py`` in isolated interpreters. With
``--coverage``, pytest-cov and the example subprocesses append to the same
coverage data file before the final 95% branch-aware report.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"

GROUPS: dict[str, tuple[str, ...]] = {
    "core-autograd": (
        "test_api_edges.py",
        "test_autograd_advanced.py",
        "test_core_extras.py",
        "test_correcoes_1_0_1.py",
        "test_correcoes_1_1_0.py",
        "test_cobertura_definitiva.py",
        "test_cobertura_final.py",
        "test_regressao_comparacao_norma.py",
        "test_regressao_escalar_inteiro.py",
        "test_gradcheck_sweep.py",
        "test_regressao_loss_reduction.py",
        "test_regressao_dtype_rotulos.py",
        "test_regressao_mascara_total.py",
        "test_regressao_hierarquia_pool.py",
        "test_regressao_modelos_tokens.py",
        "test_regressao_gqa_mascara.py",
        "test_regressao_gin_indice.py",
        "test_regressao_pendencias_finais.py",
        "test_regressao_pair.py",
        "test_regressao_bpe_vocab.py",
        "test_regressao_timeseries.py",
        "test_regressao_rmsprop_centrado.py",
        "test_regressao_lora_dtype.py",
        "test_regressao_sdpa_mascara.py",
        "test_regressao_viz_escape.py",
        "test_regressao_scatter_rotulos.py",
        "test_gradcheck_ops.py",
        "test_numerical_grad.py",
        "test_regressions.py",
        "test_tensor_api.py",
        "test_tensor_ops.py",
    ),
    "nn-language": (
        "test_attention_rnn.py",
        "test_llm.py",
        "test_metrics_extra.py",
        "test_mnist.py",
        "test_models_text.py",
        "test_nn_extra.py",
        "test_nn_modules.py",
        "test_xor_mlp.py",
    ),
    "training-data-optim": (
        "test_data_utils.py",
        "test_fixtures.py",
        "test_optim.py",
        "test_optim_advanced.py",
        "test_optim_extra.py",
        "test_training_data.py",
        "test_expansion_model_selection.py",
        "test_expansion_optimizer_vision.py",
        "test_expansion_batch_augment.py",
        "test_expansion_training_checkpoint.py",
    ),
    "specialized": (
        "test_distributions.py",
        "test_explain_adversarial.py",
        "test_generative.py",
        "test_graph.py",
        "test_properties_hypothesis.py",
        "test_quantization.py",
        "test_rl.py",
        "test_subgradients.py",
        "test_v11_linalg.py",
        "test_v11_modern_optim.py",
        "test_v11_peft.py",
        "test_v11_diagnostics.py",
        "test_v11_uncertainty.py",
        "test_v11_evaluation.py",
        "test_v11_distillation.py",
        "test_v11_ssm_moe.py",
        "test_v11_ssm.py",
        "test_v11_attention_vision.py",
        "test_v11_flow_matching.py",
        "test_v11_ppo_alignment.py",
        "test_v11_pinn_tabular.py",
        "test_v11_timeseries.py",
        "test_v11_geometric.py",
        "test_v11_bayes_opt.py",
    ),
    "integration-docs": (
        "test_api_reference.py",
        "test_doctor_cli.py",
        "test_cli.py",
        "test_cobertura_1_1_0.py",
        "test_docs.py",
        "test_dev_package.py",
        "test_documentacao_contagens.py",
        "test_release_metadata.py",
        "test_release_artifacts.py",
        "test_project_structure.py",
        "test_reproducibility_experiment.py",
        "test_tools.py",
        "test_matrix_tool.py",
        "test_examples_runner.py",
        "test_expansion_optional_adapters.py",
        "test_v11_interop_pandas.py",
        "test_v11_interop_torch.py",
        "test_v12_interop_domains.py",
        "test_v12_interop_hub.py",
    ),
    "examples": ("test_examples.py",),
    "reference-projects": (
        "test_reference_projects.py",
        "test_v11_new_projects.py",
        "test_v11_pandas_torch_project.py",
        "test_v12_triad_workbench.py",
    ),
}


def _environment() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        item
        for item in (str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", ""))
        if item
    )
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def _validate_matrix() -> None:
    expected = {path.name for path in TESTS.glob("test_*.py")}
    assigned = [filename for files in GROUPS.values() for filename in files]
    duplicates = sorted({name for name in assigned if assigned.count(name) > 1})
    missing = sorted(expected - set(assigned))
    stale = sorted(set(assigned) - expected)
    if duplicates or missing or stale:
        raise SystemExit(
            "Matriz de testes inconsistente: "
            f"duplicados={duplicates}, ausentes={missing}, inexistentes={stale}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", action="store_true", help="acumula cobertura dos shards")
    parser.add_argument(
        "--no-coverage", action="store_true", help="desativa cobertura explicitamente"
    )
    parser.add_argument(
        "--group", choices=tuple(GROUPS), help="executa somente um grupo (debug local)"
    )
    parser.add_argument("--fail-under", type=float, default=95.0)
    parser.add_argument(
        "--example-chunk", type=int, help="índice do bloco de exemplos (3 scripts por bloco)"
    )
    parser.add_argument(
        "--append-coverage",
        action="store_true",
        help="mantém dados .coverage de uma execução anterior",
    )
    parser.add_argument(
        "--defer-report",
        action="store_true",
        help="não calcula o relatório até todos os shards serem executados",
    )
    args = parser.parse_args()
    if args.coverage and args.no_coverage:
        parser.error("--coverage e --no-coverage são incompatíveis")
    _validate_matrix()

    selected = {args.group: GROUPS[args.group]} if args.group else GROUPS
    env = _environment()
    if args.example_chunk is not None and args.group != "examples":
        parser.error("--example-chunk requer --group examples")
    if args.example_chunk is not None and args.example_chunk < 0:
        parser.error("--example-chunk não pode ser negativo")
    if args.coverage and not args.append_coverage:
        (ROOT / ".coverage").unlink(missing_ok=True)

    shard_index = 0
    for name, files in selected.items():
        if name == "examples":
            runner = [sys.executable, str(ROOT / "tools" / "run_examples.py")]
            if args.example_chunk is not None:
                runner.extend(["--chunk-index", str(args.example_chunk)])
            if args.coverage:
                runner.append("--coverage")
            print("\n=== Grupo examples: execução isolada dos scripts ===", flush=True)
            subprocess.run(runner, cwd=ROOT, env=env, check=True)

            # Keep the two fast catalog/CLI assertions in pytest; the 38 full
            # demos run one-by-one in child interpreters to isolate global state.
            command = [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--import-mode=importlib",
                str(TESTS / "test_examples.py"),
            ]
            if args.coverage:
                command.extend(["--cov=minitorch", "--cov-branch", "--cov-report="])
                if shard_index or args.append_coverage:
                    command.append("--cov-append")
            subprocess.run(command, cwd=ROOT, env=env, check=True)
            shard_index += 1
            continue

        targets = [str(TESTS / filename) for filename in files]
        command = [sys.executable, "-m", "pytest", "-q", "--import-mode=importlib"]
        if args.coverage:
            command.extend(["--cov=minitorch", "--cov-branch", "--cov-report="])
            if shard_index or args.append_coverage:
                command.append("--cov-append")
        command.extend(targets)
        print(f"\n=== Grupo {name}: {len(targets)} seletores ===", flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        shard_index += 1

    if args.coverage and not args.defer_report:
        report = [
            sys.executable,
            "-m",
            "coverage",
            "report",
            "--show-missing",
            f"--fail-under={args.fail_under}",
        ]
        print("\n=== Relatório de cobertura acumulada ===", flush=True)
        subprocess.run(report, cwd=ROOT, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
