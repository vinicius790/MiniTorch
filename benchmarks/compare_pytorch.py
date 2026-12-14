#!/usr/bin/env python3
"""Harness CLI de benchmark e paridade numérica MiniTorch vs. PyTorch.

Mede latência de passo de treino (forward + backward + Adam) em ``ms/step`` e
``samples/s`` para ``mlp``, ``cnn``, ``convnext``, ``lstm`` e ``attention``.
Quando ``torch`` está instalado, constrói automaticamente a carga equivalente
no PyTorch com os mesmos pesos iniciais (usando ``convert_module_to_torch`` e
``verify_module_parity`` nas redes sequenciais e espelhos exatos em ConvNeXt,
LSTM e Attention), reportando ``torch_ms``, ``ratio_mt_over_torch`` e o erro
numérico forward/backward. Quando ``pandas`` está instalado e ``--csv`` é
informado, exporta a tabela via DataFrame.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from minitorch import functional as F  # noqa: E402
from minitorch import interop_torch, nn, optim  # noqa: E402
from minitorch.nn.attention_vision import ConvNeXtBlock  # noqa: E402
from minitorch.tensor import Tensor, get_default_dtype, set_default_dtype  # noqa: E402

ALL_MODELS: Tuple[str, ...] = ("mlp", "cnn", "convnext", "lstm", "attention")
VALID_DTYPES: Tuple[str, ...] = ("float32", "float64")


def _import_optional(module_name: str) -> Any:
    """Importa uma dependência opcional sob demanda, retornando ``None`` se ausente."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


class _MiniConvNeXtNet(nn.Module):
    """Classificador compacto baseado em ``ConvNeXtBlock`` para benchmark."""

    def __init__(
        self, dim: int = 8, num_classes: int = 6, rng: Optional[np.random.Generator] = None
    ) -> None:
        super().__init__()
        self.block = ConvNeXtBlock(dim, kernel_size=3, expansion=2, rng=rng)
        self.head = nn.Linear(dim, num_classes, rng=rng)

    def forward(self, x: Tensor) -> Tensor:
        """Executa o bloco ConvNeXt seguido de pooling global e projeção linear."""
        h = self.block(x).mean(axis=(2, 3))
        return self.head(h)


class _MiniLSTMNet(nn.Module):
    """Classificador sequencial compacto baseado em ``nn.LSTM``."""

    def __init__(self, rng: Optional[np.random.Generator] = None) -> None:
        super().__init__()
        self.lstm = nn.LSTM(16, 24, num_layers=1, batch_first=True, rng=rng)
        self.head = nn.Linear(24, 6, rng=rng)

    def forward(self, x: Tensor) -> Tensor:
        """Processa a sequência e classifica a partir do último passo temporal."""
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class _MiniAttentionNet(nn.Module):
    """Classificador compacto baseado em ``nn.MultiheadAttention``."""

    def __init__(self, rng: Optional[np.random.Generator] = None) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(16, 4, dropout=0.0, batch_first=True, rng=rng)
        self.head = nn.Linear(16, 6, rng=rng)

    def forward(self, x: Tensor) -> Tensor:
        """Aplica auto-atenção multi-cabeça seguida de pooling médio e cabeça linear."""
        out, _ = self.attn(x, x, x, need_weights=False)
        return self.head(out.mean(axis=1))


def _build_minitorch_workload(
    name: str, batch: int, np_dtype: np.dtype, seed: int
) -> Tuple[nn.Module, np.ndarray, np.ndarray]:
    """Constrói modelo MiniTorch, tensor de entrada e rótulos sintéticos."""
    rng = np.random.default_rng(seed)
    if name == "mlp":
        model: nn.Module = nn.Sequential(
            nn.Linear(64, 128, rng=rng),
            nn.ReLU(),
            nn.Linear(128, 64, rng=rng),
            nn.ReLU(),
            nn.Linear(64, 10, rng=rng),
        )
        x_np = rng.standard_normal((batch, 64)).astype(np_dtype)
        y_np = rng.integers(0, 10, size=batch, dtype=np.int64)
    elif name == "cnn":
        model = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, rng=rng),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1, rng=rng),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 10, rng=rng),
        )
        x_np = rng.standard_normal((batch, 3, 16, 16)).astype(np_dtype)
        y_np = rng.integers(0, 10, size=batch, dtype=np.int64)
    elif name == "convnext":
        model = _MiniConvNeXtNet(dim=8, num_classes=6, rng=rng)
        x_np = rng.standard_normal((batch, 8, 8, 8)).astype(np_dtype)
        y_np = rng.integers(0, 6, size=batch, dtype=np.int64)
    elif name == "lstm":
        model = _MiniLSTMNet(rng=rng)
        x_np = rng.standard_normal((batch, 8, 16)).astype(np_dtype)
        y_np = rng.integers(0, 6, size=batch, dtype=np.int64)
    elif name == "attention":
        model = _MiniAttentionNet(rng=rng)
        x_np = rng.standard_normal((batch, 8, 16)).astype(np_dtype)
        y_np = rng.integers(0, 6, size=batch, dtype=np.int64)
    else:
        raise ValueError(f"modelo desconhecido: {name!r}; use {ALL_MODELS}")
    model.to(np_dtype)
    return model, x_np, y_np


def _build_torch_equivalent(
    name: str, mt_model: nn.Module, dtype: str, torch_mod: Any
) -> Any:
    """Constrói o módulo PyTorch equivalente com cópia exata dos pesos do MiniTorch."""
    th_dtype = torch_mod.float32 if dtype == "float32" else torch_mod.float64
    if name in ("mlp", "cnn"):
        return interop_torch.convert_module_to_torch(mt_model, torch_module=torch_mod).to(th_dtype)

    if name == "convnext":
        class _TorchConvNeXtNet(torch_mod.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dwconv = torch_mod.nn.Conv2d(8, 8, 3, padding=1, groups=8)
                self.norm = torch_mod.nn.LayerNorm(8)
                self.pwconv1 = torch_mod.nn.Linear(8, 16)
                self.pwconv2 = torch_mod.nn.Linear(16, 8)
                self.gamma = torch_mod.nn.Parameter(torch_mod.full((8,), 1e-6))
                self.head = torch_mod.nn.Linear(8, 6)

            def forward(self, x: Any) -> Any:
                h = self.dwconv(x).permute(0, 2, 3, 1)
                h = self.pwconv2(torch_mod.nn.functional.gelu(self.pwconv1(self.norm(h))))
                h = (h * self.gamma).permute(0, 3, 1, 2)
                return self.head((x + h).mean(dim=(2, 3)))

        th_model: Any = _TorchConvNeXtNet().to(th_dtype)
        blk = mt_model.block  # type: ignore[attr-defined]
        head = mt_model.head  # type: ignore[attr-defined]
        with torch_mod.no_grad():
            th_model.dwconv.weight.copy_(torch_mod.as_tensor(blk.dwconv.weight.data.copy()))
            th_model.dwconv.bias.copy_(torch_mod.as_tensor(blk.dwconv.bias.data.copy()))
            th_model.norm.weight.copy_(torch_mod.as_tensor(blk.norm.weight.data.copy()))
            th_model.norm.bias.copy_(torch_mod.as_tensor(blk.norm.bias.data.copy()))
            th_model.pwconv1.weight.copy_(torch_mod.as_tensor(blk.pwconv1.weight.data.copy()))
            th_model.pwconv1.bias.copy_(torch_mod.as_tensor(blk.pwconv1.bias.data.copy()))
            th_model.pwconv2.weight.copy_(torch_mod.as_tensor(blk.pwconv2.weight.data.copy()))
            th_model.pwconv2.bias.copy_(torch_mod.as_tensor(blk.pwconv2.bias.data.copy()))
            th_model.gamma.copy_(torch_mod.as_tensor(blk.gamma.data.copy()))
            th_model.head.weight.copy_(torch_mod.as_tensor(head.weight.data.copy()))
            th_model.head.bias.copy_(torch_mod.as_tensor(head.bias.data.copy()))
        return th_model

    if name == "lstm":
        class _TorchLSTMNet(torch_mod.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lstm = torch_mod.nn.LSTM(16, 24, num_layers=1, batch_first=True)
                self.head = torch_mod.nn.Linear(24, 6)

            def forward(self, x: Any) -> Any:
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :])

        th_model = _TorchLSTMNet().to(th_dtype)
        cell = mt_model.lstm.cells[0]  # type: ignore[attr-defined]
        head = mt_model.head  # type: ignore[attr-defined]
        with torch_mod.no_grad():
            th_model.lstm.weight_ih_l0.copy_(torch_mod.as_tensor(cell.weight_ih.data.copy()))
            th_model.lstm.weight_hh_l0.copy_(torch_mod.as_tensor(cell.weight_hh.data.copy()))
            th_model.lstm.bias_ih_l0.copy_(torch_mod.as_tensor(cell.bias_ih.data.copy()))
            th_model.lstm.bias_hh_l0.copy_(torch_mod.as_tensor(cell.bias_hh.data.copy()))
            th_model.head.weight.copy_(torch_mod.as_tensor(head.weight.data.copy()))
            th_model.head.bias.copy_(torch_mod.as_tensor(head.bias.data.copy()))
        return th_model

    if name == "attention":
        class _TorchAttentionNet(torch_mod.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = torch_mod.nn.MultiheadAttention(
                    16, 4, dropout=0.0, batch_first=True
                )
                self.head = torch_mod.nn.Linear(16, 6)

            def forward(self, x: Any) -> Any:
                out, _ = self.attn(x, x, x, need_weights=False)
                return self.head(out.mean(dim=1))

        th_model = _TorchAttentionNet().to(th_dtype)
        attn = mt_model.attn  # type: ignore[attr-defined]
        head = mt_model.head  # type: ignore[attr-defined]
        in_w = np.concatenate(
            [attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data], axis=0
        )
        in_b = np.concatenate(
            [attn.q_proj.bias.data, attn.k_proj.bias.data, attn.v_proj.bias.data], axis=0
        )
        with torch_mod.no_grad():
            th_model.attn.in_proj_weight.copy_(torch_mod.as_tensor(in_w.copy()))
            th_model.attn.in_proj_bias.copy_(torch_mod.as_tensor(in_b.copy()))
            th_model.attn.out_proj.weight.copy_(
                torch_mod.as_tensor(attn.out_proj.weight.data.copy())
            )
            th_model.attn.out_proj.bias.copy_(
                torch_mod.as_tensor(attn.out_proj.bias.data.copy())
            )
            th_model.head.weight.copy_(torch_mod.as_tensor(head.weight.data.copy()))
            th_model.head.bias.copy_(torch_mod.as_tensor(head.bias.data.copy()))
        return th_model

    raise ValueError(f"modelo desconhecido: {name!r}")


def _measure_step_ms(step_fn: Callable[[], None], repeats: int) -> float:
    """Mede latência média (ms) após um passo de aquecimento."""
    step_fn()
    t0 = time.perf_counter()
    for _ in range(repeats):
        step_fn()
    elapsed = time.perf_counter() - t0
    return (elapsed / max(repeats, 1)) * 1e3


def _check_parity(
    name: str,
    mt_model: nn.Module,
    th_model: Any,
    x_np: np.ndarray,
    y_np: np.ndarray,
    dtype: str,
    torch_mod: Any,
) -> Dict[str, Any]:
    """Verifica paridade numérica forward e backward entre MiniTorch e PyTorch."""
    atol = 1e-4 if dtype == "float32" else 1e-5
    rtol = 1e-3 if dtype == "float32" else 1e-4

    if name in ("mlp", "cnn"):
        report = interop_torch.verify_module_parity(
            mt_model,
            th_model,
            [x_np],
            sync_weights=False,
            atol=atol,
            rtol=rtol,
            torch_module_lib=torch_mod,
        )
        grad_candidates = [
            *report["max_input_grad_diffs"],
            *report["max_param_grad_diffs"].values(),
        ]
        max_grad = max(grad_candidates) if grad_candidates else 0.0
        mt_model.zero_grad()
        th_model.zero_grad(set_to_none=True)
        return {
            "passed": bool(report["passed"]),
            "max_output_diff": float(report["max_output_diff"]),
            "max_grad_diff": float(max_grad),
        }

    th_dtype = torch_mod.float32 if dtype == "float32" else torch_mod.float64
    th_y = torch_mod.as_tensor(y_np.copy(), dtype=torch_mod.long)
    mt_model.zero_grad()
    th_model.zero_grad(set_to_none=True)

    if dtype == "float64":
        report = interop_torch.verify_forward_backward_parity(
            lambda t: F.cross_entropy(mt_model(t), y_np),
            lambda t: torch_mod.nn.functional.cross_entropy(th_model(t), th_y),
            [x_np],
            atol=atol,
            rtol=rtol,
            torch_module=torch_mod,
        )
        max_grad = max(report["max_grad_diffs"]) if report["max_grad_diffs"] else 0.0
        mt_model.zero_grad()
        th_model.zero_grad(set_to_none=True)
        return {
            "passed": bool(report["passed"]),
            "max_output_diff": float(report["max_output_diff"]),
            "max_grad_diff": float(max_grad),
        }

    mt_x = Tensor(x_np.copy(), requires_grad=True, dtype=np.float32)
    mt_loss = F.cross_entropy(mt_model(mt_x), y_np)
    mt_loss.backward()

    th_x = torch_mod.as_tensor(x_np.copy(), dtype=th_dtype).detach().requires_grad_(True)
    th_loss = torch_mod.nn.functional.cross_entropy(th_model(th_x), th_y)
    th_loss.backward()

    mt_out = np.asarray(mt_loss.data, dtype=np.float64)
    th_out = np.asarray(th_loss.detach().cpu().numpy(), dtype=np.float64)
    mt_g = (
        np.zeros_like(x_np, dtype=np.float64)
        if mt_x.grad is None
        else np.asarray(mt_x.grad, dtype=np.float64)
    )
    th_g = (
        np.zeros_like(x_np, dtype=np.float64)
        if th_x.grad is None
        else np.asarray(th_x.grad.detach().cpu().numpy(), dtype=np.float64)
    )

    out_diff = float(np.max(np.abs(mt_out - th_out)))
    grad_diff = float(np.max(np.abs(mt_g - th_g)))
    passed = bool(
        np.allclose(mt_out, th_out, atol=atol, rtol=rtol)
        and np.allclose(mt_g, th_g, atol=atol, rtol=rtol)
    )
    mt_model.zero_grad()
    th_model.zero_grad(set_to_none=True)
    return {
        "passed": passed,
        "max_output_diff": out_diff,
        "max_grad_diff": grad_diff,
    }


def _validate_benchmark_args(
    models: Sequence[str], batch: int, repeats: int, dtype: str, seed: int
) -> List[str]:
    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
        raise ValueError("batch deve ser um inteiro >= 1")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats deve ser um inteiro >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed deve ser um inteiro >= 0")
    if dtype not in VALID_DTYPES:
        raise ValueError(f"dtype deve ser um de {VALID_DTYPES}; recebeu {dtype!r}")
    model_list = list(models)
    if not model_list:
        raise ValueError("models não pode ser vazio")
    unknown = [m for m in model_list if m not in ALL_MODELS]
    if unknown:
        raise ValueError(f"modelos desconhecidos: {unknown}; opções: {ALL_MODELS}")
    return model_list


def run_benchmarks(
    models: Sequence[str] = ALL_MODELS,
    batch: int = 16,
    repeats: int = 5,
    dtype: str = "float32",
    check_parity: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Executa benchmarks MiniTorch (e PyTorch quando instalado) para os modelos pedidos."""
    model_list = _validate_benchmark_args(models, batch, repeats, dtype, seed)
    torch_mod = _import_optional("torch")
    pd_mod = _import_optional("pandas")
    np_dtype = np.dtype(dtype)

    rows: List[Dict[str, Any]] = []
    previous_dtype = get_default_dtype()
    try:
        set_default_dtype(dtype)
        for idx, name in enumerate(model_list):
            mt_model, x_np, y_np = _build_minitorch_workload(name, batch, np_dtype, seed + idx)
            mt_x = Tensor(x_np.copy(), dtype=np_dtype)
            mt_opt = optim.Adam(mt_model.parameters(), lr=1e-3)

            th_model = None
            parity: Optional[Dict[str, Any]] = None
            if torch_mod is not None:
                th_model = _build_torch_equivalent(name, mt_model, dtype, torch_mod)
                parity = _check_parity(name, mt_model, th_model, x_np, y_np, dtype, torch_mod)

            def _mt_step(
                m: nn.Module = mt_model,
                opt: optim.Optimizer = mt_opt,
                tx: Tensor = mt_x,
                ty: np.ndarray = y_np,
            ) -> None:
                opt.zero_grad()
                F.cross_entropy(m(tx), ty).backward()
                opt.step()

            mt_ms = _measure_step_ms(_mt_step, repeats)
            mt_sps = (batch / (mt_ms / 1e3)) if mt_ms > 0.0 else 0.0

            torch_ms: Optional[float] = None
            torch_sps: Optional[float] = None
            ratio: Optional[float] = None
            if torch_mod is not None and th_model is not None:
                th_dtype = torch_mod.float32 if dtype == "float32" else torch_mod.float64
                th_x = torch_mod.as_tensor(x_np.copy(), dtype=th_dtype)
                th_y = torch_mod.as_tensor(y_np.copy(), dtype=torch_mod.long)
                th_opt = torch_mod.optim.Adam(th_model.parameters(), lr=1e-3)

                def _th_step(
                    tm: Any = th_model,
                    to: Any = th_opt,
                    tx: Any = th_x,
                    ty: Any = th_y,
                ) -> None:
                    to.zero_grad(set_to_none=True)
                    torch_mod.nn.functional.cross_entropy(tm(tx), ty).backward()
                    to.step()

                torch_ms = _measure_step_ms(_th_step, repeats)
                torch_sps = (batch / (torch_ms / 1e3)) if torch_ms > 0.0 else 0.0
                ratio = (mt_ms / torch_ms) if torch_ms > 0.0 else None

            rows.append(
                {
                    "model": name,
                    "dtype": dtype,
                    "batch": batch,
                    "repeats": repeats,
                    "minitorch_ms": round(float(mt_ms), 4),
                    "samples_per_s": round(float(mt_sps), 2),
                    "torch_ms": None if torch_ms is None else round(float(torch_ms), 4),
                    "torch_samples_per_s": (
                        None if torch_sps is None else round(float(torch_sps), 2)
                    ),
                    "ratio_mt_over_torch": None if ratio is None else round(float(ratio), 3),
                    "parity_passed": None if parity is None else bool(parity["passed"]),
                    "parity_max_output_diff": (
                        None if parity is None else float(parity["max_output_diff"])
                    ),
                    "parity_max_grad_diff": (
                        None if parity is None else float(parity["max_grad_diff"])
                    ),
                }
            )
    finally:
        set_default_dtype(previous_dtype)

    all_parity: Optional[bool] = None
    if torch_mod is not None:
        all_parity = all(bool(r["parity_passed"]) for r in rows)

    return {
        "dtype": dtype,
        "batch": batch,
        "repeats": repeats,
        "seed": seed,
        "torch_used": bool(torch_mod is not None),
        "pandas_available": bool(pd_mod is not None),
        "check_parity": bool(check_parity),
        "all_parity_passed": all_parity,
        "results": rows,
    }


def export_results_csv(rows: Sequence[Dict[str, Any]], csv_path: Path) -> bool:
    """Exporta a tabela de benchmarks para CSV usando Pandas (ou ``csv`` se ausente)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd_mod = _import_optional("pandas")
    if pd_mod is not None:
        df = pd_mod.DataFrame(list(rows))
        df.to_csv(csv_path, index=False)
        return True
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)
    return False


def _format_table(report: Dict[str, Any]) -> str:
    """Formata os resultados do benchmark em tabela legível para terminal."""
    header = (
        f"{'modelo':<10} {'dtype':<8} {'mt_ms':>9} {'mt_samp/s':>11} "
        f"{'torch_ms':>9} {'ratio':>8} {'paridade':>10}"
    )
    lines = [header, "-" * len(header)]
    for row in report["results"]:
        t_ms = "-" if row["torch_ms"] is None else f"{row['torch_ms']:.3f}"
        ratio = (
            "-" if row["ratio_mt_over_torch"] is None else f"{row['ratio_mt_over_torch']:.2f}x"
        )
        if row["parity_passed"] is None:
            par = "n/a"
        else:
            par = "OK" if row["parity_passed"] else "FAIL"
        lines.append(
            f"{row['model']:<10} {row['dtype']:<8} {row['minitorch_ms']:>9.3f} "
            f"{row['samples_per_s']:>11.1f} {t_ms:>9} {ratio:>8} {par:>10}"
        )
    if not report["torch_used"]:
        lines.append("Nota: PyTorch não instalado; exibindo apenas medições do MiniTorch.")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Ponto de entrada CLI do benchmark comparativo MiniTorch vs. PyTorch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        default=list(ALL_MODELS),
        help="Arquiteturas a medir (padrão: todas)",
    )
    parser.add_argument("--batch", type=int, default=16, help="Tamanho de lote (padrão: 16)")
    parser.add_argument("--repeats", type=int, default=5, help="Repetições medidas (padrão: 5)")
    parser.add_argument(
        "--dtype",
        choices=VALID_DTYPES,
        default="float32",
        help="Precisão numérica (padrão: float32)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Semente aleatória para reprodutibilidade"
    )
    parser.add_argument(
        "--json", dest="json_path", type=Path, default=None, help="Grava relatório completo em JSON"
    )
    parser.add_argument(
        "--csv",
        dest="csv_path",
        type=Path,
        default=None,
        help="Exporta tabela de resultados em CSV (via Pandas se instalado)",
    )
    parser.add_argument(
        "--check-parity",
        action="store_true",
        help="Falha com código 1 se alguma paridade numérica MiniTorch vs. PyTorch falhar",
    )
    args = parser.parse_args(argv)
    report = run_benchmarks(
        models=args.models,
        batch=args.batch,
        repeats=args.repeats,
        dtype=args.dtype,
        check_parity=bool(args.check_parity),
        seed=args.seed,
    )
    if args.csv_path is not None:
        report["csv_exported_with_pandas"] = export_results_csv(report["results"], args.csv_path)
    if args.json_path is not None:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(_format_table(report))
    if args.check_parity and report["torch_used"] and not report["all_parity_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
