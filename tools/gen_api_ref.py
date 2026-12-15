#!/usr/bin/env python3
"""Gera ``docs/referencia/`` a partir das docstrings e assinaturas da API pública.

Uso::

    python tools/gen_api_ref.py          # (re)gera os arquivos
    python tools/gen_api_ref.py --check  # falha se algum arquivo estiver desatualizado

Cada módulo listado em ``MODULES`` vira um Markdown com a assinatura e o primeiro
parágrafo da docstring de cada nome em ``__all__``. O teste
``tests/test_api_reference.py`` roda o modo ``--check``.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "referencia"

MODULES: List[Tuple[str, str]] = [
    ("minitorch", "Pacote principal: Tensor e funções de criação"),
    ("minitorch.autograd", "Ferramentas de autograd"),
    ("minitorch.functional", "Operações funcionais (F)"),
    ("minitorch.nn", "Camadas e módulos"),
    ("minitorch.nn.init", "Inicialização de pesos"),
    ("minitorch.nn.utils", "Utilitários de nn"),
    ("minitorch.nn.prune", "Poda"),
    ("minitorch.nn.lora", "LoRA"),
    ("minitorch.nn.graph", "Redes de grafos"),
    ("minitorch.optim", "Otimizadores"),
    ("minitorch.optim.lr_scheduler", "Agendadores de taxa de aprendizado"),
    ("minitorch.optim.swa_utils", "SWA e EMA"),
    ("minitorch.data", "Datasets, samplers e DataLoader"),
    ("minitorch.model_selection", "Divisores de validação cruzada"),
    ("minitorch.batch_augment", "MixUp e CutMix em lotes"),
    ("minitorch.nn.vision", "Blocos de visão computacional"),
    ("minitorch.datasets", "Datasets sintéticos"),
    ("minitorch.transforms", "Transformações de dados"),
    ("minitorch.training", "Trainer e callbacks"),
    ("minitorch.experiment", "Diretórios offline de experimentos"),
    ("minitorch.reproducibility", "Sementes e estados de geradores aleatórios"),
    ("minitorch.models", "Zoo de modelos"),
    ("minitorch.text", "Tokenizadores didáticos e texto"),
    ("minitorch.tokenizers", "Adaptadores opcionais de tokenizers externos"),
    ("minitorch.metrics", "Métricas"),
    ("minitorch.distributions", "Distribuições de probabilidade"),
    ("minitorch.flows", "Fluxos normalizadores"),
    ("minitorch.diffusion", "Modelos de difusão"),
    ("minitorch.quantization", "Quantização"),
    ("minitorch.rl", "Aprendizado por reforço e adaptadores de ambiente"),
    ("minitorch.explain", "Explicabilidade"),
    ("minitorch.adversarial", "Ataques adversariais"),
    ("minitorch.profiler", "Profiler"),
    ("minitorch.utils.checkpoint", "Checkpoint de gradiente"),
    ("minitorch.plot", "Gráficos SVG"),
    ("minitorch.tune", "Busca de hiperparâmetros"),
    ("minitorch.export", "Export para NumPy"),
    ("minitorch.viz", "Visualização do grafo"),
    ("minitorch.serialization", "Serialização"),
    ("minitorch.linalg", "Álgebra linear diferenciável"),
    ("minitorch.distillation", "Destilação e perdas contrastivas"),
    ("minitorch.evaluation", "Ranking, drift e equidade"),
    ("minitorch.uncertainty", "Calibração e predição conforme"),
    ("minitorch.nn.ssm_moe", "ALiBi, LayerScale e roteador MoE"),
    ("minitorch.nn.ssm", "SSM seletivo (Mamba) e SparseMoE"),
    ("minitorch.nn.attention_vision", "SE, CBAM, ConvNeXt e FPN"),
    ("minitorch.nn.tabular", "Deep learning tabular (FT-Transformer e TabResNet)"),
    ("minitorch.nn.geometric", "Redes geométricas 3D (DeepSets, PointNet, EGNN)"),
    ("minitorch.flow_matching", "ODEs neurais e Conditional Flow Matching"),
    ("minitorch.alignment", "Alinhamento por preferência (DPO, IPO, SimPO, ORPO)"),
    ("minitorch.pinn", "Redes informadas por física (SIREN, PINNNet e jatos)"),
    ("minitorch.timeseries", "Séries temporais (RevIN, NLinear, DLinear, PatchTST)"),
    ("minitorch.bayes_opt", "Otimização bayesiana com Processos Gaussianos"),
    ("minitorch.interop_pandas", "Interoperabilidade opcional com Pandas"),
    ("minitorch.interop_torch", "Interoperabilidade opcional e paridade com PyTorch"),
    ("minitorch.interop_domains", "Pontes da tríade NumPy-Pandas-PyTorch nos 15 domínios de DL"),
    ("minitorch.interop_hub", "Orquestrador TriadSession e tradutor estendido para PyTorch"),
    ("minitorch.diagnostics", "Diagnóstico de modelos"),
    ("minitorch.nn.peft", "Adaptadores PEFT (IA3, bottleneck)"),
    ("minitorch.optim.modern", "Otimizadores modernos (Muon, Sophia, SignSGD)"),
]


def _first_paragraph(doc: str) -> str:
    text = inspect.cleandoc(doc).split("\n\n")[0]
    return " ".join(line.strip() for line in text.splitlines())


def _signature(obj: Any) -> str:
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        return ""
    sig = re.sub(r" at 0x[0-9a-fA-F]+", "", sig)  # objetos padrão sem endereço de memória
    return sig if len(sig) <= 160 else sig[:157] + "...)"


def _kind(obj: Any) -> str:
    if inspect.isclass(obj):
        return "classe"
    if inspect.ismodule(obj):
        return "módulo"
    if callable(obj):
        return "função"
    return "constante"


def public_items(module_name: str) -> List[Tuple[str, Any]]:
    module = importlib.import_module(module_name)
    names = getattr(module, "__all__", None)
    if names is None:
        raise RuntimeError(f"{module_name} não define __all__")
    return [(n, getattr(module, n)) for n in names]


def missing_docstrings() -> List[str]:
    """Nomes públicos (classes/funções) sem docstring própria."""
    out = []
    for module_name, _ in MODULES:
        for name, obj in public_items(module_name):
            if inspect.ismodule(obj) or not callable(obj):
                continue
            if not (obj.__doc__ or "").strip():
                out.append(f"{module_name}.{name}")
    return out


def render(module_name: str, title: str) -> str:
    module = importlib.import_module(module_name)
    lines = [f"# `{module_name}` — {title}", ""]
    if module.__doc__:
        lines += [_first_paragraph(module.__doc__), ""]
    lines += ["| Nome | Tipo | Descrição |", "|---|---|---|"]
    details: List[str] = []
    for name, obj in public_items(module_name):
        kind = _kind(obj)
        if kind == "módulo":
            desc = _first_paragraph(obj.__doc__ or "")
            lines.append(f"| `{name}` | {kind} | {desc} |")
            continue
        doc = _first_paragraph(obj.__doc__ or "") if callable(obj) else ""
        cell = doc.replace("|", "\\|")  # fora da f-string: compatível com Python < 3.12
        lines.append(f"| [`{name}`](#{name.lower()}) | {kind} | {cell} |")
        sig = _signature(obj) if callable(obj) else ""
        details += [f"### {name}", "", f"```python\n{name}{sig}\n```", ""]
        if doc:
            details += [doc, ""]
    return "\n".join(lines + ["", "## Detalhes", ""] + details).rstrip() + "\n"


def generate() -> Dict[Path, str]:
    files: Dict[Path, str] = {}
    index = [
        "# Referência da API",
        "",
        "Gerada por `tools/gen_api_ref.py` a partir das docstrings.",
        "",
    ]
    for module_name, title in MODULES:
        path = OUT / f"{module_name}.md"
        files[path] = render(module_name, title)
        index.append(f"- [`{module_name}`]({path.name}) — {title}")
    files[OUT / "README.md"] = "\n".join(index) + "\n"
    return files


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="só verifica, sem escrever")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    files = generate()
    if args.check:
        stale = [
            p
            for p, text in files.items()
            if not p.exists() or p.read_text(encoding="utf-8") != text
        ]
        extra = sorted(set(OUT.glob("*.md")) - set(files)) if OUT.exists() else []
        for p in stale + extra:
            print(f"desatualizado: {p.relative_to(ROOT)}")
        if stale or extra:
            print("rode: python tools/gen_api_ref.py")
            return 1
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        path.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(files)} arquivos em {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
