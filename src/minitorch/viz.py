"""Visualização da fita de autograd.

``to_dot(t)`` devolve o grafo que produziu ``t`` em formato Graphviz DOT (texto
puro, sem dependências): cole em https://dreampuf.github.io/GraphvizOnline ou
rode ``dot -Tpng grafo.dot -o grafo.png``. ``graph_stats(t)`` resume o grafo.

Legenda: caixas azuis = folhas que exigem gradiente (parâmetros/entradas),
caixas cinzas = constantes, elipses = operações (o tensor que cada uma produziu).
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple, Union

from minitorch.tensor import Tensor

__all__ = ["to_dot", "save_dot", "graph_stats"]


def _collect(root: Tensor, max_nodes: int) -> Tuple[List[Tensor], List[Tuple[int, int]]]:
    """Percorre o grafo (iterativamente) a partir de ``root`` incluindo constantes."""
    nodes: List[Tensor] = []
    edges: List[Tuple[int, int]] = []
    seen: Set[int] = set()
    stack = [root]
    while stack:
        t = stack.pop()
        if id(t) in seen:
            continue
        seen.add(id(t))
        nodes.append(t)
        if len(nodes) > max_nodes:
            raise ValueError(f"grafo com mais de {max_nodes} nós; aumente max_nodes")
        if t._ctx is not None:
            for parent in t._ctx.parents:
                edges.append((id(parent), id(t)))
                stack.append(parent)
    return nodes, edges


def _label(t: Tensor, show_shapes: bool) -> str:
    if t._ctx is not None:
        name = type(t._ctx).__name__
    elif t._name:
        name = t._name
    else:
        name = "folha" if t.requires_grad else "const"
    # nomes do usuário podem ter aspas/barras: escapa antes de montar o rótulo DOT
    name = name.replace("\\", "\\\\").replace('"', '\\"')
    if show_shapes:
        name += f"\\n{tuple(t.shape)}"
    return name


def to_dot(root: Tensor, show_shapes: bool = True, max_nodes: int = 5000) -> str:
    """Grafo de ``root`` em formato DOT."""
    nodes, edges = _collect(root, max_nodes)
    lines = [
        "digraph minitorch {",
        "  rankdir=BT;",
        '  node [fontname="Helvetica", fontsize=10];',
    ]
    for t in nodes:
        attrs = f'label="{_label(t, show_shapes)}"'
        if t._ctx is not None:
            attrs += ", shape=ellipse"
            if t is root:
                attrs += ', style=filled, fillcolor="#ffe8a8"'
        elif t.requires_grad:
            attrs += ', shape=box, style=filled, fillcolor="#cfe2ff"'
        else:
            attrs += ', shape=box, style=filled, fillcolor="#e9ecef"'
        lines.append(f"  n{id(t)} [{attrs}];")
    for src, dst in edges:
        lines.append(f"  n{src} -> n{dst};")
    lines.append("}")
    return "\n".join(lines)


def save_dot(root: Tensor, path: Union[str, os.PathLike], show_shapes: bool = True) -> Path:
    """Grava ``to_dot(root)`` em ``path`` e devolve o caminho."""
    dest = Path(path)
    dest.write_text(to_dot(root, show_shapes), encoding="utf-8")
    return dest


def graph_stats(root: Tensor, max_nodes: int = 100_000) -> Dict[str, object]:
    """Contagens do grafo: nós, arestas, folhas treináveis e operações por tipo."""
    nodes, edges = _collect(root, max_nodes)
    ops = Counter(type(t._ctx).__name__ for t in nodes if t._ctx is not None)
    return {
        "nodes": len(nodes),
        "edges": len(edges),
        "leaves": sum(1 for t in nodes if t._ctx is None and t.requires_grad),
        "constants": sum(1 for t in nodes if t._ctx is None and not t.requires_grad),
        "ops": dict(ops.most_common()),
    }
