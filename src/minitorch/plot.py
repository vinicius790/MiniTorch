"""Gráficos em SVG puro (sem matplotlib) e relatórios HTML.

Cada função devolve uma string SVG autocontida que pode ser salva com
:func:`save_svg`, embutida num notebook/HTML ou agrupada num relatório com
:func:`html_report`. Cores da paleta Okabe-Ito (segura para daltônicos);
valores NaN/inf são ignorados (abrem lacunas nas linhas).

Exemplo::

    svg = line_chart({"treino": hist["loss"], "validação": hist["val_loss"]},
                     title="Perda", xlabel="época", log_y=True)
    save_svg(svg, "perda.svg")
"""

from __future__ import annotations

import html
import math
import os
from pathlib import Path
from typing import List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "PALETTE",
    "nice_ticks",
    "line_chart",
    "scatter_chart",
    "bar_chart",
    "histogram",
    "heatmap",
    "save_svg",
    "html_report",
    "save_html",
]

PALETTE = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000")
_FONT = "font-family='system-ui, -apple-system, Segoe UI, sans-serif'"
Series = Union[Mapping[str, Sequence[float]], Sequence[float], np.ndarray]


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1e4 or a < 1e-3:
        return f"{v:.0e}"
    return f"{v:.4g}"


def nice_ticks(lo: float, hi: float, n: int = 5) -> List[float]:
    """Marcas "redondas" (1, 2, 2.5, 5 × 10^k) cobrindo ``[lo, hi]``."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [0.0]
    if hi < lo:
        lo, hi = hi, lo
    if hi == lo:
        pad = abs(lo) * 0.1 or 1.0
        lo, hi = lo - pad, hi + pad
    raw = (hi - lo) / max(n - 1, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    ticks = []
    t = start
    while t <= hi + step * 1e-9:
        ticks.append(round(t, 12))
        t += step
    if ticks[-1] < hi - step * 1e-9:
        ticks.append(round(t, 12))
    return ticks


class _Frame:
    """Área de plotagem com escalas lineares (ou log no eixo y)."""

    def __init__(
        self,
        width: int,
        height: int,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        log_y: bool = False,
        margin: Tuple[int, int, int, int] = (40, 20, 50, 64),
    ) -> None:
        self.w, self.h = width, height
        self.top, self.right, self.bottom, self.left = margin
        self.log_y = log_y
        self.xticks = nice_ticks(*x_range)
        if log_y:
            lo, hi = (math.log10(v) for v in y_range)
            if hi - lo >= 1:
                self.yticks = [float(10**e) for e in range(math.floor(lo), math.ceil(hi) + 1)]
            else:  # menos de uma década: marcas lineares, só as positivas
                self.yticks = [t for t in nice_ticks(*y_range) if t > 0] or [y_range[0], y_range[1]]
        else:
            self.yticks = nice_ticks(*y_range)
        self.x0, self.x1 = self.xticks[0], self.xticks[-1]
        self.y0, self.y1 = self.yticks[0], self.yticks[-1]
        if log_y:
            self.y0, self.y1 = min(self.y0, y_range[0]), max(self.y1, y_range[1])

    def sx(self, x: float) -> float:
        span = (self.x1 - self.x0) or 1.0
        return self.left + (x - self.x0) / span * (self.w - self.left - self.right)

    def sy(self, y: float) -> float:
        if self.log_y:
            lo, hi = math.log10(self.y0), math.log10(self.y1)
            frac = (math.log10(y) - lo) / ((hi - lo) or 1.0)
        else:
            frac = (y - self.y0) / ((self.y1 - self.y0) or 1.0)
        return self.h - self.bottom - frac * (self.h - self.top - self.bottom)

    def axes(self, title: str, xlabel: str, ylabel: str) -> List[str]:
        out = [f"<rect width='{self.w}' height='{self.h}' fill='white'/>"]
        for t in self.yticks:
            if self.log_y and t <= 0:
                continue
            y = self.sy(t)
            out.append(
                f"<line x1='{self.left}' x2='{self.w - self.right}' y1='{y:.1f}' y2='{y:.1f}' stroke='#e5e5e5'/>"
            )
            out.append(
                f"<text x='{self.left - 6}' y='{y + 4:.1f}' text-anchor='end' font-size='11' fill='#555'>{_fmt(t)}</text>"
            )
        for t in self.xticks:
            x = self.sx(t)
            out.append(
                f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{self.h - self.bottom}' y2='{self.h - self.bottom + 4}' stroke='#888'/>"
            )
            out.append(
                f"<text x='{x:.1f}' y='{self.h - self.bottom + 17}' text-anchor='middle' font-size='11' fill='#555'>{_fmt(t)}</text>"
            )
        out.append(
            f"<line x1='{self.left}' x2='{self.w - self.right}' y1='{self.h - self.bottom}' y2='{self.h - self.bottom}' stroke='#888'/>"
        )
        out.append(
            f"<line x1='{self.left}' x2='{self.left}' y1='{self.top}' y2='{self.h - self.bottom}' stroke='#888'/>"
        )
        if title:
            out.append(
                f"<text x='{self.w / 2:.1f}' y='22' text-anchor='middle' font-size='15' font-weight='600' fill='#222'>{_esc(title)}</text>"
            )
        if xlabel:
            out.append(
                f"<text x='{(self.left + self.w - self.right) / 2:.1f}' y='{self.h - 10}' text-anchor='middle' font-size='12' fill='#333'>{_esc(xlabel)}</text>"
            )
        if ylabel:
            cy = (self.top + self.h - self.bottom) / 2
            out.append(
                f"<text x='16' y='{cy:.1f}' text-anchor='middle' font-size='12' fill='#333' transform='rotate(-90 16 {cy:.1f})'>{_esc(ylabel)}</text>"
            )
        return out


def _svg(width: int, height: int, body: List[str]) -> str:
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
        f"viewBox='0 0 {width} {height}' {_FONT}>" + "".join(body) + "</svg>"
    )


def _legend(names: Sequence[str], x: float, y: float) -> List[str]:
    out = []
    for i, name in enumerate(names):
        color = PALETTE[i % len(PALETTE)]
        yy = y + 16 * i
        out.append(f"<rect x='{x:.1f}' y='{yy - 9:.1f}' width='12' height='3' fill='{color}'/>")
        out.append(
            f"<text x='{x + 17:.1f}' y='{yy - 4:.1f}' font-size='11' fill='#333'>{_esc(name)}</text>"
        )
    return out


def _as_series(series: Series) -> Mapping[str, np.ndarray]:
    if isinstance(series, Mapping):
        return {str(k): np.asarray(v, dtype=np.float64).reshape(-1) for k, v in series.items()}
    return {"": np.asarray(series, dtype=np.float64).reshape(-1)}


def _finite_range(values: Sequence[np.ndarray], positive: bool = False) -> Tuple[float, float]:
    flat = np.concatenate([v[np.isfinite(v)] for v in values]) if values else np.array([])
    if positive:
        flat = flat[flat > 0]
    if flat.size == 0:
        return (1.0, 10.0) if positive else (0.0, 1.0)
    return float(flat.min()), float(flat.max())


def line_chart(
    series: Series,
    x: Optional[Sequence[float]] = None,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    width: int = 640,
    height: int = 360,
    log_y: bool = False,
    markers: bool = False,
) -> str:
    """Uma ou mais séries (dict nome → valores). ``x`` padrão: 0, 1, 2, …"""
    data = _as_series(series)
    if not data:
        raise ValueError("line_chart: nenhuma série")
    n = max(len(v) for v in data.values())
    xs = np.arange(n, dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)
    if len(xs) < n:
        raise ValueError("x menor que a série mais longa")
    frame = _Frame(
        width,
        height,
        _finite_range([xs[:n]]),
        _finite_range(list(data.values()), positive=log_y),
        log_y,
    )
    body = frame.axes(title, xlabel, ylabel)
    for i, (_, ys) in enumerate(data.items()):
        color = PALETTE[i % len(PALETTE)]
        segments: List[List[str]] = [[]]
        for xv, yv in zip(xs, ys):
            ok = math.isfinite(yv) and (yv > 0 or not log_y)
            if ok:
                segments[-1].append(f"{frame.sx(xv):.1f},{frame.sy(yv):.1f}")
            elif segments[-1]:
                segments.append([])
        for seg in segments:
            if len(seg) >= 2:
                body.append(
                    f"<polyline fill='none' stroke='{color}' stroke-width='2' points='{' '.join(seg)}'/>"
                )
            if markers or len(seg) == 1:
                for pt in seg:
                    cx, cy = pt.split(",")
                    body.append(f"<circle cx='{cx}' cy='{cy}' r='2.5' fill='{color}'/>")
    names = [k for k in data if k]
    if names:
        body += _legend(names, width - frame.right - 120, frame.top + 12)
    return _svg(width, height, body)


def scatter_chart(
    points: Union[np.ndarray, Sequence[Sequence[float]]],
    labels: Optional[Sequence[int]] = None,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    width: int = 480,
    height: int = 420,
    class_names: Optional[Sequence[str]] = None,
    radius: float = 3.0,
) -> str:
    """Pontos (N, 2), coloridos por rótulo inteiro (opcional)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("scatter_chart espera pontos (N, 2)")
    lab = (
        np.zeros(len(pts), dtype=np.int64) if labels is None else np.asarray(labels, dtype=np.int64)
    )
    frame = _Frame(width, height, _finite_range([pts[:, 0]]), _finite_range([pts[:, 1]]))
    body = frame.axes(title, xlabel, ylabel)
    for (px, py), k in zip(pts, lab):
        if math.isfinite(px) and math.isfinite(py):
            body.append(
                f"<circle cx='{frame.sx(px):.1f}' cy='{frame.sy(py):.1f}' r='{radius}' fill='{PALETTE[int(k) % len(PALETTE)]}' fill-opacity='0.75'/>"
            )
    if labels is not None:
        classes = sorted(set(lab.tolist()))
        if class_names is not None and (min(classes) < 0 or max(classes) >= len(class_names)):
            raise ValueError(
                f"class_names deve cobrir os rótulos 0..{max(classes)} (recebeu {len(class_names)})"
            )
        names = [class_names[c] if class_names is not None else str(c) for c in classes]
        body += _legend(names, width - frame.right - 90, frame.top + 12)
    return _svg(width, height, body)


def bar_chart(
    values: Mapping[str, float],
    title: str = "",
    ylabel: str = "",
    width: int = 560,
    height: int = 340,
    color: str = PALETTE[0],
) -> str:
    """Barras verticais rotuladas (aceita valores negativos)."""
    if not values:
        raise ValueError("bar_chart: nenhum valor")
    names = list(values)
    vals = np.asarray([values[k] for k in names], dtype=np.float64)
    lo, hi = _finite_range([np.r_[vals, 0.0]])
    frame = _Frame(width, height, (0.0, 1.0), (lo, hi))
    body = frame.axes(title, "", ylabel)
    body = [
        b for b in body if "text-anchor='middle' font-size='11'" not in b
    ]  # sem marcas no eixo x
    slot = (width - frame.left - frame.right) / len(names)
    zero = frame.sy(0.0)
    for i, (name, v) in enumerate(zip(names, vals)):
        x = frame.left + i * slot + slot * 0.15
        if math.isfinite(v):
            y = frame.sy(v)
            body.append(
                f"<rect x='{x:.1f}' y='{min(y, zero):.1f}' width='{slot * 0.7:.1f}' height='{abs(zero - y):.1f}' fill='{color}'><title>{_esc(name)}: {_fmt(v)}</title></rect>"
            )
        body.append(
            f"<text x='{x + slot * 0.35:.1f}' y='{height - frame.bottom + 16}' text-anchor='middle' font-size='11' fill='#333'>{_esc(name)}</text>"
        )
    return _svg(width, height, body)


def histogram(
    values: Sequence[float],
    bins: int = 20,
    title: str = "",
    xlabel: str = "",
    width: int = 560,
    height: int = 340,
    color: str = PALETTE[2],
) -> str:
    """Histograma de contagens (valores não finitos são descartados)."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise ValueError("histogram: nenhum valor finito")
    counts, edges = np.histogram(v, bins=bins)
    frame = _Frame(width, height, (float(edges[0]), float(edges[-1])), (0.0, float(counts.max())))
    body = frame.axes(title, xlabel, "contagem")
    for c, a, b in zip(counts, edges[:-1], edges[1:]):
        x0, x1, y = frame.sx(a), frame.sx(b), frame.sy(c)
        body.append(
            f"<rect x='{x0:.1f}' y='{y:.1f}' width='{max(x1 - x0 - 1, 0.5):.1f}' height='{frame.sy(0) - y:.1f}' fill='{color}'/>"
        )
    return _svg(width, height, body)


def heatmap(
    matrix: Union[np.ndarray, Sequence[Sequence[float]]],
    row_labels: Optional[Sequence[str]] = None,
    col_labels: Optional[Sequence[str]] = None,
    title: str = "",
    annotate: bool = True,
    cell: int = 36,
    fmt: str = "{:.2g}",
) -> str:
    """Mapa de calor (ex.: matriz de confusão), branco → azul."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError("heatmap espera uma matriz 2-D")
    rows, cols = m.shape
    rl = [str(i) for i in range(rows)] if row_labels is None else [str(s) for s in row_labels]
    cl = [str(j) for j in range(cols)] if col_labels is None else [str(s) for s in col_labels]
    if len(rl) != rows or len(cl) != cols:
        raise ValueError("número de rótulos não confere com a matriz")
    left = 16 + 7 * max(len(s) for s in rl)
    top = 40 + 7 * max(len(s) for s in cl) // 2
    width, height = left + cols * cell + 20, top + rows * cell + 20
    finite = m[np.isfinite(m)]
    lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    span = (hi - lo) or 1.0
    body = [f"<rect width='{width}' height='{height}' fill='white'/>"]
    if title:
        body.append(
            f"<text x='{width / 2:.1f}' y='20' text-anchor='middle' font-size='15' font-weight='600' fill='#222'>{_esc(title)}</text>"
        )
    for i in range(rows):
        body.append(
            f"<text x='{left - 6}' y='{top + i * cell + cell / 2 + 4:.1f}' text-anchor='end' font-size='11' fill='#333'>{_esc(rl[i])}</text>"
        )
        for j in range(cols):
            v = m[i, j]
            t = (v - lo) / span if math.isfinite(v) else 0.0
            r, g, b = (int(255 + (c - 255) * t) for c in (0, 114, 178))
            body.append(
                f"<rect x='{left + j * cell}' y='{top + i * cell}' width='{cell - 1}' height='{cell - 1}' fill='rgb({r},{g},{b})'><title>{_esc(rl[i])} / {_esc(cl[j])}: {_fmt(v)}</title></rect>"
            )
            if annotate and math.isfinite(v):
                ink = "white" if t > 0.55 else "#222"
                body.append(
                    f"<text x='{left + j * cell + cell / 2:.1f}' y='{top + i * cell + cell / 2 + 4:.1f}' text-anchor='middle' font-size='11' fill='{ink}'>{_esc(fmt.format(v))}</text>"
                )
    for j in range(cols):
        body.append(
            f"<text x='{left + j * cell + cell / 2:.1f}' y='{top - 6}' text-anchor='middle' font-size='11' fill='#333'>{_esc(cl[j])}</text>"
        )
    return _svg(width, height, body)


def save_svg(svg: str, path: Union[str, os.PathLike]) -> Path:
    """Grava a string SVG em ``path`` (UTF-8)."""
    out = Path(path)
    out.write_text(svg, encoding="utf-8")
    return out


def html_report(title: str, sections: Sequence[Tuple[str, str]]) -> str:
    """Página HTML com seções ``(título, conteúdo)``; conteúdo que começa com
    ``<svg`` é embutido como gráfico, o resto vira parágrafo/pre."""
    parts = [
        "<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{_esc(title)}</title>",
        "<style>body{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;max-width:960px;"
        "margin:24px auto;padding:0 16px;color:#222;background:#fff}h1{font-size:24px}"
        "h2{font-size:18px;margin-top:28px}svg{max-width:100%;height:auto}"
        "pre{background:#f6f6f6;padding:12px;overflow-x:auto}</style></head><body>",
        f"<h1>{_esc(title)}</h1>",
    ]
    for heading, content in sections:
        parts.append(f"<h2>{_esc(heading)}</h2>")
        if content.lstrip().startswith("<svg"):
            parts.append(content)
        elif "\n" in content:
            parts.append(f"<pre>{_esc(content)}</pre>")
        else:
            parts.append(f"<p>{_esc(content)}</p>")
    parts.append("</body></html>")
    return "".join(parts)


def save_html(page: str, path: Union[str, os.PathLike]) -> Path:
    """Grava a página HTML em ``path`` (UTF-8)."""
    out = Path(path)
    out.write_text(page, encoding="utf-8")
    return out
