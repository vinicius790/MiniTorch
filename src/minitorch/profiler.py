"""Profiler de operações: tempo e memória por ``Function`` (forward e backward).

Uso::

    from minitorch import profiler

    with profiler.profile() as prof:
        loss = model(x).sum()
        loss.backward()
    print(prof.table(row_limit=10))
    prof.export_chrome_trace("trace.json")  # abra em chrome://tracing ou ui.perfetto.dev

Funciona instrumentando, só durante o bloco ``with``, os métodos ``apply`` e
``backward`` de todas as subclasses de ``Function`` (inclusive as definidas pelo
usuário). Fora do bloco nada muda e não há custo. O **tempo próprio** de uma op
desconta o tempo de ops chamadas dentro dela (ex.: uma ``Function`` composta).
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union

import numpy as np

from minitorch.tensor import Function, Tensor

__all__ = ["profile", "record_function", "OpStats", "Event"]

_ACTIVE: Optional[profile] = None


@dataclass
class Event:
    """Um intervalo medido (unidades: microssegundos desde o início do perfil)."""

    name: str
    phase: str  # "forward", "backward" ou "user"
    start_us: float
    duration_us: float
    self_us: float
    nbytes: int = 0
    shapes: str = ""


@dataclass
class OpStats:
    """Agregado por operação (e por shapes, com ``record_shapes=True``)."""

    name: str
    shapes: str = ""
    forward_calls: int = 0
    forward_ms: float = 0.0
    forward_self_ms: float = 0.0
    backward_calls: int = 0
    backward_ms: float = 0.0
    backward_self_ms: float = 0.0
    output_bytes: int = 0

    @property
    def total_ms(self) -> float:
        return self.forward_self_ms + self.backward_self_ms

    @property
    def calls(self) -> int:
        return self.forward_calls + self.backward_calls


def _all_function_classes() -> List[Type[Function]]:
    seen: List[Type[Function]] = []
    stack = list(Function.__subclasses__())
    while stack:
        cls = stack.pop()
        if cls not in seen:
            seen.append(cls)
            stack.extend(cls.__subclasses__())
    return seen


def _shapes_of(args: Tuple[Any, ...]) -> str:
    """Shapes dos tensores de entrada (listas de tensores são achatadas, como em
    ``ctx.parents``), para que forward e backward caiam na mesma linha."""
    parts = []
    for a in args:
        if isinstance(a, Tensor):
            parts.append(str(tuple(a.shape)))
        elif isinstance(a, (list, tuple)):
            parts.extend(str(tuple(t.shape)) for t in a if isinstance(t, Tensor))
    return " ".join(parts)


class profile:
    """Contexto que mede cada operação executada dentro dele.

    Args:
        record_shapes: agrega também pelos shapes das entradas (mais detalhado).
        enabled: ``False`` torna o contexto um no-op (útil para ligar por flag).
    """

    def __init__(self, record_shapes: bool = False, enabled: bool = True) -> None:
        self.record_shapes = record_shapes
        self.enabled = enabled
        self.events: List[Event] = []
        self._patched: List[Tuple[type, str, Any]] = []
        self._t0 = 0
        self._children: List[float] = []  # pilha: tempo de filhos de cada chamada aberta
        self._wall_ns = 0

    # ------------------------------------------------------------ medição
    def _now_us(self) -> float:
        return (time.perf_counter_ns() - self._t0) / 1000.0

    def _measure(self, name: str, phase: str, fn: Callable[[], Any], shapes: str = "") -> Any:
        start = self._now_us()
        self._children.append(0.0)
        try:
            out = fn()
        finally:
            dur = self._now_us() - start
            child = self._children.pop()
            if self._children:
                self._children[-1] += dur
        nbytes = out.data.nbytes if isinstance(out, Tensor) else 0
        self.events.append(Event(name, phase, start, dur, max(dur - child, 0.0), nbytes, shapes))
        return out

    def _wrap_apply(self, original: classmethod) -> classmethod:
        func = original.__func__
        prof = self

        def apply(cls: type, *args: Any, **kwargs: Any) -> Any:
            shapes = _shapes_of(args) if prof.record_shapes else ""
            return prof._measure(
                cls.__name__, "forward", lambda: func(cls, *args, **kwargs), shapes
            )

        return classmethod(apply)

    def _wrap_backward(self, func: Callable) -> Callable:
        prof = self

        def backward(ctx: Function, grad: np.ndarray) -> Any:
            shapes = _shapes_of(tuple(ctx.parents)) if prof.record_shapes else ""
            return prof._measure(type(ctx).__name__, "backward", lambda: func(ctx, grad), shapes)

        return backward

    # ------------------------------------------------------------ contexto
    def __enter__(self) -> profile:
        global _ACTIVE
        if not self.enabled:
            return self
        if _ACTIVE is not None:
            raise RuntimeError("já existe um profiler ativo; perfis não podem ser aninhados")
        _ACTIVE = self
        self.events = []
        self._t0 = time.perf_counter_ns()
        for cls in _all_function_classes():
            own = cls.__dict__
            if "apply" in own and isinstance(own["apply"], classmethod):
                self._patched.append((cls, "apply", own["apply"]))
                cls.apply = self._wrap_apply(own["apply"])
            if "backward" in own and callable(own["backward"]):
                self._patched.append((cls, "backward", own["backward"]))
                cls.backward = self._wrap_backward(own["backward"])
        return self

    def __exit__(self, *exc: Any) -> bool:
        global _ACTIVE
        if not self.enabled:
            return False
        for cls, attr, original in reversed(self._patched):
            setattr(cls, attr, original)
        self._patched = []
        self._wall_ns = time.perf_counter_ns() - self._t0
        _ACTIVE = None
        return False

    # ----------------------------------------------------------- relatórios
    @property
    def wall_time_ms(self) -> float:
        """Duração total do bloco ``with``."""
        return self._wall_ns / 1e6

    def key_averages(self) -> List[OpStats]:
        """Estatísticas agregadas, da op mais cara (tempo próprio) para a mais barata."""
        table: Dict[Tuple[str, str], OpStats] = {}
        for ev in self.events:
            if ev.phase == "user":
                continue
            key = (ev.name, ev.shapes if self.record_shapes else "")
            st = table.get(key)
            if st is None:
                st = table[key] = OpStats(ev.name, key[1])
            if ev.phase == "forward":
                st.forward_calls += 1
                st.forward_ms += ev.duration_us / 1000.0
                st.forward_self_ms += ev.self_us / 1000.0
                st.output_bytes += ev.nbytes
            else:
                st.backward_calls += 1
                st.backward_ms += ev.duration_us / 1000.0
                st.backward_self_ms += ev.self_us / 1000.0
        return sorted(table.values(), key=lambda s: s.total_ms, reverse=True)

    def user_ranges(self) -> Dict[str, float]:
        """Tempo total (ms) de cada ``record_function`` aberto durante o perfil."""
        out: Dict[str, float] = defaultdict(float)
        for ev in self.events:
            if ev.phase == "user":
                out[ev.name] += ev.duration_us / 1000.0
        return dict(out)

    def table(self, sort_by: str = "total", row_limit: Optional[int] = None) -> str:
        """Tabela de texto. ``sort_by``: total, forward, backward, calls ou memory."""
        keys = {
            "total": lambda s: s.total_ms,
            "forward": lambda s: s.forward_self_ms,
            "backward": lambda s: s.backward_self_ms,
            "calls": lambda s: s.calls,
            "memory": lambda s: s.output_bytes,
        }
        if sort_by not in keys:
            raise ValueError(f"sort_by deve ser um de {sorted(keys)}; recebeu {sort_by!r}")
        stats = sorted(self.key_averages(), key=keys[sort_by], reverse=True)
        if row_limit is not None:
            stats = stats[:row_limit]
        total = sum(s.total_ms for s in self.key_averages()) or 1.0
        name_w = max(
            [len("operação")] + [len(s.name + (" " + s.shapes if s.shapes else "")) for s in stats]
        )
        name_w = min(name_w, 60)
        header = (
            f"{'operação':<{name_w}} {'fwd':>6} {'fwd ms':>9} {'bwd':>6} {'bwd ms':>9} "
            f"{'total ms':>9} {'%':>6} {'saída':>10}"
        )
        lines = [header, "-" * len(header)]
        for s in stats:
            label = (s.name + (" " + s.shapes if s.shapes else ""))[:name_w]
            lines.append(
                f"{label:<{name_w}} {s.forward_calls:>6} {s.forward_self_ms:>9.3f} "
                f"{s.backward_calls:>6} {s.backward_self_ms:>9.3f} {s.total_ms:>9.3f} "
                f"{100 * s.total_ms / total:>5.1f}% {_fmt_bytes(s.output_bytes):>10}"
            )
        lines.append("-" * len(header))
        lines.append(
            f"tempo total no bloco: {self.wall_time_ms:.3f} ms | eventos: {len(self.events)}"
        )
        return "\n".join(lines)

    def export_chrome_trace(self, path: Union[str, os.PathLike]) -> Path:
        """Grava os eventos no formato Trace Event (``chrome://tracing``/Perfetto)."""
        tids = {"forward": 0, "backward": 1, "user": 2}
        trace = {
            "traceEvents": [
                {
                    "name": ev.name,
                    "cat": ev.phase,
                    "ph": "X",
                    "ts": round(ev.start_us, 3),
                    "dur": round(ev.duration_us, 3),
                    "pid": 0,
                    "tid": tids[ev.phase],
                    "args": {"bytes": ev.nbytes, "shapes": ev.shapes} if ev.phase != "user" else {},
                }
                for ev in self.events
            ],
            "displayTimeUnit": "ms",
        }
        out = Path(path)
        out.write_text(json.dumps(trace), encoding="utf-8")
        return out


class record_function:
    """Marca um trecho com nome próprio dentro de um ``profile`` ativo::

    with profiler.record_function("atenção"):
        ...

    Sem profiler ativo é um no-op.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._start = 0.0

    def __enter__(self) -> record_function:
        if _ACTIVE is not None:
            self._start = _ACTIVE._now_us()
        return self

    def __exit__(self, *exc: Any) -> bool:
        if _ACTIVE is not None:
            dur = _ACTIVE._now_us() - self._start
            _ACTIVE.events.append(Event(self.name, "user", self._start, dur, dur))
        return False


def _fmt_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"  # pragma: no cover
