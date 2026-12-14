"""Gradient checkpointing: troca memória por computação.

Um trecho ``fn`` executado com :func:`checkpoint` roda o forward **sem** guardar
a fita intermediária; no backward o trecho é **recalculado** com gradiente
habilitado e só então propagado. Para uma rede de ``L`` camadas dividida em
``√L`` segmentos, a memória de ativações cai de O(L) para O(√L) ao custo de um
forward extra.

O estado do gerador global (e dos ``rng`` dos módulos envolvidos) é restaurado
na recomputação, então Dropout produz **a mesma máscara** nas duas passagens e os
gradientes são idênticos aos de uma execução sem checkpoint.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from minitorch.nn.module import Module
from minitorch.tensor import (
    Function,
    Tensor,
    _run_backward,
    _wrap,
    enable_grad,
    get_rng,
    no_grad,
)

__all__ = ["checkpoint", "checkpoint_sequential"]


def _module_generators(fn: Any) -> List[np.random.Generator]:
    mods: List[Module] = []
    if isinstance(fn, Module):
        mods = list(fn.modules())
    elif isinstance(fn, (list, tuple)):
        for m in fn:
            if isinstance(m, Module):
                mods.extend(m.modules())
    gens: List[np.random.Generator] = []
    for m in mods:
        g = getattr(m, "rng", None)
        if isinstance(g, np.random.Generator) and all(g is not h for h in gens):
            gens.append(g)
    return gens


class _RngSnapshot:
    """Estado do gerador global + geradores próprios dos módulos.

    O global é restaurado no gerador **corrente** (``get_rng()`` no momento da
    restauração): ``manual_seed`` troca o objeto, mas Dropout sem ``rng`` usa
    sempre o corrente.
    """

    def __init__(self, generators: Sequence[np.random.Generator]) -> None:
        self.global_state: Dict[str, Any] = get_rng().bit_generator.state
        self.generators = list(generators)
        self.states: List[Dict[str, Any]] = [g.bit_generator.state for g in self.generators]

    def restore(self) -> None:
        get_rng().bit_generator.state = self.global_state
        for g, st in zip(self.generators, self.states):
            g.bit_generator.state = st


class _Checkpoint(Function):
    fn: Any
    args: Tuple[Any, ...]
    tensor_slots: List[int]
    n_inputs: int
    rng: Optional[_RngSnapshot]

    @classmethod
    def apply(  # type: ignore[override]
        cls,
        fn: Any,
        args: Tuple[Any, ...],
        params: Sequence[Tensor],
        preserve_rng_state: bool,
        rng_owner: Any,
    ) -> Tensor:
        snapshot = _RngSnapshot(_module_generators(rng_owner)) if preserve_rng_state else None
        with no_grad():
            out = fn(*args)
        if not isinstance(out, Tensor):
            raise TypeError(
                f"checkpoint: a função deve devolver um único Tensor; devolveu {type(out).__name__}"
            )
        slots = [i for i, a in enumerate(args) if isinstance(a, Tensor)]
        inputs = [args[i] for i in slots]
        seen = {id(t) for t in inputs}
        extra = [p for p in params if id(p) not in seen]
        parents = tuple(inputs) + tuple(extra)
        ctx = cls(*parents)
        ctx.fn, ctx.args, ctx.tensor_slots = fn, args, slots
        ctx.n_inputs, ctx.rng = len(inputs), snapshot
        return _wrap(out.data, ctx, parents)

    def backward(self, grad: np.ndarray) -> Tuple[Optional[np.ndarray], ...]:
        current = _RngSnapshot(self.rng.generators) if self.rng is not None else None
        args = list(self.args)
        fresh: List[Tensor] = []
        for slot in self.tensor_slots:
            src = args[slot]
            leaf = Tensor(src.data, requires_grad=src.requires_grad, dtype=src.data.dtype)
            args[slot] = leaf
            fresh.append(leaf)
        params = list(self.parents[self.n_inputs :])
        saved_hooks = [p._hooks for p in params]
        for p in params:  # os hooks dos parâmetros rodam uma vez só, no backward externo
            p._hooks = None
        try:
            if self.rng is not None:
                self.rng.restore()
            with enable_grad():
                out = self.fn(*args)
            if not isinstance(out, Tensor) or out.shape != grad.shape:
                raise RuntimeError("checkpoint: a recomputação produziu uma saída diferente")
            targets = fresh + params
            if not out.requires_grad:
                return tuple(None for _ in targets)
            captured = _run_backward(
                out, grad, accumulate=False, capture={id(t) for t in targets if t.requires_grad}
            )
        finally:
            for p, hooks in zip(params, saved_hooks):
                p._hooks = hooks
            if current is not None:
                current.restore()
        return tuple(captured.get(id(t)) for t in targets)


def checkpoint(
    fn: Any,
    *args: Any,
    params: Optional[Sequence[Tensor]] = None,
    preserve_rng_state: bool = True,
) -> Tensor:
    """Executa ``fn(*args)`` sem guardar ativações intermediárias.

    Args:
        fn: função ou ``Module`` que devolve **um** Tensor.
        *args: argumentos de ``fn`` (tensores recebem gradiente; o resto passa direto).
        params: tensores usados por ``fn`` além dos argumentos. Se ``fn`` é um
            ``Module`` e ``params`` é omitido, usa ``fn.parameters()``. Para
            funções comuns que usam pesos, **passe-os aqui** — senão eles não
            recebem gradiente.
        preserve_rng_state: recalcula com o mesmo estado aleatório (Dropout).
    """
    if params is None:
        params = list(fn.parameters()) if isinstance(fn, Module) else []
    trainable = [p for p in params if isinstance(p, Tensor) and p.requires_grad]
    return _Checkpoint.apply(fn, tuple(args), trainable, preserve_rng_state, fn)


def checkpoint_sequential(
    functions: Union[Sequence[Module], Module],
    segments: int,
    x: Tensor,
    preserve_rng_state: bool = True,
) -> Tensor:
    """Divide uma sequência de módulos em ``segments`` blocos com checkpoint.

    O último bloco roda normalmente (seu forward seria recalculado logo em
    seguida de qualquer forma), como em ``torch.utils.checkpoint``.
    """
    mods = list(functions.children()) if isinstance(functions, Module) else list(functions)
    if not mods:
        raise ValueError("checkpoint_sequential: nenhuma camada")
    if not 1 <= segments <= len(mods):
        raise ValueError(f"segments deve estar em [1, {len(mods)}]; recebeu {segments}")
    bounds = np.linspace(0, len(mods), segments + 1).round().astype(int)
    for s in range(segments):
        chunk = mods[bounds[s] : bounds[s + 1]]
        # inalcançável: com 1 <= segments <= len(mods) as fronteiras são estritamente crescentes
        # (verificado por enumeração para len < 400); o ramo existe só como guarda defensiva
        if not chunk:  # pragma: no cover
            continue
        if s == segments - 1:
            for m in chunk:
                x = m(x)
            break

        def run(inp: Tensor, chunk: List[Module] = chunk) -> Tensor:
            for m in chunk:
                inp = m(inp)
            return inp

        params = [p for m in chunk for p in m.parameters()]
        trainable = [p for p in params if p.requires_grad]
        x = _Checkpoint.apply(run, (x,), trainable, preserve_rng_state, chunk)
    return x
