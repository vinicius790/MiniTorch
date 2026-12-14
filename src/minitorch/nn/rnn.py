"""Camadas recorrentes: células (RNNCell, LSTMCell, GRUCell) e sequências (RNN, LSTM, GRU).

As células são composições de operações do Tensor; o autograd faz a
retropropagação no tempo (BPTT) sozinho, graças ao grafo define-by-run.
As sequências suportam várias camadas, bidirecionalidade e dropout entre
camadas, com os mesmos shapes de estado do PyTorch: ``(num_layers·D, N, H)``.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple, Union

import numpy as np

from minitorch import functional as F
from minitorch.nn.container import ModuleList
from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.tensor import Tensor, cat, get_rng, stack, zeros

State = Union[Tensor, Tuple[Tensor, Tensor]]


class _CellBase(Module):
    _chunks = 1

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool,
        rng: Optional[np.random.Generator],
    ) -> None:
        super().__init__()
        if input_size < 1 or hidden_size < 1:
            raise ValueError("input_size e hidden_size devem ser >= 1")
        self.input_size = input_size
        self.hidden_size = hidden_size
        g = rng if rng is not None else get_rng()
        k = 1.0 / math.sqrt(hidden_size)  # init uniforme ±1/sqrt(H), como no PyTorch
        rows = self._chunks * hidden_size
        self.weight_ih = Parameter(g.uniform(-k, k, size=(rows, input_size)), "weight_ih")
        self.weight_hh = Parameter(g.uniform(-k, k, size=(rows, hidden_size)), "weight_hh")
        if bias:
            self.bias_ih = Parameter(g.uniform(-k, k, size=rows), "bias_ih")
            self.bias_hh = Parameter(g.uniform(-k, k, size=rows), "bias_hh")
        else:
            self.bias_ih = None  # type: ignore[assignment]
            self.bias_hh = None  # type: ignore[assignment]

    def _check_input(self, x: Tensor) -> None:
        if x.ndim != 2 or x.shape[1] != self.input_size:
            raise ValueError(
                f"{type(self).__name__} espera entrada (N, {self.input_size}); "
                f"recebeu shape={x.shape}"
            )

    def _zeros(self, x: Tensor) -> Tensor:
        return zeros(x.shape[0], self.hidden_size, dtype=x.dtype)

    def _projections(self, x: Tensor, h: Tensor) -> Tuple[Tensor, Tensor]:
        gi = x @ self.weight_ih.T
        gh = h @ self.weight_hh.T
        if self.bias_ih is not None:
            gi = gi + self.bias_ih
            gh = gh + self.bias_hh
        return gi, gh

    def extra_repr(self) -> str:
        return f"{self.input_size}, {self.hidden_size}, bias={self.bias_ih is not None}"


class RNNCell(_CellBase):
    """h' = tanh(x W_ihᵀ + b_ih + h W_hhᵀ + b_hh) (ou ReLU)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        nonlinearity: str = "tanh",
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        if nonlinearity not in ("tanh", "relu"):
            raise ValueError(f"nonlinearity deve ser 'tanh' ou 'relu'; recebeu {nonlinearity!r}")
        super().__init__(input_size, hidden_size, bias, rng)
        self.nonlinearity = nonlinearity

    def forward(self, x: Tensor, h: Optional[Tensor] = None) -> Tensor:
        self._check_input(x)
        h = self._zeros(x) if h is None else h
        gi, gh = self._projections(x, h)
        pre = gi + gh
        return pre.tanh() if self.nonlinearity == "tanh" else pre.relu()


class LSTMCell(_CellBase):
    """Célula LSTM (portões i, f, g, o): c' = f⊙c + i⊙g, h' = o⊙tanh(c')."""

    _chunks = 4

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__(input_size, hidden_size, bias, rng)

    def forward(
        self, x: Tensor, state: Optional[Tuple[Tensor, Tensor]] = None
    ) -> Tuple[Tensor, Tensor]:
        self._check_input(x)
        if state is None:
            h, c = self._zeros(x), self._zeros(x)
        else:
            h, c = state
        gi, gh = self._projections(x, h)
        gates = gi + gh
        hs = self.hidden_size
        i = gates[:, :hs].sigmoid()
        f = gates[:, hs : 2 * hs].sigmoid()
        g = gates[:, 2 * hs : 3 * hs].tanh()
        o = gates[:, 3 * hs :].sigmoid()
        c_new = f * c + i * g
        h_new = o * c_new.tanh()
        return h_new, c_new


class GRUCell(_CellBase):
    """Célula GRU: r, z portões; n = tanh(x_n + r⊙h_n); h' = (1-z)⊙n + z⊙h."""

    _chunks = 3

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__(input_size, hidden_size, bias, rng)

    def forward(self, x: Tensor, h: Optional[Tensor] = None) -> Tensor:
        self._check_input(x)
        h = self._zeros(x) if h is None else h
        gi, gh = self._projections(x, h)
        hs = self.hidden_size
        r = (gi[:, :hs] + gh[:, :hs]).sigmoid()
        z = (gi[:, hs : 2 * hs] + gh[:, hs : 2 * hs]).sigmoid()
        n = (gi[:, 2 * hs :] + r * gh[:, 2 * hs :]).tanh()
        return (1.0 - z) * n + z * h


class _SequenceBase(Module):
    """Aplica células ao longo do tempo, camada por camada (e nos dois sentidos).

    Entrada ``(T, N, D)`` (ou ``(N, T, D)`` com ``batch_first``). Saída
    ``(T, N, H·dirs)``; estado final ``(num_layers·dirs, N, H)``. As células ficam
    em ``self.cells`` na ordem camada0-ida, camada0-volta, camada1-ida, ...
    """

    _cell_cls: type = RNNCell
    _is_lstm = False

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        bias: bool,
        batch_first: bool,
        dropout: float,
        bidirectional: bool,
        rng: Optional[np.random.Generator],
        **cell_kwargs: Any,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers deve ser >= 1; recebeu {num_layers}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout deve estar em [0, 1); recebeu {dropout}")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.rng = rng
        dirs = 2 if bidirectional else 1
        cells = []
        for layer in range(num_layers):
            in_size = input_size if layer == 0 else hidden_size * dirs
            for _ in range(dirs):
                cells.append(
                    self._cell_cls(in_size, hidden_size, bias=bias, rng=rng, **cell_kwargs)
                )
        self.cells = ModuleList(cells)

    @property
    def num_directions(self) -> int:
        return 2 if self.bidirectional else 1

    def _check_state(self, state: State, n: int) -> None:
        expected = (self.num_layers * self.num_directions, n, self.hidden_size)
        parts = state if isinstance(state, tuple) else (state,)
        for part in parts:
            if tuple(part.shape) != expected:
                raise ValueError(f"estado inicial deve ter shape {expected}; recebeu {part.shape}")

    def _initial(self, state: Optional[State], idx: int) -> Optional[State]:
        if state is None:
            return None
        if self._is_lstm:
            h0, c0 = state  # type: ignore[misc]
            return h0[idx], c0[idx]
        return state[idx]  # type: ignore[index]

    def forward(self, x: Tensor, state: Optional[State] = None) -> Tuple[Tensor, State]:
        if x.ndim != 3:
            raise ValueError(
                f"{type(self).__name__} espera entrada 3D (T, N, D); recebeu shape={x.shape}"
            )
        if self.batch_first:
            x = x.swapaxes(0, 1)
        steps, n = x.shape[0], x.shape[1]
        if steps < 1:
            raise ValueError("a sequência precisa ter pelo menos 1 passo")
        if state is not None:
            self._check_state(state, n)
        dirs = self.num_directions
        inputs: List[Tensor] = [x[t] for t in range(steps)]
        finals: List[Any] = []
        for layer in range(self.num_layers):
            outputs = []
            for d in range(dirs):
                idx = layer * dirs + d
                cell = self.cells[idx]
                s = self._initial(state, idx)
                outs: List[Any] = [None] * steps
                order = range(steps) if d == 0 else range(steps - 1, -1, -1)
                for t in order:
                    s = cell(inputs[t], s)
                    outs[t] = s[0] if self._is_lstm else s
                outputs.append(outs)
                finals.append(s)
            if dirs == 2:
                inputs = [cat([outputs[0][t], outputs[1][t]], axis=-1) for t in range(steps)]
            else:
                inputs = outputs[0]
            if self.dropout and self.training and layer < self.num_layers - 1:
                inputs = [F.dropout(h, self.dropout, True, self.rng) for h in inputs]
        out = stack(inputs, axis=0)
        if self.batch_first:
            out = out.swapaxes(0, 1)
        if self._is_lstm:
            h_n = stack([f[0] for f in finals], axis=0)
            c_n = stack([f[1] for f in finals], axis=0)
            return out, (h_n, c_n)
        return out, stack(finals, axis=0)

    def extra_repr(self) -> str:
        return (
            f"{self.input_size}, {self.hidden_size}, num_layers={self.num_layers}, "
            f"batch_first={self.batch_first}, dropout={self.dropout}, "
            f"bidirectional={self.bidirectional}"
        )


class RNN(_SequenceBase):
    """RNN de Elman. Devolve ``(saídas, h_n)``."""

    _cell_cls = RNNCell

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        nonlinearity: str = "tanh",
        bias: bool = True,
        batch_first: bool = False,
        dropout: float = 0.0,
        bidirectional: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__(
            input_size,
            hidden_size,
            num_layers,
            bias,
            batch_first,
            dropout,
            bidirectional,
            rng,
            nonlinearity=nonlinearity,
        )


class LSTM(_SequenceBase):
    """LSTM. Devolve ``(saídas, (h_n, c_n))``."""

    _cell_cls = LSTMCell
    _is_lstm = True

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = False,
        dropout: float = 0.0,
        bidirectional: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__(
            input_size, hidden_size, num_layers, bias, batch_first, dropout, bidirectional, rng
        )


class GRU(_SequenceBase):
    """GRU. Devolve ``(saídas, h_n)``."""

    _cell_cls = GRUCell

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = False,
        dropout: float = 0.0,
        bidirectional: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__(
            input_size, hidden_size, num_layers, bias, batch_first, dropout, bidirectional, rng
        )
