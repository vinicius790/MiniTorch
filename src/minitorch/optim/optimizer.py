"""Classe base ``Optimizer`` com grupos de parâmetros (estilo ``torch.optim``)."""

from __future__ import annotations

import numbers
import warnings
from typing import Any, Dict, Iterable, List, Mapping, Union

import numpy as np

from minitorch.tensor import Tensor

ParamsLike = Union[Iterable[Tensor], Iterable[Dict[str, Any]]]


_NONE_SENTINEL = "__MINITORCH_OPTIMIZER_NONE_V1__"


def _to_python(value: Any) -> Any:
    arr = np.asarray(value)
    if arr.ndim == 0:
        item = arr.item()
        return None if item == _NONE_SENTINEL else item
    return tuple(arr.tolist())


class Optimizer:
    """Base dos otimizadores.

    ``params`` pode ser um iterável de tensores ou uma lista de **grupos**
    (dicionários com ``"params"`` e hiperparâmetros próprios), por exemplo::

        Adam([{"params": model.backbone.parameters(), "lr": 1e-4},
              {"params": model.head.parameters()}], lr=1e-3)

    Hiperparâmetros ausentes num grupo vêm dos padrões do construtor. O estado de
    cada parâmetro é criado sob demanda no primeiro ``step()``; ``Parameter.data``
    é atualizado fora da fita. ``opt.lr`` lê o lr do primeiro grupo e, ao ser
    atribuído, altera o lr de **todos** os grupos.
    """

    def __init__(self, params: ParamsLike, defaults: Dict[str, Any]) -> None:
        params = list(params)
        if not params:
            raise ValueError("o otimizador recebeu uma lista vazia de parâmetros")
        self.defaults = dict(defaults)
        self.param_groups: List[Dict[str, Any]] = []
        self.params: List[Tensor] = []
        self.state: List[Dict[str, Any]] = []
        self._index: Dict[int, int] = {}
        groups = params if isinstance(params[0], dict) else [{"params": params}]
        for group in groups:
            self.add_param_group(group)

    # ---------------------------------------------------------------- grupos
    def add_param_group(self, group: Dict[str, Any]) -> None:
        """Adiciona um grupo de parâmetros (ex.: descongelar camadas no fine-tuning)."""
        if not isinstance(group, dict) or "params" not in group:
            raise TypeError("um grupo de parâmetros é um dict com a chave 'params'")
        raw = group["params"]
        candidates = [raw] if isinstance(raw, Tensor) else list(raw)
        unique: List[Tensor] = []
        seen_here = set()
        repeated = False
        for p in candidates:
            if not isinstance(p, Tensor):
                raise TypeError(
                    f"parâmetros devem ser Tensor/Parameter; recebeu {type(p).__name__}"
                )
            if id(p) in self._index:
                raise ValueError("um parâmetro aparece em mais de um grupo de parâmetros")
            if id(p) in seen_here:
                repeated = True
                continue
            seen_here.add(id(p))
            unique.append(p)
        if repeated:
            warnings.warn("parâmetros repetidos foram ignorados pelo otimizador", stacklevel=3)
        if not unique:
            raise ValueError("grupo de parâmetros vazio")
        new = {**self.defaults, **{k: v for k, v in group.items() if k != "params"}}
        new["params"] = unique
        self._validate(new)
        for p in unique:
            self._index[id(p)] = len(self.params)
            self.params.append(p)
            self.state.append({})
        self.param_groups.append(new)

    @staticmethod
    def _validate_finite_values(value: Any, name: str) -> None:
        """Rejeita NaN/Inf também dentro de tuplas (ex.: ``betas``/``eps``)."""
        if isinstance(value, (bool, np.bool_)) or value is None or isinstance(value, str):
            return
        if isinstance(value, numbers.Real):
            if not np.isfinite(float(value)):
                raise ValueError(f"hiperparâmetro {name!r} deve ser finito")
            return
        if isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                Optimizer._validate_finite_values(item, f"{name}[{index}]")

    def _validate(self, group: Dict[str, Any]) -> None:
        """Valida hiperparâmetros numéricos finitos; subclasses estendem regras."""
        for name, value in group.items():
            if name != "params":
                self._validate_finite_values(value, name)
        lr = group.get("lr")
        if isinstance(lr, (bool, np.bool_)) or not isinstance(lr, numbers.Real):
            raise TypeError("lr deve ser um número real")
        if not np.isfinite(float(lr)) or lr < 0:
            raise ValueError(f"lr deve ser finito e >= 0; recebeu {lr!r}")

    @property
    def lr(self) -> float:
        return self.param_groups[0]["lr"]

    @lr.setter
    def lr(self, value: float) -> None:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise TypeError("lr deve ser um número real")
        if not np.isfinite(float(value)) or value < 0:
            raise ValueError("lr deve ser finito e >= 0")
        staged = [dict(group, lr=float(value)) for group in self.param_groups]
        for group in staged:
            self._validate(group)
        for current, candidate in zip(self.param_groups, staged, strict=True):
            current["lr"] = candidate["lr"]

    def __getattr__(self, name: str) -> Any:
        # compatibilidade: opt.momentum, opt.betas... leem o primeiro grupo
        defaults = self.__dict__.get("defaults")
        groups = self.__dict__.get("param_groups")
        if defaults is not None and groups and name in defaults:
            return groups[0][name]
        raise AttributeError(f"{type(self).__name__!s} não tem o atributo {name!r}")

    # --------------------------------------------------------------- passos
    def zero_grad(self, set_to_none: bool = True) -> None:
        """Zera os gradientes (``None`` por padrão, como no PyTorch)."""
        for p in self.params:
            if set_to_none or p.grad is None:
                p.grad = None
            else:
                p.grad = np.zeros_like(p.grad)

    def step(self) -> None:
        """Um passo de otimização para todos os parâmetros com gradiente."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self._update(p, p.grad, self.state[self._index[id(p)]], group)

    def _update(self, p: Tensor, grad: np.ndarray, state: Dict[str, Any], group: Dict) -> None:
        raise NotImplementedError

    # ---------------------------------------------------------------- estado
    def _validate_state_array(self, parameter: Tensor, name: str, array: np.ndarray) -> None:
        """Valida shape de um tensor de estado antes de restaurá-lo.

        Otimizadores com estado fatorado (por exemplo, Adafactor) podem sobrescrever
        este método para permitir formas compactadas específicas.
        """
        if array.ndim and array.shape != parameter.data.shape:
            raise ValueError(
                f"state.{name}: shape {array.shape} difere do parâmetro {parameter.data.shape}"
            )

    def state_dict(self) -> Dict[str, np.ndarray]:
        """Estado plano (nome → array), pronto para ``minitorch.save``."""
        out: Dict[str, np.ndarray] = {}
        for gi, group in enumerate(self.param_groups):
            out[f"group.{gi}.params"] = np.array(
                [self._index[id(p)] for p in group["params"]], dtype=np.int64
            )
            for key, value in group.items():
                if key != "params":
                    # None não pode ser armazenado em NPZ sem pickle; use um
                    # marcador textual versionado e restaure-o em _to_python.
                    out[f"group.{gi}.{key}"] = np.asarray(
                        _NONE_SENTINEL if value is None else value
                    )
        for i, st in enumerate(self.state):
            for key, value in st.items():
                out[f"state.{i}.{key}"] = np.array(value, copy=True)
        return out

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restaura estado com validação integral antes de alterar o otimizador.

        Além de validar shapes, a versão atual confere a ordem exata dos índices
        de parâmetros em cada grupo. Isso evita aplicar silenciosamente momentos
        de um peso a outro quando o otimizador foi reconstruído com parâmetros
        reordenados. O formato legado de grupo único (`lr`/`hparam.*`) continua
        aceito para compatibilidade.
        """
        if not isinstance(state_dict, Mapping):
            raise TypeError("state_dict deve ser um mapeamento")
        keys = list(state_dict.keys())
        group_keys = [key for key in keys if isinstance(key, str) and key.startswith("group.")]
        staged_groups = [dict(group) for group in self.param_groups]

        if group_keys:
            parsed_groups: Dict[int, Dict[str, Any]] = {}
            for key in group_keys:
                parts = key.split(".", 2)
                if len(parts) != 3 or not parts[1].isdigit() or not parts[2]:
                    raise ValueError(f"chave de grupo inválida: {key!r}")
                parsed_groups.setdefault(int(parts[1]), {})[parts[2]] = state_dict[key]
            expected_indices = set(range(len(self.param_groups)))
            if set(parsed_groups) != expected_indices:
                raise ValueError("índices de grupos no state_dict não correspondem ao otimizador")
            for group_index, current_group in enumerate(self.param_groups):
                saved = parsed_groups[group_index]
                if "params" not in saved:
                    raise ValueError(f"state_dict não contém group.{group_index}.params")
                saved_indices = np.asarray(saved.pop("params"))
                expected = np.asarray([self._index[id(p)] for p in current_group["params"]])
                if saved_indices.ndim != 1 or saved_indices.dtype.kind not in "iu":
                    raise ValueError(
                        f"group.{group_index}.params deve ser um vetor de índices inteiros"
                    )
                if not np.array_equal(saved_indices, expected):
                    raise ValueError(
                        f"ordem/identidade dos parâmetros do grupo {group_index} difere do checkpoint"
                    )
                candidate = dict(current_group)
                for name, value in saved.items():
                    if name == "params":
                        raise ValueError("parâmetros não podem ser substituídos pelo state_dict")
                    candidate[name] = _to_python(value)
                self._validate(candidate)
                staged_groups[group_index] = candidate
        elif "lr" in state_dict:
            if len(self.param_groups) != 1:
                raise ValueError("formato legado de otimizador só pode restaurar um grupo")
            candidate = dict(self.param_groups[0])
            candidate["lr"] = _to_python(state_dict["lr"])
            for key in keys:
                if isinstance(key, str) and key.startswith("hparam."):
                    candidate[key[len("hparam.") :]] = _to_python(state_dict[key])
            self._validate(candidate)
            staged_groups[0] = candidate
        else:
            raise KeyError("state_dict de otimizador sem 'group.*' nem 'lr'")

        new_state: List[Dict[str, Any]] = [{} for _ in self.params]
        for key in keys:
            if not isinstance(key, str) or not key.startswith("state."):
                continue
            parts = key.split(".", 2)
            if len(parts) != 3 or not parts[1].isdigit() or not parts[2]:
                raise ValueError(f"chave de estado inválida: {key!r}")
            index = int(parts[1])
            name = parts[2]
            if index < 0 or index >= len(self.params):
                raise ValueError(f"estado para o parâmetro {index}, mas só há {len(self.params)}")
            array = np.asarray(state_dict[key])
            if array.dtype.kind not in "biufc":
                raise TypeError(f"state.{index}.{name} deve conter dados numéricos")
            if array.dtype.kind in "fc" and not np.all(np.isfinite(array)):
                raise ValueError(f"state.{index}.{name} contém NaN ou infinito")
            self._validate_state_array(self.params[index], name, array)
            new_state[index][name] = array.item() if array.ndim == 0 else np.array(array, copy=True)

        # Commit único: qualquer erro acima deixa grupos e estados intactos.
        self.param_groups = staged_groups
        self.state = new_state

    def __repr__(self) -> str:
        def fmt(group: Dict[str, Any]) -> str:
            hp = [f"lr={group['lr']}"]
            hp += [f"{k}={group[k]!r}" for k in self.defaults if k != "lr" and k in group]
            return ", ".join(hp)

        name = type(self).__name__
        if len(self.param_groups) == 1:
            return f"{name}({fmt(self.param_groups[0])})"
        body = "\n".join(
            f"  grupo {i} ({len(g['params'])} params): {fmt(g)}"
            for i, g in enumerate(self.param_groups)
        )
        return f"{name}(\n{body}\n)"
