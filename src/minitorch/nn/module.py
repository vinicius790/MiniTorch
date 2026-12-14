"""Classe base ``Module``: registro de parâmetros/submódulos/buffers, state_dict e hooks."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Set, Tuple

import numpy as np

from minitorch.nn.parameter import Parameter
from minitorch.tensor import Tensor


class IncompatibleKeys(NamedTuple):
    """Resultado de ``load_state_dict(strict=False)``."""

    missing_keys: List[str]
    unexpected_keys: List[str]


class RemovableHandle:
    """Devolvido ao registrar um hook; ``handle.remove()`` desfaz o registro."""

    _next_id = 0

    def __init__(self, hooks: Dict[int, Callable]) -> None:
        self._hooks = hooks
        self.id = RemovableHandle._next_id
        RemovableHandle._next_id += 1

    def remove(self) -> None:
        self._hooks.pop(self.id, None)

    def __enter__(self) -> RemovableHandle:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.remove()


def _addindent(text: str, spaces: int) -> str:
    return text.replace("\n", "\n" + " " * spaces)


def _check_name(name: Any, kind: str) -> None:
    if not isinstance(name, str) or not name:
        raise TypeError(f"o nome do {kind} deve ser uma string não vazia; recebeu {name!r}")
    if "." in name:
        raise KeyError(f"o nome do {kind} não pode conter '.': {name!r}")


class Module:
    """Base para camadas e modelos (estilo ``torch.nn.Module``).

    Subclasses chamam ``super().__init__()``, criam seus ``Parameter`` /
    submódulos como atributos e implementam ``forward``. O registro é automático:
    ``parameters()``, ``state_dict()``, ``train()/eval()`` e ``zero_grad()``
    percorrem a árvore inteira.
    """

    training: bool

    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "_buffers", OrderedDict())
        object.__setattr__(self, "_forward_hooks", OrderedDict())
        object.__setattr__(self, "_forward_pre_hooks", OrderedDict())
        object.__setattr__(self, "training", True)

    # ------------------------------------------------------------- forward
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__} não implementa forward()")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        for hook in list(self._forward_pre_hooks.values()):
            res = hook(self, args)
            if res is not None:
                args = res if isinstance(res, tuple) else (res,)
        out = self.forward(*args, **kwargs)
        for hook in list(self._forward_hooks.values()):
            res = hook(self, args, out)
            if res is not None:
                out = res
        return out

    def register_forward_pre_hook(self, hook: Callable) -> RemovableHandle:
        """``hook(module, inputs)`` antes do forward; pode devolver novas entradas."""
        handle = RemovableHandle(self._forward_pre_hooks)
        self._forward_pre_hooks[handle.id] = hook
        return handle

    def register_forward_hook(self, hook: Callable) -> RemovableHandle:
        """``hook(module, inputs, output)`` após o forward; pode devolver nova saída."""
        handle = RemovableHandle(self._forward_hooks)
        self._forward_hooks[handle.id] = hook
        return handle

    # ------------------------------------------------------------ registro
    def __setattr__(self, key: str, value: Any) -> None:
        d = self.__dict__
        params = d.get("_parameters")
        if params is None:
            if isinstance(value, (Parameter, Module)):
                raise AttributeError(
                    "chame super().__init__() antes de atribuir Parameters ou Modules"
                )
            object.__setattr__(self, key, value)
            return
        modules, buffers = d["_modules"], d["_buffers"]
        if isinstance(value, Parameter):
            modules.pop(key, None)
            buffers.pop(key, None)
            params[key] = value
        elif isinstance(value, Module):
            params.pop(key, None)
            buffers.pop(key, None)
            modules[key] = value
        elif key in buffers:
            if value is not None and not isinstance(value, np.ndarray):
                value = np.asarray(value)
            buffers[key] = value
        else:
            # o atributo deixou de ser Parameter/Module (ex.: self.bias = None)
            params.pop(key, None)
            modules.pop(key, None)
        object.__setattr__(self, key, value)

    def __delattr__(self, key: str) -> None:
        for registry in ("_parameters", "_modules", "_buffers"):
            self.__dict__.get(registry, {}).pop(key, None)
        object.__delattr__(self, key)

    def register_buffer(self, name: str, value: Optional[Any]) -> None:
        """Registra um array que faz parte do estado mas não é treinável
        (ex.: médias móveis do BatchNorm). Entra no ``state_dict``."""
        if "_buffers" not in self.__dict__:
            raise AttributeError("chame super().__init__() antes de register_buffer")
        _check_name(name, "buffer")
        if hasattr(self, name) and name not in self._buffers:
            raise KeyError(f"atributo {name!r} já existe")
        arr = None if value is None else np.asarray(value)
        self._parameters.pop(name, None)
        self._modules.pop(name, None)
        self._buffers[name] = arr
        object.__setattr__(self, name, arr)

    def register_parameter(self, name: str, param: Optional[Parameter]) -> None:
        _check_name(name, "parâmetro")
        if param is not None and not isinstance(param, Parameter):
            raise TypeError(f"esperado Parameter ou None; recebeu {type(param).__name__}")
        setattr(self, name, param)

    def add_module(self, name: str, module: Optional[Module]) -> None:
        _check_name(name, "módulo")
        if module is not None and not isinstance(module, Module):
            raise TypeError(f"esperado Module ou None; recebeu {type(module).__name__}")
        if module is None:
            self._modules[name] = None  # type: ignore[assignment]
            object.__setattr__(self, name, None)
        else:
            setattr(self, name, module)

    # ------------------------------------------------------------ iteração
    def named_children(self) -> Iterator[Tuple[str, Module]]:
        memo: Set[int] = set()
        for name, m in self._modules.items():
            if m is not None and id(m) not in memo:
                memo.add(id(m))
                yield name, m

    def children(self) -> Iterator[Module]:
        for _, m in self.named_children():
            yield m

    def named_modules(
        self, memo: Optional[Set[int]] = None, prefix: str = ""
    ) -> Iterator[Tuple[str, Module]]:
        if memo is None:
            memo = set()
        if id(self) in memo:
            return
        memo.add(id(self))
        yield prefix, self
        for name, m in self._modules.items():
            if m is None:
                continue
            yield from m.named_modules(memo, f"{prefix}.{name}" if prefix else name)

    def modules(self) -> Iterator[Module]:
        for _, m in self.named_modules():
            yield m

    def named_parameters(
        self, prefix: str = "", recurse: bool = True
    ) -> Iterator[Tuple[str, Parameter]]:
        """(nome, parâmetro) da árvore, sem repetir parâmetros compartilhados."""
        memo: Set[int] = set()
        mods = self.named_modules(prefix=prefix) if recurse else iter([(prefix, self)])
        for mod_prefix, mod in mods:
            for name, p in mod._parameters.items():
                if p is None or id(p) in memo:
                    continue
                memo.add(id(p))
                yield (f"{mod_prefix}.{name}" if mod_prefix else name), p

    def parameters(self, recurse: bool = True) -> Iterator[Parameter]:
        """Parâmetros da árvore, sem repetir os compartilhados entre módulos."""
        for _, p in self.named_parameters(recurse=recurse):
            yield p

    def named_buffers(
        self, prefix: str = "", recurse: bool = True
    ) -> Iterator[Tuple[str, np.ndarray]]:
        memo: Set[int] = set()
        mods = self.named_modules(prefix=prefix) if recurse else iter([(prefix, self)])
        for mod_prefix, mod in mods:
            for name, b in mod._buffers.items():
                if b is None or id(b) in memo:
                    continue
                memo.add(id(b))
                yield (f"{mod_prefix}.{name}" if mod_prefix else name), b

    def buffers(self, recurse: bool = True) -> Iterator[np.ndarray]:
        for _, b in self.named_buffers(recurse=recurse):
            yield b

    def num_parameters(self, trainable_only: bool = False) -> int:
        """Total de escalares nos parâmetros (opcionalmente só os treináveis)."""
        return sum(
            int(p.data.size) for p in self.parameters() if p.requires_grad or not trainable_only
        )

    # --------------------------------------------------------------- estado
    def train(self, mode: bool = True) -> Module:
        for m in self.modules():
            object.__setattr__(m, "training", bool(mode))
        return self

    def eval(self) -> Module:
        return self.train(False)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.parameters():
            if set_to_none or p.grad is None:
                p.grad = None
            else:
                p.grad = np.zeros_like(p.grad)

    def requires_grad_(self, requires_grad: bool = True) -> Module:
        """Congela (False) ou descongela (True) todos os parâmetros."""
        for p in self.parameters():
            p.requires_grad_(requires_grad)
        return self

    def apply(self, fn: Callable[[Module], Any]) -> Module:
        """Aplica ``fn`` a cada submódulo (filhos primeiro) e a si mesmo."""
        for m in self.children():
            m.apply(fn)
        fn(self)
        return self

    def to(self, dtype: Any) -> Module:
        """Converte parâmetros e buffers de ponto flutuante para ``dtype``."""
        dt = np.dtype(dtype)
        if dt.kind != "f":
            raise TypeError(f"to() aceita apenas dtypes de ponto flutuante; recebeu {dt}")
        for m in self.modules():
            for p in m._parameters.values():
                if p is not None and p.data.dtype.kind == "f" and p.data.dtype != dt:
                    p.data = p.data.astype(dt)
                    if p.grad is not None:
                        p.grad = p.grad.astype(dt)
            for name, b in list(m._buffers.items()):
                if b is not None and b.dtype.kind == "f" and b.dtype != dt:
                    nb = b.astype(dt)
                    m._buffers[name] = nb
                    object.__setattr__(m, name, nb)
        return self

    def float(self) -> Module:
        return self.to(np.float32)

    def double(self) -> Module:
        return self.to(np.float64)

    # ------------------------------------------------------------ state_dict
    def state_dict(self, prefix: str = "") -> OrderedDict[str, np.ndarray]:
        """Cópia de todos os parâmetros e buffers, indexada por nome hierárquico."""
        out: OrderedDict[str, np.ndarray] = OrderedDict()
        self._save_to_state_dict(out, prefix)
        return out

    def _save_to_state_dict(self, dest: Dict[str, np.ndarray], prefix: str) -> None:
        for name, p in self._parameters.items():
            if p is not None:
                dest[prefix + name] = p.data.copy()
        for name, b in self._buffers.items():
            if b is not None:
                dest[prefix + name] = np.array(b, copy=True)
        for name, m in self._modules.items():
            if m is not None:
                m._save_to_state_dict(dest, prefix + name + ".")

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True
    ) -> IncompatibleKeys:
        """Carrega pesos/buffers. Com ``strict=True`` exige exatamente as mesmas chaves."""
        expected = self.state_dict()
        missing = [k for k in expected if k not in state_dict]
        unexpected = [k for k in state_dict if k not in expected]
        if strict and (missing or unexpected):
            raise KeyError(f"state_dict incompatível: faltando={missing}, inesperadas={unexpected}")
        bad = [
            f"{k}: esperado {expected[k].shape}, recebido {np.shape(v)}"
            for k, v in state_dict.items()
            if k in expected and tuple(np.shape(v)) != tuple(expected[k].shape)
        ]
        if bad:
            raise ValueError("shapes incompatíveis no state_dict:\n  " + "\n  ".join(bad))
        self._load_from_state_dict(state_dict, "")
        return IncompatibleKeys(missing, unexpected)

    def _load_from_state_dict(self, state_dict: Mapping[str, Any], prefix: str) -> None:
        for name, p in self._parameters.items():
            key = prefix + name
            if p is not None and key in state_dict:
                p.data = np.array(state_dict[key], dtype=p.data.dtype, copy=True)
        for name, b in list(self._buffers.items()):
            key = prefix + name
            if key in state_dict:
                src = np.asarray(state_dict[key])
                new = np.array(src, dtype=b.dtype if b is not None else src.dtype, copy=True)
                self._buffers[name] = new
                object.__setattr__(self, name, new)
        for name, m in self._modules.items():
            if m is not None:
                m._load_from_state_dict(state_dict, prefix + name + ".")

    # ------------------------------------------------------------------ repr
    def extra_repr(self) -> str:
        """Texto extra mostrado entre parênteses no ``repr`` (sobrescreva nas camadas)."""
        return ""

    def __repr__(self) -> str:
        extra = self.extra_repr()
        lines = extra.split("\n") if extra else []
        child_lines = [f"({name}): " + _addindent(repr(m), 2) for name, m in self._modules.items()]
        lines += child_lines
        main = type(self).__name__ + "("
        if lines:
            if len(lines) == 1 and not child_lines:
                main += lines[0]
            else:
                main += "\n  " + "\n  ".join(lines) + "\n"
        return main + ")"

    def __dir__(self) -> List[str]:
        keys = set(super().__dir__())
        for registry in ("_parameters", "_modules", "_buffers"):
            keys.update(self.__dict__.get(registry, {}).keys())
        return sorted(keys)


__all__ = ["Module", "RemovableHandle", "IncompatibleKeys", "Parameter", "Tensor"]
