"""``Parameter``: o tensor treinável registrado automaticamente pelos módulos."""

from __future__ import annotations

from typing import Any

from minitorch.tensor import Tensor


class Parameter(Tensor):
    """Tensor treinável: sempre folha e, por padrão, ``requires_grad=True``.

    Atribuir um ``Parameter`` a um atributo de ``Module`` o registra em
    ``module.parameters()`` (e no ``state_dict``).
    """

    def __init__(self, data: Any, name: str = "", requires_grad: bool = True) -> None:
        super().__init__(data, requires_grad=requires_grad, name=name)

    def __repr__(self) -> str:
        return "Parameter containing:\n" + super().__repr__()
