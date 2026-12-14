"""LoRA — adaptação de baixo posto (Hu et al., 2021).

Em vez de ajustar uma matriz ``W`` (out × in) inteira, congela-se ``W`` e
aprende-se ``ΔW = (α/r)·B·A`` com ``A`` (r × in) e ``B`` (out × r), r ≪ min(in, out).
``B`` começa em zero, então o modelo adaptado é **idêntico** ao original no
início do ajuste; depois de treinar, ``merge()`` incorpora ``ΔW`` em ``W`` e a
inferência volta a custar exatamente o mesmo que antes.

Uso típico::

    nomes = apply_lora(modelo, target_modules=("q_proj", "v_proj"), r=4, alpha=8)
    opt = optim.AdamW([p for p in modelo.parameters() if p.requires_grad], lr=1e-3)
    ...  # treino: só A e B recebem gradiente
    merge_lora(modelo)                    # para inferência
    salvar(lora_state_dict(modelo))       # só os adaptadores (poucos KB)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from minitorch.nn import init
from minitorch.nn.dropout import Dropout
from minitorch.nn.linear import Linear
from minitorch.nn.module import Module
from minitorch.nn.parameter import Parameter
from minitorch.tensor import Tensor

__all__ = [
    "LoRALinear",
    "apply_lora",
    "mark_only_lora_as_trainable",
    "lora_state_dict",
    "merge_lora",
    "unmerge_lora",
]


class LoRALinear(Module):
    """Envolve uma ``Linear`` congelada com um adaptador de posto ``r``."""

    def __init__(
        self,
        base: Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if not isinstance(base, Linear):
            raise TypeError(f"LoRALinear envolve uma Linear; recebeu {type(base).__name__}")
        if r < 1:
            raise ValueError(f"r deve ser >= 1; recebeu {r}")
        self.base = base
        self.r, self.alpha = r, float(alpha)
        self.scaling = self.alpha / r
        base.weight.requires_grad = False
        if base.bias is not None:
            base.bias.requires_grad = False
        self.lora_A = Parameter(np.zeros((r, base.in_features)), "lora_A")
        self.lora_B = Parameter(np.zeros((base.out_features, r)), "lora_B")
        init.kaiming_uniform_(self.lora_A, a=math.sqrt(5), rng=rng)  # como em nn.Linear do PyTorch
        # Tensor converte para float64 por padrão; os adaptadores seguem o dtype do modelo base
        dt = base.weight.data.dtype
        self.lora_A.data = self.lora_A.data.astype(dt)
        self.lora_B.data = self.lora_B.data.astype(dt)
        self.lora_dropout = Dropout(dropout, rng)
        self.merged = False

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def delta_weight(self) -> np.ndarray:
        """``ΔW = (α/r)·B·A`` como array (out × in)."""
        return self.scaling * (self.lora_B.data @ self.lora_A.data)

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        if self.merged:
            return out
        h = self.lora_dropout(x) @ self.lora_A.T
        return out + (h @ self.lora_B.T) * self.scaling

    def merge(self) -> None:
        """Soma ΔW em W (inferência sem custo extra). Idempotente."""
        if not self.merged:
            w = self.base.weight.data
            self.base.weight.data = (w + self.delta_weight()).astype(w.dtype, copy=False)
            self.merged = True

    def unmerge(self) -> None:
        """Desfaz ``merge()`` (para continuar treinando o adaptador)."""
        if self.merged:
            w = self.base.weight.data
            self.base.weight.data = (w - self.delta_weight()).astype(w.dtype, copy=False)
            self.merged = False

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, r={self.r}, "
            f"alpha={self.alpha:g}, merged={self.merged}"
        )


def _matches(name: str, targets: Sequence[str]) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    return any(name == t or leaf == t or name.endswith("." + t) for t in targets)


def apply_lora(
    model: Module,
    target_modules: Sequence[str] = ("q_proj", "v_proj"),
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    freeze_others: bool = True,
) -> List[str]:
    """Troca cada ``Linear`` cujo nome casa com ``target_modules`` por ``LoRALinear``.

    Um alvo casa com o nome completo (``"blocks.0.attn.q_proj"``), com o último
    componente (``"q_proj"``) ou com um sufixo (``"attn.q_proj"``). Devolve os nomes
    trocados; com ``freeze_others`` congela todo o resto do modelo.
    """
    replaced: List[str] = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, Linear) and _matches(full, target_modules):
                setattr(module, child_name, LoRALinear(child, r, alpha, dropout, rng))
                replaced.append(full)
    if not replaced:
        raise ValueError(f"nenhuma Linear casou com {list(target_modules)}")
    if freeze_others:
        mark_only_lora_as_trainable(model)
    return replaced


def mark_only_lora_as_trainable(model: Module, bias: str = "none") -> None:
    """Deixa treináveis só ``lora_A``/``lora_B`` (``bias="all"`` libera todos os bias)."""
    if bias not in ("none", "all"):
        raise ValueError("bias deve ser 'none' ou 'all'")
    for name, p in model.named_parameters():
        leaf = name.rsplit(".", 1)[-1]
        p.requires_grad = leaf in ("lora_A", "lora_B") or (bias == "all" and leaf == "bias")


def lora_state_dict(model: Module) -> Dict[str, np.ndarray]:
    """Só os pesos dos adaptadores (para salvar/compartilhar o ajuste fino)."""
    return {k: v for k, v in model.state_dict().items() if k.endswith(("lora_A", "lora_B"))}


def merge_lora(model: Module) -> int:
    """Mescla todos os adaptadores do modelo; devolve quantos foram mesclados."""
    mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    for m in mods:
        m.merge()
    return len(mods)


def unmerge_lora(model: Module) -> int:
    """Desfaz ``merge_lora`` em todos os adaptadores; devolve quantos."""
    mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    for m in mods:
        m.unmerge()
    return len(mods)
