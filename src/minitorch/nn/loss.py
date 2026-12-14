"""Funções de perda como módulos (envolvem ``minitorch.functional``)."""

from __future__ import annotations

from typing import Any, Optional

from minitorch import functional as F
from minitorch.nn.module import Module
from minitorch.tensor import Tensor


class _Loss(Module):
    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        F._check_reduction(reduction)
        self.reduction = reduction

    def extra_repr(self) -> str:
        return f"reduction={self.reduction!r}"


class MSELoss(_Loss):
    """Erro quadrático médio."""

    def forward(self, pred: Tensor, target: Any) -> Tensor:
        return F.mse_loss(pred, target, self.reduction)


class L1Loss(_Loss):
    """Erro absoluto médio."""

    def forward(self, pred: Tensor, target: Any) -> Tensor:
        return F.l1_loss(pred, target, self.reduction)


class SmoothL1Loss(_Loss):
    """L1 suavizada perto de zero (quadrática abaixo de ``beta``)."""

    def __init__(self, reduction: str = "mean", beta: float = 1.0) -> None:
        super().__init__(reduction)
        self.beta = beta

    def forward(self, pred: Tensor, target: Any) -> Tensor:
        return F.smooth_l1_loss(pred, target, self.reduction, self.beta)


class HuberLoss(_Loss):
    """Perda de Huber: quadrática até ``delta``, linear depois."""

    def __init__(self, reduction: str = "mean", delta: float = 1.0) -> None:
        super().__init__(reduction)
        self.delta = delta

    def forward(self, pred: Tensor, target: Any) -> Tensor:
        return F.huber_loss(pred, target, self.reduction, self.delta)


class CrossEntropyLoss(_Loss):
    """Entropia cruzada sobre logits, com ``label_smoothing``, pesos por classe e ``ignore_index``."""

    def __init__(
        self,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
        weight: Optional[Any] = None,
        ignore_index: int = -100,
    ) -> None:
        super().__init__(reduction)
        self.label_smoothing = label_smoothing
        self.weight = weight
        self.ignore_index = ignore_index

    def forward(self, logits: Tensor, targets: Any) -> Tensor:
        return F.cross_entropy(
            logits, targets, self.reduction, self.label_smoothing, self.weight, self.ignore_index
        )

    def extra_repr(self) -> str:
        return (
            f"reduction={self.reduction!r}, label_smoothing={self.label_smoothing}, "
            f"ignore_index={self.ignore_index}"
        )


class NLLLoss(_Loss):
    """Log-verossimilhança negativa sobre log-probabilidades."""

    def forward(self, log_probs: Tensor, targets: Any) -> Tensor:
        return F.nll_loss(log_probs, targets, self.reduction)


class BCELoss(_Loss):
    """Entropia cruzada binária sobre probabilidades."""

    def forward(self, probs: Tensor, targets: Any) -> Tensor:
        return F.binary_cross_entropy(probs, targets, self.reduction)


class BCEWithLogitsLoss(_Loss):
    """Entropia cruzada binária sobre logits (estável)."""

    def __init__(self, reduction: str = "mean", pos_weight: Optional[Any] = None) -> None:
        super().__init__(reduction)
        self.pos_weight = pos_weight

    def forward(self, logits: Tensor, targets: Any) -> Tensor:
        return F.binary_cross_entropy_with_logits(logits, targets, self.reduction, self.pos_weight)


class KLDivLoss(Module):
    """Divergência KL entre log-probabilidades previstas e o alvo."""

    def __init__(self, reduction: str = "batchmean") -> None:
        super().__init__()
        if reduction not in ("batchmean", "mean", "sum", "none"):
            raise ValueError(f"reduction inválida para KLDivLoss: {reduction!r}")
        self.reduction = reduction

    def forward(self, log_input: Tensor, target: Any) -> Tensor:
        return F.kl_div(log_input, target, self.reduction)

    def extra_repr(self) -> str:
        return f"reduction={self.reduction!r}"


class GaussianNLLLoss(_Loss):
    """NLL gaussiana com variância prevista pelo modelo."""

    def __init__(self, reduction: str = "mean", full: bool = False, eps: float = 1e-6) -> None:
        super().__init__(reduction)
        self.full, self.eps = full, eps

    def forward(self, pred: Tensor, target: Any, var: Any) -> Tensor:
        return F.gaussian_nll_loss(pred, target, var, self.full, self.eps, self.reduction)


class PoissonNLLLoss(_Loss):
    """NLL de Poisson para contagens."""

    def __init__(self, reduction: str = "mean", log_input: bool = True) -> None:
        super().__init__(reduction)
        self.log_input = log_input

    def forward(self, pred: Tensor, target: Any) -> Tensor:
        return F.poisson_nll_loss(pred, target, self.log_input, reduction=self.reduction)


class MarginRankingLoss(_Loss):
    """Perda de ranking com margem entre dois escores."""

    def __init__(self, margin: float = 0.0, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.margin = margin

    def forward(self, x1: Tensor, x2: Tensor, target: Any) -> Tensor:
        return F.margin_ranking_loss(x1, x2, target, self.margin, self.reduction)


class HingeEmbeddingLoss(_Loss):
    """Perda hinge para pares semelhantes (+1) e diferentes (−1)."""

    def __init__(self, margin: float = 1.0, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.margin = margin

    def forward(self, x: Tensor, target: Any) -> Tensor:
        return F.hinge_embedding_loss(x, target, self.margin, self.reduction)


class CosineEmbeddingLoss(_Loss):
    """Perda por similaridade de cosseno entre pares."""

    def __init__(self, margin: float = 0.0, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.margin = margin

    def forward(self, x1: Tensor, x2: Tensor, target: Any) -> Tensor:
        return F.cosine_embedding_loss(x1, x2, target, self.margin, self.reduction)


class TripletMarginLoss(_Loss):
    """Perda de tripleto: âncora mais perto do positivo que do negativo."""

    def __init__(
        self, margin: float = 1.0, p: float = 2.0, eps: float = 1e-6, reduction: str = "mean"
    ) -> None:
        super().__init__(reduction)
        self.margin, self.p, self.eps = margin, p, eps

    def forward(self, anchor: Tensor, positive: Tensor, negative: Tensor) -> Tensor:
        return F.triplet_margin_loss(
            anchor, positive, negative, self.margin, self.p, self.eps, self.reduction
        )


class MultiMarginLoss(_Loss):
    """Hinge multiclasse com margem."""

    def __init__(self, p: int = 1, margin: float = 1.0, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.p, self.margin = p, margin

    def forward(self, logits: Tensor, targets: Any) -> Tensor:
        return F.multi_margin_loss(logits, targets, self.p, self.margin, self.reduction)


class FocalLoss(_Loss):
    """Focal loss binária sobre logits (``sigmoid_focal_loss``)."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits: Tensor, targets: Any) -> Tensor:
        return F.sigmoid_focal_loss(logits, targets, self.alpha, self.gamma, self.reduction)
