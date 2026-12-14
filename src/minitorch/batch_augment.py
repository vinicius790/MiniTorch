"""Aumentos de lote para classificação: MixUp e CutMix.

Estas operações atuam em arrays NumPy antes da criação de ``Tensor`` e devolvem
``(x_mixed, y_a, y_b, lambda_efetivo)``. A função ``mixed_loss`` combina a perda
para os dois alvos sem exigir que o usuário reimplemente a ponderação.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy as np

from minitorch.tensor import Tensor

__all__ = ["BatchMixup", "BatchCutMix", "mixed_loss"]


def _batch(x: Any, y: Any) -> Tuple[np.ndarray, np.ndarray]:
    xa = x.data if isinstance(x, Tensor) else np.asarray(x)
    ya = y.data if isinstance(y, Tensor) else np.asarray(y)
    if xa.ndim < 2:
        raise ValueError("x deve conter lote e ao menos uma dimensão de features")
    if ya.ndim < 1 or ya.shape[0] != xa.shape[0]:
        raise ValueError("x e y devem ter o mesmo tamanho na primeira dimensão")
    if xa.shape[0] < 1:
        raise ValueError("lote vazio não pode ser aumentado")
    if (
        not np.issubdtype(xa.dtype, np.number)
        or np.iscomplexobj(xa)
        or not np.isfinite(xa).all()
    ):
        raise ValueError("x deve conter apenas valores reais numéricos finitos")
    return np.asarray(xa), np.asarray(ya)


class BatchMixup:
    """Mistura pares aleatórios por combinação convexa de entradas.

    Referência: Zhang et al., *mixup: Beyond Empirical Risk Minimization* (2017).
    ``alpha`` controla a distribuição Beta; ``p`` controla a probabilidade de
    aplicar a transformação. Os rótulos retornados continuam separados para que
    perdas com soft labels ou qualquer outra função possam ser usadas.
    """

    def __init__(
        self, alpha: float = 0.2, p: float = 1.0, rng: Optional[np.random.Generator] = None
    ):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha deve ser finito e > 0")
        if not np.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError("p deve estar em [0, 1]")
        self.alpha, self.p = float(alpha), float(p)
        self.rng = rng if rng is not None else np.random.default_rng()

    def __call__(self, x: Any, y: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        xa, ya = _batch(x, y)
        if xa.shape[0] < 2 or self.rng.random() >= self.p:
            return xa.copy(), ya.copy(), ya.copy(), 1.0
        lam = float(self.rng.beta(self.alpha, self.alpha))
        permutation = self.rng.permutation(xa.shape[0])
        # Inteiros (p.ex. pixels uint8) precisam ser promovidos antes da mistura;
        # converter de volta para o dtype original truncaria a combinação convexa.
        mixed_dtype = np.result_type(xa.dtype, np.float32)
        values = xa.astype(mixed_dtype, copy=False)
        mixed = lam * values + (1.0 - lam) * values[permutation]
        return mixed.astype(mixed_dtype, copy=False), ya.copy(), ya[permutation].copy(), lam

    def state_dict(self) -> dict:
        return {"type": type(self).__name__, "alpha": self.alpha, "p": self.p,
                "rng_state": self.rng.bit_generator.state}

    def load_state_dict(self, state: dict) -> None:
        if (
            state.get("type") != type(self).__name__
            or state.get("alpha") != self.alpha
            or state.get("p") != self.p
        ):
            raise ValueError("estado incompatível com BatchMixup")
        self.rng.bit_generator.state = state["rng_state"]

    def __repr__(self) -> str:
        return f"BatchMixup(alpha={self.alpha}, p={self.p})"


class BatchCutMix:
    """Substitui uma região de cada imagem por outra imagem do mesmo lote.

    Referência: Yun et al., *CutMix: Regularization Strategy to Train Strong
    Classifiers with Localizable Features* (2019). Recalcula lambda pela área
    realmente recortada após limitar a caixa aos limites da imagem.
    """

    def __init__(
        self, alpha: float = 1.0, p: float = 1.0, rng: Optional[np.random.Generator] = None
    ):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha deve ser finito e > 0")
        if not np.isfinite(p) or not 0.0 <= p <= 1.0:
            raise ValueError("p deve estar em [0, 1]")
        self.alpha, self.p = float(alpha), float(p)
        self.rng = rng if rng is not None else np.random.default_rng()

    def __call__(self, x: Any, y: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        xa, ya = _batch(x, y)
        if xa.ndim < 3:
            raise ValueError(
                "BatchCutMix espera imagens com lote e dimensões espaciais (..., H, W)"
            )
        n, height, width = xa.shape[0], xa.shape[-2], xa.shape[-1]
        if n < 2 or self.rng.random() >= self.p:
            return xa.copy(), ya.copy(), ya.copy(), 1.0
        lam_sampled = float(self.rng.beta(self.alpha, self.alpha))
        ratio = np.sqrt(1.0 - lam_sampled)
        cut_h = int(round(height * ratio))
        cut_w = int(round(width * ratio))
        center_y = int(self.rng.integers(0, height))
        center_x = int(self.rng.integers(0, width))
        y1 = max(center_y - cut_h // 2, 0)
        y2 = min(center_y + (cut_h + 1) // 2, height)
        x1 = max(center_x - cut_w // 2, 0)
        x2 = min(center_x + (cut_w + 1) // 2, width)
        permutation = self.rng.permutation(n)
        mixed = np.array(xa, copy=True)
        if y2 > y1 and x2 > x1:
            mixed[..., y1:y2, x1:x2] = xa[permutation, ..., y1:y2, x1:x2]
        area = (y2 - y1) * (x2 - x1)
        lam = 1.0 - area / float(height * width)
        return mixed, ya.copy(), ya[permutation].copy(), float(lam)

    def state_dict(self) -> dict:
        return {"type": type(self).__name__, "alpha": self.alpha, "p": self.p,
                "rng_state": self.rng.bit_generator.state}

    def load_state_dict(self, state: dict) -> None:
        if (
            state.get("type") != type(self).__name__
            or state.get("alpha") != self.alpha
            or state.get("p") != self.p
        ):
            raise ValueError("estado incompatível com BatchCutMix")
        self.rng.bit_generator.state = state["rng_state"]

    def __repr__(self) -> str:
        return f"BatchCutMix(alpha={self.alpha}, p={self.p})"


def mixed_loss(
    loss_fn: Callable[[Tensor, Any], Tensor],
    prediction: Tensor,
    target_a: Any,
    target_b: Any,
    lam: float,
) -> Tensor:
    """Calcula ``lambda * loss(pred, y_a) + (1-lambda) * loss(pred, y_b)``."""
    if not np.isfinite(lam) or not 0.0 <= lam <= 1.0:
        raise ValueError("lam deve estar em [0, 1]")
    return loss_fn(prediction, target_a) * lam + loss_fn(prediction, target_b) * (1.0 - lam)
