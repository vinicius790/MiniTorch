"""Transformações de dados por amostra (estilo ``torchvision.transforms``), em NumPy.

As imagens são arrays ``(C, H, W)`` ou ``(H, W)`` (as duas últimas dimensões são
espaciais). Transformações aleatórias aceitam ``rng`` para reprodutibilidade e
são usadas com ``data.TransformDataset``::

    aug = Compose([RandomCrop(28, padding=2), RandomHorizontalFlip(), Normalize(0.13, 0.31)])
    train = TransformDataset(TensorDataset(X, y), transform=aug)
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "Compose",
    "Lambda",
    "Normalize",
    "Reshape",
    "RandomHorizontalFlip",
    "RandomVerticalFlip",
    "RandomRotation90",
    "RandomCrop",
    "GaussianNoise",
    "RandomErasing",
]

Generator = Optional[np.random.Generator]


def _rng(rng: Generator) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng()


def _check_prob(p: float) -> None:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p deve estar em [0, 1]; recebeu {p}")


class Compose:
    """Aplica as transformações em sequência."""

    def __init__(self, transforms: Sequence[Callable[[Any], Any]]) -> None:
        self.transforms = list(transforms)

    def __call__(self, x: Any) -> Any:
        for t in self.transforms:
            x = t(x)
        return x

    def __repr__(self) -> str:
        inner = "\n".join(f"  {t!r}" for t in self.transforms)
        return f"Compose(\n{inner}\n)"


class Lambda:
    """Envolve uma função qualquer."""

    def __init__(self, fn: Callable[[Any], Any]) -> None:
        self.fn = fn

    def __call__(self, x: Any) -> Any:
        return self.fn(x)

    def __repr__(self) -> str:
        return "Lambda()"


class Normalize:
    """(x - mean) / std, com mean/std escalares ou um por canal (eixo 0)."""

    def __init__(
        self, mean: Union[float, Sequence[float]], std: Union[float, Sequence[float]]
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        if (self.std <= 0).any():
            raise ValueError("std deve ser > 0")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.mean.ndim == 0:
            return (x - self.mean) / self.std
        shape = (-1,) + (1,) * (x.ndim - 1)
        return (x - self.mean.reshape(shape)) / self.std.reshape(shape)

    def __repr__(self) -> str:
        return f"Normalize(mean={self.mean.tolist()}, std={self.std.tolist()})"


class Reshape:
    """Muda o shape da amostra (ex.: 784 → (1, 28, 28))."""

    def __init__(self, shape: Sequence[int]) -> None:
        self.shape = tuple(shape)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x).reshape(self.shape)

    def __repr__(self) -> str:
        return f"Reshape({self.shape})"


class RandomHorizontalFlip:
    """Espelha a imagem horizontalmente com probabilidade ``p``."""

    def __init__(self, p: float = 0.5, rng: Generator = None) -> None:
        _check_prob(p)
        self.p, self.rng = p, _rng(rng)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        return x[..., ::-1].copy() if self.rng.random() < self.p else x

    def __repr__(self) -> str:
        return f"RandomHorizontalFlip(p={self.p})"


class RandomVerticalFlip:
    """Espelha a imagem verticalmente com probabilidade ``p``."""

    def __init__(self, p: float = 0.5, rng: Generator = None) -> None:
        _check_prob(p)
        self.p, self.rng = p, _rng(rng)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        return x[..., ::-1, :].copy() if self.rng.random() < self.p else x

    def __repr__(self) -> str:
        return f"RandomVerticalFlip(p={self.p})"


class RandomRotation90:
    """Gira por um múltiplo aleatório de 90° (imagens quadradas)."""

    def __init__(self, rng: Generator = None) -> None:
        self.rng = _rng(rng)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        if x.shape[-1] != x.shape[-2]:
            raise ValueError("RandomRotation90 exige imagens quadradas")
        return np.rot90(x, k=int(self.rng.integers(0, 4)), axes=(-2, -1)).copy()

    def __repr__(self) -> str:
        return "RandomRotation90()"


class RandomCrop:
    """Recorte aleatório de ``size`` após preencher ``padding`` zeros nas bordas."""

    def __init__(
        self, size: Union[int, Tuple[int, int]], padding: int = 0, rng: Generator = None
    ) -> None:
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        if padding < 0 or min(self.size) < 1:
            raise ValueError("size deve ser >= 1 e padding >= 0")
        self.padding = padding
        self.rng = _rng(rng)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        p = self.padding
        if p:
            pad = [(0, 0)] * (x.ndim - 2) + [(p, p), (p, p)]
            x = np.pad(x, pad)
        h, w = x.shape[-2:]
        th, tw = self.size
        if th > h or tw > w:
            raise ValueError(f"recorte {self.size} maior que a imagem {(h, w)}")
        i = int(self.rng.integers(0, h - th + 1))
        j = int(self.rng.integers(0, w - tw + 1))
        return x[..., i : i + th, j : j + tw].copy()

    def __repr__(self) -> str:
        return f"RandomCrop(size={self.size}, padding={self.padding})"


class GaussianNoise:
    """Soma ruído gaussiano N(0, std²)."""

    def __init__(self, std: float = 0.1, rng: Generator = None) -> None:
        if std < 0:
            raise ValueError("std deve ser >= 0")
        self.std, self.rng = std, _rng(rng)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return x + self.std * self.rng.standard_normal(x.shape)

    def __repr__(self) -> str:
        return f"GaussianNoise(std={self.std})"


class RandomErasing:
    """Cutout (DeVries & Taylor, 2017): apaga um retângulo aleatório com prob. ``p``."""

    def __init__(
        self,
        p: float = 0.5,
        scale: Tuple[float, float] = (0.02, 0.2),
        value: float = 0.0,
        rng: Generator = None,
    ) -> None:
        _check_prob(p)
        if not 0 < scale[0] <= scale[1] <= 1:
            raise ValueError("scale deve satisfazer 0 < min <= max <= 1")
        self.p, self.scale, self.value, self.rng = p, scale, value, _rng(rng)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.array(x, dtype=np.float64, copy=True)
        if self.rng.random() >= self.p:
            return x
        h, w = x.shape[-2:]
        area = self.rng.uniform(*self.scale) * h * w
        side = max(1, int(round(np.sqrt(area))))
        eh, ew = min(side, h), min(side, w)
        i = int(self.rng.integers(0, h - eh + 1))
        j = int(self.rng.integers(0, w - ew + 1))
        x[..., i : i + eh, j : j + ew] = self.value
        return x

    def __repr__(self) -> str:
        return f"RandomErasing(p={self.p}, scale={self.scale})"
