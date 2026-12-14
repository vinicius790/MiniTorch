"""Explicabilidade: atribuição de importância às entradas via gradientes.

* :func:`saliency` — |∂y_c/∂x| (Simonyan et al., 2014).
* :func:`input_x_gradient` — x ⊙ ∂y_c/∂x.
* :func:`integrated_gradients` — (x − x′) ⊙ ∫₀¹ ∂y_c(x′ + α(x − x′))/∂x dα
  (Sundararajan et al., 2017). Satisfaz **completude**: a soma das atribuições é
  ``y_c(x) − y_c(x′)`` (``return_delta=True`` devolve o erro da quadratura).
* :func:`smoothgrad` — média da saliência sob ruído (Smilkov et al., 2017).
* :func:`grad_cam` — mapa de ativação ponderado pelos gradientes de uma camada
  convolucional (Selvaraju et al., 2017).
* :func:`occlusion` — queda do score ao cobrir janelas da imagem (Zeiler & Fergus, 2014).

Todas recebem um ``model`` (``Module`` ou função ``x -> logits (N, C)``), entradas
``x`` (N, …) e ``target`` (classe por amostra; padrão = classe prevista). O modo
``eval()`` é usado durante o cálculo e o modo anterior é restaurado no fim.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional, Tuple, Union

import numpy as np

from minitorch import functional as F
from minitorch.nn.module import Module
from minitorch.tensor import Tensor, no_grad

__all__ = [
    "saliency",
    "input_x_gradient",
    "integrated_gradients",
    "smoothgrad",
    "grad_cam",
    "occlusion",
]

Model = Union[Module, Callable[[Tensor], Tensor]]
Target = Optional[Union[int, np.ndarray]]


@contextmanager
def _eval(model: Model) -> Iterator[None]:
    was = model.training if isinstance(model, Module) else None
    if isinstance(model, Module):
        model.eval()
    try:
        yield
    finally:
        if isinstance(model, Module) and was is not None:
            model.train(was)


def _targets(model: Model, x: np.ndarray, target: Target) -> np.ndarray:
    if target is None:
        with no_grad():
            return np.argmax(model(Tensor(x)).data, axis=1)
    t = np.asarray(target, dtype=np.int64)
    return np.full(x.shape[0], int(t)) if t.ndim == 0 else t


def _grad_of_target(
    model: Model, x: np.ndarray, target: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Gradiente de ``Σ_i y[i, target_i]`` em relação à entrada, e os scores."""
    leaf = Tensor(x, requires_grad=True)
    out = model(leaf)
    if out.ndim != 2:
        raise ValueError(f"o modelo deve devolver (N, C); devolveu shape {out.shape}")
    score = out.gather(1, target[:, None]).reshape(-1)
    score.sum().backward()
    grad = leaf.grad if leaf.grad is not None else np.zeros_like(x)
    return grad, score.data


def _as_input(x: Union[Tensor, np.ndarray]) -> np.ndarray:
    return np.asarray(x.data if isinstance(x, Tensor) else x, dtype=np.float64)


def saliency(
    model: Model, x: Union[Tensor, np.ndarray], target: Target = None, absolute: bool = True
) -> np.ndarray:
    """Gradiente do score da classe-alvo em relação à entrada (|·| por padrão)."""
    arr = _as_input(x)
    with _eval(model):
        g, _ = _grad_of_target(model, arr, _targets(model, arr, target))
    return np.abs(g) if absolute else g


def input_x_gradient(
    model: Model, x: Union[Tensor, np.ndarray], target: Target = None
) -> np.ndarray:
    """Entrada ⊙ gradiente do score da classe-alvo."""
    arr = _as_input(x)
    with _eval(model):
        g, _ = _grad_of_target(model, arr, _targets(model, arr, target))
    return arr * g


def integrated_gradients(
    model: Model,
    x: Union[Tensor, np.ndarray],
    target: Target = None,
    baseline: Optional[np.ndarray] = None,
    steps: int = 50,
    return_delta: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Integrated Gradients com regra do trapézio em ``steps`` intervalos.

    Todos os pontos do caminho vão num único lote (um forward/backward).
    ``return_delta`` devolve também ``Σ atribuições − (y(x) − y(x′))`` por amostra.
    """
    if steps < 1:
        raise ValueError("steps deve ser >= 1")
    arr = _as_input(x)
    base = (
        np.zeros_like(arr)
        if baseline is None
        else np.broadcast_to(np.asarray(baseline, dtype=np.float64), arr.shape)
    )
    n = arr.shape[0]
    alphas = np.linspace(0.0, 1.0, steps + 1)
    weights = np.full(steps + 1, 1.0 / steps)
    weights[[0, -1]] *= 0.5  # trapézio
    with _eval(model):
        tgt = _targets(model, arr, target)
        shape = (steps + 1,) + (1,) * arr.ndim
        path = base[None] + alphas.reshape(shape) * (arr - base)[None]
        flat = path.reshape((-1,) + arr.shape[1:])
        grads, scores = _grad_of_target(model, flat, np.tile(tgt, steps + 1))
    grads = grads.reshape((steps + 1,) + arr.shape)
    avg = np.tensordot(weights, grads, axes=(0, 0))
    attributions = (arr - base) * avg
    if not return_delta:
        return attributions
    scores = scores.reshape(steps + 1, n)
    delta = attributions.reshape(n, -1).sum(axis=1) - (scores[-1] - scores[0])
    return attributions, delta


def smoothgrad(
    model: Model,
    x: Union[Tensor, np.ndarray],
    target: Target = None,
    n_samples: int = 25,
    noise_level: float = 0.15,
    absolute: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Média da saliência sobre ``n_samples`` cópias com ruído gaussiano
    (desvio ``noise_level · (max − min)`` de cada amostra)."""
    arr = _as_input(x)
    g = rng if rng is not None else np.random.default_rng()
    with _eval(model):
        tgt = _targets(model, arr, target)
        span = (
            arr.reshape(arr.shape[0], -1).max(1) - arr.reshape(arr.shape[0], -1).min(1)
        ).reshape((-1,) + (1,) * (arr.ndim - 1))
        noisy = arr[None] + noise_level * span[None] * g.standard_normal((n_samples,) + arr.shape)
        grads, _ = _grad_of_target(
            model, noisy.reshape((-1,) + arr.shape[1:]), np.tile(tgt, n_samples)
        )
    grads = grads.reshape((n_samples,) + arr.shape)
    return (np.abs(grads) if absolute else grads).mean(axis=0)


def grad_cam(
    model: Model,
    layer: Module,
    x: Union[Tensor, np.ndarray],
    target: Target = None,
    upsample: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """Grad-CAM sobre a saída (N, K, h, w) de ``layer``.

    ``cam = ReLU(Σ_k α_k A_k)`` com ``α_k`` = média espacial de ∂y_c/∂A_k.
    ``upsample`` redimensiona (bilinear) para o tamanho espacial da entrada;
    ``normalize`` escala cada mapa para [0, 1].
    """
    arr = _as_input(x)
    captured: dict = {}

    def hook(_: Module, __: Any, out: Tensor) -> None:
        if isinstance(out, Tensor) and out.requires_grad:  # ignora o forward sem gradiente
            out.retain_grad()
            captured["a"] = out

    handle = layer.register_forward_hook(hook)
    try:
        with _eval(model):
            tgt = _targets(model, arr, target)
            _grad_of_target(model, arr, tgt)
    finally:
        handle.remove()
    act = captured.get("a")
    if act is None or act.ndim != 4:
        raise ValueError("grad_cam: a camada deve produzir ativações (N, K, h, w) no forward")
    grads = act.grad if act.grad is not None else np.zeros_like(act.data)
    alpha = grads.mean(axis=(2, 3), keepdims=True)
    cam = np.maximum((alpha * act.data).sum(axis=1), 0.0)  # (N, h, w)
    if upsample and arr.ndim == 4 and cam.shape[1:] != arr.shape[2:]:
        with no_grad():
            cam = F.interpolate(Tensor(cam[:, None]), size=arr.shape[2:], mode="bilinear").data[
                :, 0
            ]
    if normalize:
        mx = cam.reshape(cam.shape[0], -1).max(axis=1).reshape(-1, 1, 1)
        cam = np.where(mx > 0, cam / np.where(mx > 0, mx, 1.0), 0.0)
    return cam


def occlusion(
    model: Model,
    x: Union[Tensor, np.ndarray],
    target: Target = None,
    window: int = 3,
    stride: int = 1,
    baseline: float = 0.0,
) -> np.ndarray:
    """Mapa (N, H, W) com a queda média do score quando cada pixel é coberto por
    uma janela ``window × window`` preenchida com ``baseline``."""
    arr = _as_input(x)
    if arr.ndim != 4:
        raise ValueError("occlusion espera imagens (N, C, H, W)")
    if window < 1 or stride < 1:
        raise ValueError("window e stride devem ser >= 1")
    n, _, h, w = arr.shape
    with _eval(model), no_grad():
        tgt = _targets(model, arr, target)
        base_score = model(Tensor(arr)).data[np.arange(n), tgt]
        heat = np.zeros((n, h, w))
        counts = np.zeros((h, w))
        for r in range(0, h - window + 1, stride):
            for c in range(0, w - window + 1, stride):
                occluded = arr.copy()
                occluded[:, :, r : r + window, c : c + window] = baseline
                drop = base_score - model(Tensor(occluded)).data[np.arange(n), tgt]
                heat[:, r : r + window, c : c + window] += drop[:, None, None]
                counts[r : r + window, c : c + window] += 1
    return heat / np.maximum(counts, 1)
