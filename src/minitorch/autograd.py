"""Ferramentas de autograd: ``grad`` funcional, gradiente numérico e ``gradcheck``.

``gradcheck`` compara o gradiente da fita com diferenças centrais — a mesma
técnica usada nos testes do projeto para validar cada operação::

    from minitorch.autograd import gradcheck
    x = Tensor(np.random.randn(3, 4), requires_grad=True)
    assert gradcheck(lambda t: (t.tanh() * t).sum(axis=1), [x])
"""

from __future__ import annotations

import warnings
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from minitorch.tensor import (
    Function,
    Tensor,
    _as_array,
    _get_anomaly_state,
    _run_backward,
    _set_anomaly_enabled,
    is_anomaly_enabled,
    no_grad,
)

__all__ = [
    "Function",
    "GradcheckError",
    "grad",
    "numerical_grad",
    "gradcheck",
    "vjp",
    "jacobian",
    "hessian",
    "hvp",
    "detect_anomaly",
    "set_detect_anomaly",
    "is_anomaly_enabled",
]


class GradcheckError(AssertionError):
    """Gradiente analítico e numérico divergiram."""


def grad(
    outputs: Tensor,
    inputs: Union[Tensor, Sequence[Tensor]],
    grad_outputs: Optional[Union[Tensor, np.ndarray, float]] = None,
    allow_unused: bool = False,
) -> Tuple[Optional[np.ndarray], ...]:
    """Calcula d(outputs)/d(inputs) **sem** acumular em ``.grad``.

    Devolve uma tupla de arrays (um por entrada). Entradas que não influenciam
    a saída geram erro, ou ``None`` com ``allow_unused=True``.
    """
    ins: List[Tensor] = [inputs] if isinstance(inputs, Tensor) else list(inputs)
    for t in ins:
        if not t.requires_grad:
            raise ValueError("todas as entradas de grad() precisam de requires_grad=True")
    if not outputs.requires_grad:
        raise ValueError("outputs não depende de nenhuma entrada com requires_grad=True")
    if grad_outputs is None:
        if outputs.data.size != 1:
            raise RuntimeError("grad_outputs é obrigatório para saídas não escalares")
        g = np.ones_like(outputs.data)
    else:
        g = _as_array(grad_outputs, outputs.data.dtype)
        if g.shape != outputs.data.shape:
            if g.size != 1 or outputs.data.size != 1:
                raise ValueError(
                    f"grad_outputs com shape {g.shape} não bate com a saída {outputs.data.shape}"
                )
            g = g.reshape(outputs.data.shape)
    captured = _run_backward(outputs, g, accumulate=False, capture={id(t) for t in ins})
    result: List[Optional[np.ndarray]] = []
    for t in ins:
        value = captured.get(id(t))
        if value is None and not allow_unused:
            raise RuntimeError("uma das entradas não foi usada no grafo (use allow_unused=True)")
        result.append(None if value is None else value.copy())
    return tuple(result)


def numerical_grad(
    f: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """Gradiente de ``f`` (escalar) em ``x`` por diferenças centrais.

    ``x`` é perturbado **in-place** (e restaurado) elemento a elemento.
    """
    grad_arr = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=[["readwrite"]])
    while not it.finished:
        idx = it.multi_index
        old = x[idx]
        x[idx] = old + eps
        fp = f(x)
        x[idx] = old - eps
        fm = f(x)
        x[idx] = old
        grad_arr[idx] = (fp - fm) / (2 * eps)
        it.iternext()
    return grad_arr


def gradcheck(
    fn: Callable[..., Tensor],
    inputs: Sequence[Tensor],
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-3,
    seed: int = 0,
    raise_exception: bool = True,
) -> bool:
    """Confere o gradiente de ``fn(*inputs)`` contra diferenças centrais.

    A saída (qualquer shape) é reduzida a um escalar por uma projeção aleatória
    fixa ``L = sum(saída · R)``, o que testa o Jacobiano inteiro em uma direção
    genérica. Use entradas float64 para precisão suficiente.
    """
    inputs = list(inputs)
    targets = [t for t in inputs if isinstance(t, Tensor) and t.requires_grad]
    if not targets:
        raise ValueError("gradcheck precisa de ao menos uma entrada com requires_grad=True")
    if any(t.data.dtype != np.float64 for t in targets):
        warnings.warn("gradcheck com entradas não-float64 pode falhar por precisão", stacklevel=2)
    out = fn(*inputs)
    proj = np.random.default_rng(seed).standard_normal(out.shape)
    analytic = grad(out, targets, grad_outputs=proj, allow_unused=True)

    def scalar(_: np.ndarray) -> float:
        with no_grad():
            return float((fn(*inputs).data * proj).sum())

    for k, (t, a) in enumerate(zip(targets, analytic)):
        a = np.zeros_like(t.data) if a is None else a
        num = numerical_grad(scalar, t.data, eps)
        if not np.allclose(a, num, rtol=rtol, atol=atol):
            diff = float(np.max(np.abs(a - num)))
            msg = (
                f"gradcheck falhou na entrada {k} (shape={t.shape}): max|analítico - numérico|="
                f"{diff:.3e}\nanalítico=\n{a}\nnumérico=\n{num}"
            )
            if raise_exception:
                raise GradcheckError(msg)
            return False
    return True


# ------------------------------------------------------- derivadas de funções


def _fresh_leaf(x: Union[Tensor, np.ndarray]) -> Tensor:
    data = x.data if isinstance(x, Tensor) else np.asarray(x, dtype=np.float64)
    return Tensor(np.array(data, copy=True), requires_grad=True)


def vjp(
    fn: Callable[[Tensor], Tensor], x: Union[Tensor, np.ndarray], v: Union[np.ndarray, float]
) -> Tuple[np.ndarray, np.ndarray]:
    """Produto vetor-Jacobiano ``vᵀ·J``: devolve ``(fn(x), vᵀ J)`` com um único backward."""
    leaf = _fresh_leaf(x)
    out = fn(leaf)
    (g,) = grad(out, leaf, grad_outputs=v, allow_unused=True)
    return out.data.copy(), (np.zeros_like(leaf.data) if g is None else g)


def jacobian(fn: Callable[[Tensor], Tensor], x: Union[Tensor, np.ndarray]) -> np.ndarray:
    """Jacobiano exato ``J[saída..., entrada...] = ∂fn(x)[saída] / ∂x[entrada]``.

    Um backward por elemento da saída (sobre o mesmo grafo). ``x`` não é alterado.
    """
    leaf = _fresh_leaf(x)
    out = fn(leaf)
    jac = np.zeros(out.shape + leaf.shape, dtype=np.float64)
    if not out.requires_grad:
        return jac
    for idx in np.ndindex(*out.shape):
        seed = np.zeros(out.shape, dtype=out.data.dtype)
        seed[idx] = 1.0
        (g,) = grad(out, leaf, grad_outputs=seed, allow_unused=True)
        if g is not None:
            jac[idx] = g
    return jac


def hessian(
    fn: Callable[[Tensor], Tensor], x: Union[Tensor, np.ndarray], eps: float = 1e-5
) -> np.ndarray:
    """Hessiana de uma função escalar.

    O MiniTorch não tem autograd de ordem superior (o backward é NumPy puro), então
    a Hessiana é **híbrida**: diferenças centrais do gradiente analítico, depois
    simetrizada. Precisão típica ~1e-8 em float64.
    """
    base = _fresh_leaf(x).data
    n = base.size

    def gradient(point: np.ndarray) -> np.ndarray:
        leaf = Tensor(point.reshape(base.shape), requires_grad=True)
        out = fn(leaf)
        if out.data.size != 1:
            raise ValueError("hessian exige uma função escalar")
        (g,) = grad(out, leaf, allow_unused=True)
        return np.zeros(n) if g is None else g.reshape(-1)

    flat = base.reshape(-1).astype(np.float64)
    hess = np.zeros((n, n))
    for i in range(n):
        step = np.zeros(n)
        step[i] = eps
        hess[i] = (gradient(flat + step) - gradient(flat - step)) / (2 * eps)
    hess = 0.5 * (hess + hess.T)
    return hess.reshape(base.shape + base.shape)


def hvp(
    fn: Callable[[Tensor], Tensor],
    x: Union[Tensor, np.ndarray],
    v: Union[Tensor, np.ndarray],
    eps: float = 1e-5,
) -> np.ndarray:
    """Produto Hessiana-vetor ``H(x)·v`` sem montar a Hessiana.

    Usa diferenças centrais do gradiente analítico **na direção** ``v``:
    ``(∇f(x + εv) - ∇f(x - εv)) / 2ε`` — custo de dois backward, qualquer que
    seja o tamanho de ``x`` (a Hessiana completa custaria 2n).
    """
    base = _fresh_leaf(x).data.astype(np.float64)
    direction = np.asarray(v.data if isinstance(v, Tensor) else v, dtype=np.float64)
    if direction.shape != base.shape:
        raise ValueError(f"v deve ter o shape de x {base.shape}; recebeu {direction.shape}")
    scale = float(np.linalg.norm(direction))
    if scale == 0.0:
        return np.zeros_like(base)
    unit = direction / scale

    def gradient(point: np.ndarray) -> np.ndarray:
        leaf = Tensor(point, requires_grad=True)
        out = fn(leaf)
        if out.data.size != 1:
            raise ValueError("hvp exige uma função escalar")
        (g,) = grad(out, leaf, allow_unused=True)
        return np.zeros_like(point) if g is None else g

    return scale * (gradient(base + eps * unit) - gradient(base - eps * unit)) / (2 * eps)


class set_detect_anomaly:
    """Liga/desliga a detecção de anomalias (contexto ou chamada direta).

    Com ela ligada, cada nó da fita guarda a pilha de chamadas do forward e o
    backward verifica se algum gradiente virou NaN/Inf; nesse caso levanta
    ``RuntimeError`` indicando **qual operação** falhou e **onde** ela foi criada.
    ``check_forward=True`` também verifica as saídas do forward.
    Tem custo (captura de pilha por operação): use só para depurar.
    """

    def __init__(self, mode: bool = True, check_forward: bool = False) -> None:
        self._prev = _get_anomaly_state()
        _set_anomaly_enabled(mode, check_forward)

    def __enter__(self) -> set_detect_anomaly:
        return self

    def __exit__(self, *exc: object) -> bool:
        _set_anomaly_enabled(*self._prev)
        return False


def detect_anomaly(check_forward: bool = False) -> set_detect_anomaly:
    """Contexto de depuração: ``with detect_anomaly(): loss.backward()``."""
    return set_detect_anomaly(True, check_forward)
