"""L-BFGS: quase-Newton com memória limitada (Nocedal, 1980; Liu & Nocedal, 1989).

Aproxima a inversa da Hessiana com os últimos ``history_size`` pares
``(s, y) = (Δθ, Δ∇f)`` pela recursão de dois laços, sem nunca montar uma matriz
n × n. Precisa reavaliar a função várias vezes por passo, então ``step`` recebe
uma ``closure`` que zera os gradientes, calcula a perda, chama ``backward`` e
devolve a perda::

    opt = LBFGS(model.parameters(), line_search_fn="armijo")

    def closure():
        opt.zero_grad()
        loss = criterio(model(x), y)
        loss.backward()
        return loss

    for _ in range(10):
        opt.step(closure)

Ideal para problemas determinísticos e pequenos/médios (lote inteiro). Com
``line_search_fn="armijo"`` o passo é escolhido por backtracking com a condição
de decréscimo suficiente de Armijo, o que torna o método robusto sem ajuste de lr.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np

from minitorch.optim.optimizer import Optimizer, ParamsLike
from minitorch.tensor import Tensor

__all__ = ["LBFGS"]

Closure = Callable[[], Any]


def _as_float(loss: Any) -> float:
    return float(loss.item()) if isinstance(loss, Tensor) else float(loss)


class LBFGS(Optimizer):
    """L-BFGS (um único grupo de parâmetros).

    Args:
        lr: escala do passo (com busca de Armijo, passo inicial testado).
        max_iter: iterações internas por ``step``.
        max_eval: avaliações máximas da closure por ``step`` (padrão 1.25·max_iter).
        tolerance_grad: para se ``max|∇f| ≤ tolerance_grad``.
        tolerance_change: para se a mudança de perda/parâmetros ficar abaixo disso.
        history_size: número de pares (s, y) guardados.
        line_search_fn: ``None`` (passo fixo ``lr``) ou ``"armijo"``.
    """

    def __init__(
        self,
        params: ParamsLike,
        lr: float = 1.0,
        max_iter: int = 20,
        max_eval: Optional[int] = None,
        tolerance_grad: float = 1e-7,
        tolerance_change: float = 1e-9,
        history_size: int = 10,
        line_search_fn: Optional[str] = None,
    ) -> None:
        if line_search_fn not in (None, "armijo"):
            raise ValueError("line_search_fn deve ser None ou 'armijo'")
        defaults = dict(
            lr=lr,
            max_iter=max_iter,
            max_eval=max_eval if max_eval is not None else max_iter * 5 // 4,
            tolerance_grad=tolerance_grad,
            tolerance_change=tolerance_change,
            history_size=history_size,
            line_search_fn=line_search_fn or "",
        )
        super().__init__(params, defaults)
        if len(self.param_groups) != 1:
            raise ValueError("LBFGS não suporta mais de um grupo de parâmetros")
        self._lbfgs: Dict[str, Any] = {"func_evals": 0, "n_iter": 0}

    def _validate(self, group: Dict[str, Any]) -> None:
        super()._validate(group)
        for key in ("max_iter", "max_eval", "history_size"):
            value = group[key]
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{key} deve ser um inteiro >= 1")
        for key in ("tolerance_grad", "tolerance_change"):
            value = group[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float, np.number))
                or not np.isfinite(float(value))
                or value < 0
            ):
                raise ValueError(f"{key} deve ser finito e >= 0")
        if group["line_search_fn"] not in ("", "armijo"):
            raise ValueError("line_search_fn deve ser None ou 'armijo'")

    # ------------------------------------------------------------ vetores planos
    def _flat_grad(self) -> np.ndarray:
        return np.concatenate(
            [
                (p.grad if p.grad is not None else np.zeros_like(p.data)).reshape(-1)
                for p in self.params
            ]
        ).astype(np.float64)

    def _flat_params(self) -> np.ndarray:
        return np.concatenate([p.data.reshape(-1) for p in self.params]).astype(np.float64)

    def _set_params(self, flat: np.ndarray) -> None:
        offset = 0
        for p in self.params:
            n = p.data.size
            p.data = flat[offset : offset + n].reshape(p.data.shape).astype(p.data.dtype)
            offset += n

    def _evaluate(self, closure: Closure) -> float:
        self._lbfgs["func_evals"] += 1
        return _as_float(closure())

    # ------------------------------------------------------------------- passo
    def step(self, closure: Optional[Closure] = None) -> float:  # type: ignore[override]
        if closure is None:
            raise ValueError("LBFGS.step exige uma closure que recalcula a perda")
        group = self.param_groups[0]
        lr, max_iter, max_eval = group["lr"], group["max_iter"], group["max_eval"]
        tol_grad, tol_change = group["tolerance_grad"], group["tolerance_change"]
        history = group["history_size"]
        st = self._lbfgs

        orig_loss = loss = self._evaluate(closure)
        evals = 1
        g = self._flat_grad()
        if np.abs(g).max() <= tol_grad:
            return orig_loss

        d: Optional[np.ndarray] = st.get("d")
        t: float = st.get("t", lr)
        old_dirs: List[np.ndarray] = st.setdefault("old_dirs", [])
        old_stps: List[np.ndarray] = st.setdefault("old_stps", [])
        ro: List[float] = st.setdefault("ro", [])
        h_diag: float = st.get("H_diag", 1.0)
        prev_g: Optional[np.ndarray] = st.get("prev_flat_grad")

        n_iter = 0
        while n_iter < max_iter:
            n_iter += 1
            st["n_iter"] += 1
            if st["n_iter"] == 1 or d is None or prev_g is None:
                d = -g
                old_dirs.clear()
                old_stps.clear()
                ro.clear()
                h_diag = 1.0
            else:
                y = g - prev_g
                s = d * t
                ys = float(y @ s)
                if ys > 1e-10:  # curvatura positiva: atualiza a memória
                    if len(old_dirs) == history:
                        old_dirs.pop(0)
                        old_stps.pop(0)
                        ro.pop(0)
                    old_dirs.append(y)
                    old_stps.append(s)
                    ro.append(1.0 / ys)
                    h_diag = ys / float(y @ y)
                # recursão de dois laços: d = -H·g
                q = -g.copy()
                alphas = [0.0] * len(old_dirs)
                for i in range(len(old_dirs) - 1, -1, -1):
                    alphas[i] = ro[i] * float(old_stps[i] @ q)
                    q -= alphas[i] * old_dirs[i]
                r = q * h_diag
                for i in range(len(old_dirs)):
                    beta = ro[i] * float(old_dirs[i] @ r)
                    r += old_stps[i] * (alphas[i] - beta)
                d = r
            prev_g = g.copy()
            prev_loss = loss

            t = min(1.0, 1.0 / np.abs(g).sum()) * lr if st["n_iter"] == 1 else lr
            gtd = float(g @ d)
            if gtd > -tol_change:  # não é direção de descida
                break

            if group["line_search_fn"]:
                x0 = self._flat_params()
                accepted = False
                remaining = max(1, max_eval - evals)
                for attempt in range(min(30, remaining)):  # backtracking de Armijo (c₁ = 1e-4)
                    if attempt:
                        t *= 0.5
                    self._set_params(x0 + t * d)
                    try:
                        loss = self._evaluate(closure)
                    except Exception:
                        # Uma closure que falha no ponto de tentativa não pode deixar
                        # os parâmetros parcialmente atualizados.
                        self._set_params(x0)
                        raise
                    evals += 1
                    if np.isfinite(loss) and loss <= prev_loss + 1e-4 * t * gtd:
                        accepted = True
                        break
                if not accepted:
                    # Nenhum passo satisfaz Armijo: mantém o ponto original e
                    # interrompe sem deixar o último candidato rejeitado aplicado.
                    self._set_params(x0)
                    loss = prev_loss
                    g = prev_g.copy()
                    break
                g = self._flat_grad()
            else:
                self._set_params(self._flat_params() + t * d)
                if n_iter != max_iter:
                    loss = self._evaluate(closure)
                    evals += 1
                    g = self._flat_grad()

            if n_iter == max_iter or evals >= max_eval:
                break
            if np.abs(g).max() <= tol_grad:
                break
            if np.abs(d * t).max() <= tol_change or abs(loss - prev_loss) < tol_change:
                break

        st.update(d=d, t=t, H_diag=h_diag, prev_flat_grad=prev_g)
        return orig_loss

    @property
    def func_evals(self) -> int:
        """Total de avaliações da closure desde a criação."""
        return int(self._lbfgs["func_evals"])
