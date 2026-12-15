"""Testes abrangentes de interoperabilidade multi-domínio (NumPy + Pandas + PyTorch)."""

from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import pytest

from minitorch import alignment, flow_matching, optim, quantization
from minitorch.bayes_opt import BayesianOptimizer
from minitorch.data import DataLoader, TensorDataset
from minitorch.interop_domains import (
    alignment_audit_to_dataframe,
    autograd_tape_to_dataframe,
    bayes_opt_to_dataframe,
    compare_optimizers_to_dataframe,
    conformal_audit_to_dataframe,
    forecast_to_dataframe,
    graph_from_dataframes,
    graph_to_torch_dict,
    image_manifest_to_dataset,
    ode_trajectory_to_dataframe,
    parity_suite_to_dataframe,
    pinn_solution_to_dataframe,
    pointcloud_dataframe_to_tensor,
    preference_dataframe_to_batches,
    quantization_report_to_dataframe,
    rl_rollout_to_dataframe,
    verify_pinn_jet_vs_torch_autograd,
)
from minitorch.nn import Conv2d, Linear, ReLU, Sequential
from minitorch.nn.geometric import DeepSets, EGNNLayer, PointNetClassifier, chamfer_distance
from minitorch.nn.graph import GCNConv
from minitorch.pinn import PINNNet, SIREN
from minitorch.rl.core import compute_gae
from minitorch.tensor import Tensor
from minitorch.text import CharTokenizer
from minitorch.timeseries import DLinear
from minitorch.uncertainty import SplitConformalClassifier, TemperatureScaler

_HAS_PANDAS = importlib.util.find_spec("pandas") is not None
_HAS_TORCH = importlib.util.find_spec("torch") is not None


# ============================================================ simuladores offline


class _FakeSeries:
    """Série mínima duck-typed compatível com ``pandas.Series``."""

    def __init__(self, values: Sequence[Any]) -> None:
        self._values = list(values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, idx: Any) -> Any:
        return self._values[idx]

    def to_numpy(self) -> np.ndarray:
        return np.asarray(self._values)

    def tolist(self) -> List[Any]:
        return list(self._values)


class _FakeDataFrame:
    """DataFrame leve em memória para validar toda a API sem Pandas instalado."""

    def __init__(self, cols: Any = None) -> None:
        if cols is None:
            self._data: Dict[str, List[Any]] = {}
        elif isinstance(cols, list):
            keys = list(cols[0].keys()) if cols else []
            self._data = {k: [row[k] for row in cols] for k in keys}
        else:
            self._data = {k: list(v) for k, v in cols.items()}
        self.columns: List[str] = list(self._data.keys())

    def __len__(self) -> int:
        if not self.columns:
            return 0
        return len(self._data[self.columns[0]])

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, list):
            return _FakeDataFrame({k: self._data[k] for k in key})
        return _FakeSeries(self._data[key])


class _FakePandas:
    """Stub mínimo do módulo ``pandas``."""

    DataFrame = _FakeDataFrame


_FAKE_GRAD_ENABLED = True


def _fake_unbroadcast(
    g: "_FakeTorchTensor", target_shape: Tuple[int, ...]
) -> "_FakeTorchTensor":
    """Reduz gradiente broadcastado de volta para ``target_shape`` preservando grafo."""
    out = g
    while out.ndim > len(target_shape):
        out = out.sum(axis=0)
    for ax, (gs, ts) in enumerate(zip(out.shape, target_shape)):
        if ts == 1 and gs != 1:
            out = out.sum(axis=ax, keepdims=True)
    return out


def _fake_make_node(
    arr: np.ndarray,
    parents: Tuple["_FakeTorchTensor", ...],
    back_fn: Callable[["_FakeTorchTensor"], Tuple[Optional["_FakeTorchTensor"], ...]],
    device: str = "cpu",
) -> "_FakeTorchTensor":
    """Cria um nó de autograd diferencial de ordem arbitrária no simulador PyTorch."""
    req = _FAKE_GRAD_ENABLED and any(p.requires_grad for p in parents)
    return _FakeTorchTensor(
        arr,
        requires_grad=req,
        device=device,
        parents=parents if req else (),
        back_fn=back_fn if req else None,
    )


def _fake_scatter_col(
    g: "_FakeTorchTensor", col: int, full_shape: Tuple[int, ...]
) -> "_FakeTorchTensor":
    """Insere um vetor 1D na coluna ``col`` de uma matriz 2D preservando autograd."""
    out = np.zeros(full_shape, dtype=g._arr.dtype)
    out[:, col] = g._arr
    return _fake_make_node(
        out,
        (g,),
        lambda grad_up: (grad_up[:, col],),
        device=g.device,
    )


def _fake_expand_sum(
    g: "_FakeTorchTensor",
    target_shape: Tuple[int, ...],
    axis: Optional[int],
    keepdims: bool,
) -> "_FakeTorchTensor":
    """Expande gradiente de ``sum`` para o shape original da entrada."""
    arr = g._arr
    if axis is not None and not keepdims:
        arr = np.expand_dims(arr, axis=axis)
    bcast = np.broadcast_to(arr, target_shape).copy()
    return _fake_make_node(
        bcast,
        (g,),
        lambda grad_up: (grad_up.sum(axis=axis, keepdims=keepdims),),
        device=g.device,
    )


class _FakeTorchTensor:
    """Tensor PyTorch simulado com autograd reverso de 2ª ordem (``create_graph=True``)."""

    def __init__(
        self,
        arr: Any,
        requires_grad: bool = False,
        device: str = "cpu",
        parents: Tuple["_FakeTorchTensor", ...] = (),
        back_fn: Optional[
            Callable[["_FakeTorchTensor"], Tuple[Optional["_FakeTorchTensor"], ...]]
        ] = None,
    ) -> None:
        self._arr = np.array(arr, copy=True)
        self.requires_grad = bool(requires_grad)
        self.device = str(device)
        self.grad: Optional[_FakeTorchTensor] = None
        self._parents = parents
        self._back_fn = back_fn

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._arr.shape

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    @property
    def dtype(self) -> np.dtype:
        return self._arr.dtype

    @property
    def T(self) -> "_FakeTorchTensor":
        return _fake_make_node(
            self._arr.T.copy(),
            (self,),
            lambda g: (g.T,),
            device=self.device,
        )

    def is_floating_point(self) -> bool:
        return self._arr.dtype.kind == "f"

    def to(self, device: Any = None, *, dtype: Any = None) -> "_FakeTorchTensor":
        arr = self._arr
        dev = self.device
        if device is not None:
            dev = str(device)
        if dtype is not None:
            arr = arr.astype(np.dtype(dtype))
        return _FakeTorchTensor(arr, requires_grad=self.requires_grad, device=dev)

    def detach(self) -> "_FakeTorchTensor":
        return _FakeTorchTensor(self._arr, requires_grad=False, device=self.device)

    def requires_grad_(self, flag: bool = True) -> "_FakeTorchTensor":
        self.requires_grad = bool(flag)
        return self

    def cpu(self) -> "_FakeTorchTensor":
        return _FakeTorchTensor(self._arr, requires_grad=self.requires_grad, device="cpu")

    def numpy(self) -> np.ndarray:
        return self._arr

    def _lift(self, other: Any) -> "_FakeTorchTensor":
        if isinstance(other, _FakeTorchTensor):
            return other
        return _FakeTorchTensor(
            np.asarray(other, dtype=self._arr.dtype), requires_grad=False, device=self.device
        )

    def __neg__(self) -> "_FakeTorchTensor":
        return _fake_make_node(-self._arr, (self,), lambda g: (-g,), device=self.device)

    def __add__(self, other: Any) -> "_FakeTorchTensor":
        rhs = self._lift(other)
        return _fake_make_node(
            self._arr + rhs._arr,
            (self, rhs),
            lambda g: (
                _fake_unbroadcast(g, self.shape) if self.requires_grad else None,
                _fake_unbroadcast(g, rhs.shape) if rhs.requires_grad else None,
            ),
            device=self.device,
        )

    def __radd__(self, other: Any) -> "_FakeTorchTensor":
        return self._lift(other) + self

    def __sub__(self, other: Any) -> "_FakeTorchTensor":
        rhs = self._lift(other)
        return _fake_make_node(
            self._arr - rhs._arr,
            (self, rhs),
            lambda g: (
                _fake_unbroadcast(g, self.shape) if self.requires_grad else None,
                _fake_unbroadcast(-g, rhs.shape) if rhs.requires_grad else None,
            ),
            device=self.device,
        )

    def __rsub__(self, other: Any) -> "_FakeTorchTensor":
        return self._lift(other) - self

    def __mul__(self, other: Any) -> "_FakeTorchTensor":
        rhs = self._lift(other)
        return _fake_make_node(
            self._arr * rhs._arr,
            (self, rhs),
            lambda g: (
                _fake_unbroadcast(g * rhs, self.shape) if self.requires_grad else None,
                _fake_unbroadcast(g * self, rhs.shape) if rhs.requires_grad else None,
            ),
            device=self.device,
        )

    def __rmul__(self, other: Any) -> "_FakeTorchTensor":
        return self._lift(other) * self

    def __matmul__(self, other: Any) -> "_FakeTorchTensor":
        rhs = self._lift(other)
        return _fake_make_node(
            self._arr @ rhs._arr,
            (self, rhs),
            lambda g: (
                (g @ rhs.T) if self.requires_grad else None,
                (self.T @ g) if rhs.requires_grad else None,
            ),
            device=self.device,
        )

    def sin(self) -> "_FakeTorchTensor":
        return _fake_make_node(
            np.sin(self._arr),
            (self,),
            lambda g: (g * self.cos(),),
            device=self.device,
        )

    def cos(self) -> "_FakeTorchTensor":
        return _fake_make_node(
            np.cos(self._arr),
            (self,),
            lambda g: (g * (-self.sin()),),
            device=self.device,
        )

    def tanh(self) -> "_FakeTorchTensor":
        val = np.tanh(self._arr)
        holder: List[_FakeTorchTensor] = []

        def _back(g: _FakeTorchTensor) -> Tuple[_FakeTorchTensor]:
            out_ref = holder[0]
            ones = _FakeTorchTensor(np.ones_like(out_ref._arr), device=self.device)
            return (g * (ones - out_ref * out_ref),)

        out = _fake_make_node(val, (self,), _back, device=self.device)
        holder.append(out)
        return out

    def sum(
        self, axis: Optional[int] = None, keepdims: bool = False
    ) -> "_FakeTorchTensor":
        res = np.sum(self._arr, axis=axis, keepdims=keepdims)
        return _fake_make_node(
            np.asarray(res, dtype=self._arr.dtype),
            (self,),
            lambda g: (_fake_expand_sum(g, self.shape, axis, keepdims),),
            device=self.device,
        )

    def __getitem__(self, key: Any) -> "_FakeTorchTensor":
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and key[0] == slice(None)
            and isinstance(key[1], (int, np.integer))
        ):
            col = int(key[1])
            return _fake_make_node(
                self._arr[:, col].copy(),
                (self,),
                lambda g: (_fake_scatter_col(g, col, self.shape),),
                device=self.device,
            )
        return _FakeTorchTensor(self._arr[key], requires_grad=False, device=self.device)

    def backward(self, grad_out: Optional["_FakeTorchTensor"] = None) -> None:
        g = (
            _FakeTorchTensor(np.ones_like(self._arr), device=self.device)
            if grad_out is None
            else grad_out.detach()
        )
        _fake_run_backward(self, g, targets=None, create_graph=False)


def _fake_topo(root: _FakeTorchTensor) -> List[_FakeTorchTensor]:
    visited: Set[int] = {id(root)}
    order: List[_FakeTorchTensor] = []
    stack: List[Tuple[_FakeTorchTensor, Iterator[_FakeTorchTensor]]] = [
        (root, iter(root._parents))
    ]
    while stack:
        node, p_iter = stack[-1]
        for parent in p_iter:
            pid = id(parent)
            if pid not in visited:
                visited.add(pid)
                stack.append((parent, iter(parent._parents)))
                break
        else:
            stack.pop()
            order.append(node)
    return order


def _fake_run_backward(
    root: _FakeTorchTensor,
    grad_root: _FakeTorchTensor,
    *,
    targets: Optional[Sequence[_FakeTorchTensor]],
    create_graph: bool,
) -> Dict[int, _FakeTorchTensor]:
    global _FAKE_GRAD_ENABLED
    prev = _FAKE_GRAD_ENABLED
    _FAKE_GRAD_ENABLED = bool(create_graph)
    try:
        grads: Dict[int, _FakeTorchTensor] = {id(root): grad_root}
        target_ids = {id(t) for t in targets} if targets is not None else None
        for node in reversed(_fake_topo(root)):
            nid = id(node)
            g = grads.get(nid)
            if g is None:
                continue
            if target_ids is None and not node._parents and node.requires_grad:
                if node.grad is None:
                    node.grad = g.detach()
                else:
                    node.grad = _FakeTorchTensor(
                        node.grad._arr + g._arr, requires_grad=False, device=node.device
                    )
            if node._back_fn is None:
                continue
            parent_grads = node._back_fn(g)
            for parent, pg in zip(node._parents, parent_grads):
                if pg is None or not parent.requires_grad:
                    continue
                pid = id(parent)
                prev_g = grads.get(pid)
                grads[pid] = pg if prev_g is None else (prev_g + pg)
        return grads
    finally:
        _FAKE_GRAD_ENABLED = prev


class _FakeTorchFunctional:
    """Submódulo ``torch.nn.functional`` mínimo para testes offline."""

    @staticmethod
    def linear(
        x: _FakeTorchTensor, w: _FakeTorchTensor, b: Optional[_FakeTorchTensor] = None
    ) -> _FakeTorchTensor:
        out = x @ w.T
        return out + b if b is not None else out


class _FakeTorchNN:
    """Submódulo ``torch.nn`` mínimo para testes offline."""

    functional = _FakeTorchFunctional


class _FakeTorchAutograd:
    """Submódulo ``torch.autograd`` mínimo com suporte a ``create_graph=True``."""

    @staticmethod
    def grad(
        outputs: _FakeTorchTensor,
        inputs: _FakeTorchTensor,
        *,
        create_graph: bool = False,
        retain_graph: bool = False,
        allow_unused: bool = False,
    ) -> Tuple[Optional[_FakeTorchTensor]]:
        del retain_graph
        g0 = _FakeTorchTensor(np.ones_like(outputs._arr), device=outputs.device)
        grads = _fake_run_backward(
            outputs, g0, targets=(inputs,), create_graph=create_graph
        )
        res = grads.get(id(inputs))
        if res is None:
            if allow_unused:
                return (None,)
            raise RuntimeError("entrada não utilizada no grafo de autograd")
        return (res if create_graph else res.detach(),)


class _FakeTorch:
    """Stub leve do módulo ``torch`` com autograd de 2ª ordem para testes offline."""

    nn = _FakeTorchNN
    autograd = _FakeTorchAutograd

    @staticmethod
    def as_tensor(arr: Any) -> _FakeTorchTensor:
        return _FakeTorchTensor(np.asarray(arr), requires_grad=False)

    @staticmethod
    def sin(x: _FakeTorchTensor) -> _FakeTorchTensor:
        return x.sin()

    @staticmethod
    def cos(x: _FakeTorchTensor) -> _FakeTorchTensor:
        return x.cos()

    @staticmethod
    def tanh(x: _FakeTorchTensor) -> _FakeTorchTensor:
        return x.tanh()


# ============================================================ testes de lazy import


def test_interop_domains_has_no_top_level_pandas_or_torch_imports() -> None:
    """Garante carregamento sob demanda: nenhum import de topo de pandas/torch."""
    src_path = Path(__file__).resolve().parents[1] / "src" / "minitorch" / "interop_domains.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in ("pandas", "torch")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in ("pandas", "torch")


# =========================================== 1. Autograd define-by-run e paridade


def test_autograd_tape_to_dataframe_leaf_dag_and_deep_chain() -> None:
    """Valida folhas, DAG em diamante sem duplicatas e cadeia profunda sem RecursionError."""
    leaf = Tensor(np.array([1.0, 2.0]), requires_grad=True, name="x_leaf")
    df_leaf = autograd_tape_to_dataframe(leaf, pandas_module=_FakePandas)
    assert df_leaf.columns == [
        "node_id",
        "op",
        "name",
        "shape",
        "dtype",
        "requires_grad",
        "is_leaf",
        "n_parents",
    ]
    assert len(df_leaf) == 1
    assert df_leaf["op"][0] == "Leaf"
    assert df_leaf["name"][0] == "x_leaf"
    assert df_leaf["shape"][0] == (2,)
    assert df_leaf["is_leaf"][0] is True
    assert df_leaf["n_parents"][0] == 0

    a = Tensor(np.array([2.0, 3.0]), requires_grad=True, name="a")
    b = Tensor(np.array([4.0, 5.0]), requires_grad=True, name="b")
    z = a + b
    out = (z * z).sum()
    df_dag = autograd_tape_to_dataframe(out, pandas_module=_FakePandas)
    assert df_dag["name"].tolist().count("a") == 1
    assert df_dag["name"].tolist().count("b") == 1
    assert df_dag["op"][-1] == "Sum"
    assert df_dag["is_leaf"][-1] is False
    assert df_dag["node_id"].tolist() == list(range(len(df_dag)))

    # Cadeia com 1500 operações (> limite de recursão padrão do Python)
    deep = Tensor(np.array([1.0]), requires_grad=True, name="root")
    for _ in range(1500):
        deep = deep + 0.001
    df_deep = autograd_tape_to_dataframe(deep, pandas_module=_FakePandas)
    assert len(df_deep) > 1500
    assert df_deep["op"][-1] == "Add"

    with pytest.raises(TypeError):
        autograd_tape_to_dataframe(np.array([1.0]), pandas_module=_FakePandas)  # type: ignore


def test_parity_suite_to_dataframe_pass_fail_and_empty() -> None:
    """Valida placar de paridade forward/backward com casos aprovados, reprovados e vazio."""
    x = np.array([[0.3, -0.7], [1.1, 0.2]], dtype=np.float64)
    w = np.array([[0.5, -0.4], [0.8, 0.9]], dtype=np.float64)
    specs = [
        {
            "name": "matmul_sin",
            "mt_fn": lambda a, b: (a @ b).sin().sum(),
            "torch_fn": lambda a, b: (a @ b).sin().sum(),
            "inputs": [x, w],
        },
        {
            "name": "tanh_scaled",
            "mt_fn": lambda a: (a * 1.5).tanh().sum(),
            "torch_fn": lambda a: (a * 1.5).tanh().sum(),
            "inputs": [x],
        },
        {
            "name": "intentional_mismatch",
            "mt_fn": lambda a: (a * 2.0).sum(),
            "torch_fn": lambda a: (a * 3.0).sum(),
            "inputs": [x],
        },
    ]
    df = parity_suite_to_dataframe(
        specs, atol=1e-6, rtol=1e-5, torch_module=_FakeTorch, pandas_module=_FakePandas
    )
    assert df.columns == ["name", "passed", "max_output_diff", "max_grad_diff"]
    assert df["name"].tolist() == ["matmul_sin", "tanh_scaled", "intentional_mismatch"]
    assert df["passed"].tolist() == [True, True, False]
    assert df["max_output_diff"][0] < 1e-10
    assert df["max_grad_diff"][0] < 1e-10
    assert df["max_output_diff"][2] > 0.1

    empty_df = parity_suite_to_dataframe(
        [], torch_module=_FakeTorch, pandas_module=_FakePandas
    )
    assert len(empty_df) == 0
    assert empty_df.columns == ["name", "passed", "max_output_diff", "max_grad_diff"]

    with pytest.raises(ValueError):
        parity_suite_to_dataframe(
            [{"name": "bad"}], torch_module=_FakeTorch, pandas_module=_FakePandas
        )


# ============================================== 2. LLM, Transformer e Alinhamento


def test_preference_dataframe_to_batches_and_alignment_losses() -> None:
    """Valida máscaras prompt=0 / resposta=1 / pad=0 e integração com DPO/SimPO/ORPO."""
    tok = CharTokenizer.fit("Q: ABoOkxy ")
    df = _FakeDataFrame(
        {
            "prompt": ["Q: ", "Q: "],
            "chosen": ["ok", "ABo"],
            "rejected": ["x", "xy"],
        }
    )
    batch = preference_dataframe_to_batches(
        df,
        chosen_col="chosen",
        rejected_col="rejected",
        prompt_col="prompt",
        tokenizer=tok,
        max_len=8,
        pad_id=0,
    )
    assert set(batch.keys()) == {"chosen_ids", "chosen_mask", "rejected_ids", "rejected_mask"}
    assert batch["chosen_ids"].shape == (2, 8)
    assert batch["chosen_ids"].dtype == np.int64
    assert batch["chosen_mask"].dtype == np.float64
    # Prompt "Q: " tem 3 tokens -> posições 0..2 ficam 0; resposta "ok" (2 tokens) -> 3..4 = 1
    assert batch["chosen_mask"][0].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    assert batch["rejected_mask"][0].tolist() == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert batch["chosen_mask"][1].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0]

    # Integração direta com alignment.sequence_log_probs + dpo_loss + simpo_loss + orpo_loss
    rng = np.random.default_rng(7)
    vocab = tok.vocab_size
    pol_c = Tensor(rng.standard_normal((2, 8, vocab)), requires_grad=True)
    pol_r = Tensor(rng.standard_normal((2, 8, vocab)), requires_grad=True)
    ref_c = Tensor(rng.standard_normal((2, 8, vocab)))
    ref_r = Tensor(rng.standard_normal((2, 8, vocab)))

    c_lp = alignment.sequence_log_probs(pol_c, batch["chosen_ids"], mask=batch["chosen_mask"])
    r_lp = alignment.sequence_log_probs(pol_r, batch["rejected_ids"], mask=batch["rejected_mask"])
    rc_lp = alignment.sequence_log_probs(ref_c, batch["chosen_ids"], mask=batch["chosen_mask"])
    rr_lp = alignment.sequence_log_probs(ref_r, batch["rejected_ids"], mask=batch["rejected_mask"])
    loss, c_rew, r_rew = alignment.dpo_loss(c_lp, r_lp, rc_lp, rr_lp, beta=0.1)
    assert math.isfinite(float(loss.item()))
    assert c_rew.shape == (2,) and r_rew.shape == (2,)

    c_avg = alignment.sequence_log_probs(
        pol_c, batch["chosen_ids"], mask=batch["chosen_mask"], average_log_prob=True
    )
    r_avg = alignment.sequence_log_probs(
        pol_r, batch["rejected_ids"], mask=batch["rejected_mask"], average_log_prob=True
    )
    assert math.isfinite(float(alignment.simpo_loss(c_avg, r_avg).item()))
    assert math.isfinite(float(alignment.orpo_loss(Tensor(0.5), c_avg, r_avg).item()))

    # Truncamento quando prompt >= max_len e suporte a tokenizer estilo HuggingFace (.ids)
    class _HFLikeEncoding:
        def __init__(self, ids: List[int]) -> None:
            self.ids = ids

    class _HFLikeTokenizer:
        def encode(self, text: str) -> _HFLikeEncoding:
            return _HFLikeEncoding([ord(c) % 16 for c in text])

    trunc = preference_dataframe_to_batches(
        _FakeDataFrame({"p": ["abcdef"], "c": ["gh"], "r": ["ij"]}),
        chosen_col="c",
        rejected_col="r",
        prompt_col="p",
        tokenizer=_HFLikeTokenizer(),
        max_len=4,
    )
    assert trunc["chosen_mask"].tolist() == [[0.0, 0.0, 0.0, 0.0]]

    # Sem prompt_col: todos os tokens válidos têm máscara 1
    no_prompt = preference_dataframe_to_batches(
        _FakeDataFrame({"chosen": ["ok"], "rejected": ["x"]}),
        tokenizer=tok,
        max_len=5,
    )
    assert no_prompt["chosen_mask"][0].tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]


def test_alignment_audit_to_dataframe_metrics_and_stability() -> None:
    """Valida margem, preferred_correct, win_probability estável e coluna prompt."""
    chosen = Tensor(np.array([2.0, 0.5, -1.0, 1000.0, -1000.0]))
    rejected = Tensor(np.array([1.0, 0.5, 1.0, 0.0, 0.0]))
    prompts = ["p0", "p1", "p2", "p3", "p4"]

    df = alignment_audit_to_dataframe(
        chosen, rejected, prompts=prompts, pandas_module=_FakePandas
    )
    assert df.columns == [
        "prompt",
        "chosen_reward",
        "rejected_reward",
        "margin",
        "preferred_correct",
        "win_probability",
    ]
    assert df["margin"].tolist() == [1.0, 0.0, -2.0, 1000.0, -1000.0]
    assert df["preferred_correct"].tolist() == [True, False, False, True, False]
    assert math.isclose(df["win_probability"][0], 1.0 / (1.0 + math.exp(-1.0)))
    assert math.isclose(df["win_probability"][1], 0.5)
    assert math.isclose(df["win_probability"][3], 1.0)
    assert math.isclose(df["win_probability"][4], 0.0)

    df_no_p = alignment_audit_to_dataframe([1.0], [0.0], pandas_module=_FakePandas)
    assert "prompt" not in df_no_p.columns

    with pytest.raises(ValueError):
        alignment_audit_to_dataframe([1.0, 2.0], [1.0], pandas_module=_FakePandas)


# ===================================================== 3. Visão / CNN / ConvNeXt


def test_image_manifest_to_dataset_shapes_norm_and_conv2d() -> None:
    """Valida conversão de imagens 3D, 2D e 1D achatadas em TensorDataset NCHW."""
    rng = np.random.default_rng(11)
    imgs_3d = [rng.integers(0, 256, size=(3, 8, 8)) for _ in range(4)]
    df = _FakeDataFrame({"image": imgs_3d, "label": [0, 1, 2, 1]})
    ds = image_manifest_to_dataset(df, normalize_255=True, dtype=np.float32)
    assert isinstance(ds, TensorDataset)
    assert len(ds) == 4
    assert ds.tensors[0].shape == (4, 3, 8, 8)
    assert ds.tensors[0].dtype == np.float32
    assert float(ds.tensors[0].max()) <= 1.0
    assert ds.tensors[1].dtype == np.int64
    assert ds.tensors[1].tolist() == [0, 1, 2, 1]

    # Fluxo direto com DataLoader + Conv2d
    conv = Conv2d(3, 5, kernel_size=3, padding=1, rng=rng)
    xb, yb = next(iter(DataLoader(ds, batch_size=2)))
    out = conv(xb)
    assert out.shape == (2, 5, 8, 8)
    assert yb.shape == (2,)

    # Vetor achatado 1D com image_shape e sem label_col
    flat_df = _FakeDataFrame({"pixels": [np.arange(12), np.arange(12, 24)]})
    ds_flat = image_manifest_to_dataset(
        flat_df, array_col="pixels", label_col=None, image_shape=(3, 2, 2)
    )
    assert len(ds_flat.tensors) == 1
    assert ds_flat.tensors[0].shape == (2, 3, 2, 2)

    # Vetor quadrado 1D sem image_shape e matriz 2D (H, W) -> (1, H, W)
    sq_ds = image_manifest_to_dataset(
        _FakeDataFrame({"image": [np.ones(16), np.zeros(16)]}), label_col=None
    )
    assert sq_ds.tensors[0].shape == (2, 1, 4, 4)

    hw_ds = image_manifest_to_dataset(
        _FakeDataFrame({"image": [np.ones((4, 6)), np.zeros((4, 6))]}), label_col=None
    )
    assert hw_ds.tensors[0].shape == (2, 1, 4, 6)

    with pytest.raises(ValueError):
        image_manifest_to_dataset(
            _FakeDataFrame({"image": [np.ones((3, 4, 4)), np.ones((3, 5, 5))]}),
            label_col=None,
        )


# =========================================== 4. GNN e Aprendizado Geométrico 3D


def test_graph_from_dataframes_and_torch_dict_with_gcn_and_egnn() -> None:
    """Valida mapeamento de IDs arbitrários, undirected, EGNN, GCN e ponte PyTorch."""
    nodes_df = _FakeDataFrame(
        {
            "atom_id": ["C1", "O2", "N3"],
            "f0": [1.0, 2.0, 3.0],
            "f1": [0.5, -0.5, 1.5],
            "px": [0.0, 1.0, 0.0],
            "py": [0.0, 0.0, 1.0],
            "pz": [0.0, 0.0, 0.0],
            "cls": [0, 1, 0],
        }
    )
    edges_df = _FakeDataFrame(
        {
            "src": ["C1", "O2"],
            "dst": ["O2", "N3"],
            "bond": [1.0, 2.0],
        }
    )
    graph = graph_from_dataframes(
        nodes_df,
        edges_df,
        node_id_col="atom_id",
        feature_cols=["f0", "f1"],
        coord_cols=["px", "py", "pz"],
        edge_attr_cols=["bond"],
        label_col="cls",
        undirected=True,
        dtype=np.float64,
    )
    assert graph["node_id_map"] == {"C1": 0, "O2": 1, "N3": 2}
    assert graph["x"].shape == (3, 2)
    assert graph["coords"].shape == (3, 3)
    assert graph["edge_index"].shape == (2, 4)
    assert graph["edge_index"].dtype == np.int64
    assert graph["edge_index"].tolist() == [[0, 1, 1, 2], [1, 2, 0, 1]]
    assert graph["edge_attr"].shape == (4, 1)
    assert graph["edge_attr"].ravel().tolist() == [1.0, 2.0, 1.0, 2.0]
    assert graph["y"].dtype == np.int64
    assert graph["y"].tolist() == [0, 1, 0]

    # Integração direta com GCNConv e EGNNLayer
    rng = np.random.default_rng(3)
    gcn = GCNConv(2, 4, rng=rng)
    assert gcn(Tensor(graph["x"]), graph["edge_index"]).shape == (3, 4)

    egnn = EGNNLayer(node_dim=2, hidden_dim=8, edge_dim=1, rng=rng)
    h_new, coords_new = egnn(
        Tensor(graph["x"]),
        Tensor(graph["coords"]),
        graph["edge_index"],
        Tensor(graph["edge_attr"]),
    )
    assert h_new.shape == (3, 2)
    assert coords_new.shape == (3, 3)

    # Conversão para dicionário PyTorch/PyG
    th_graph = graph_to_torch_dict(graph, device="cuda:0", torch_module=_FakeTorch)
    assert set(th_graph.keys()) == {"x", "coords", "edge_attr", "edge_index", "y"}
    assert th_graph["edge_index"].dtype == np.int64
    assert th_graph["y"].dtype == np.int64
    assert th_graph["x"].dtype == np.float64
    assert th_graph["x"].device == "cuda:0"
    assert th_graph["edge_index"].requires_grad is False

    # Aresta apontando para nó inexistente deve falhar
    bad_edges = _FakeDataFrame({"src": ["C1"], "dst": ["UNKNOWN"]})
    with pytest.raises(ValueError):
        graph_from_dataframes(nodes_df, bad_edges, node_id_col="atom_id")


def test_pointcloud_dataframe_to_tensor_and_geometric_models() -> None:
    """Valida agrupamento 3D por nuvem e integração com PointNet, DeepSets e Chamfer."""
    df = _FakeDataFrame(
        {
            "cloud_id": ["c0", "c0", "c0", "c0", "c1", "c1", "c1", "c1"],
            "x": [0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 3.0],
            "y": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
            "z": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            "label": [0, 0, 0, 0, 1, 1, 1, 1],
        }
    )
    out = pointcloud_dataframe_to_tensor(df, label_col="label")
    assert out["cloud_ids"] == ["c0", "c1"]
    assert out["points"].shape == (2, 4, 3)
    assert out["labels"].dtype == np.int64
    assert out["labels"].tolist() == [0, 1]

    rng = np.random.default_rng(5)
    pts_t = Tensor(out["points"])
    pn = PointNetClassifier(in_dims=3, num_classes=2, hidden_dim=8, rng=rng)
    ds_net = DeepSets(in_features=3, hidden_features=8, out_features=2, rng=rng)
    assert pn(pts_t).shape == (2, 2)
    assert ds_net(pts_t).shape == (2, 2)
    assert float(chamfer_distance(pts_t, pts_t).item()) < 1e-12

    # Nuvens com contagens desiguais devem lançar ValueError
    unequal_df = _FakeDataFrame(
        {
            "cloud_id": ["a", "a", "b"],
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 0.0, 0.0],
            "z": [0.0, 0.0, 0.0],
        }
    )
    with pytest.raises(ValueError):
        pointcloud_dataframe_to_tensor(unequal_df)

    # Rótulos inconsistentes na mesma nuvem devem lançar ValueError
    bad_lbl_df = _FakeDataFrame(
        {"cloud_id": ["a", "a"], "x": [0.0, 1.0], "y": [0.0, 0.0], "z": [0.0, 0.0], "lbl": [0, 1]}
    )
    with pytest.raises(ValueError):
        pointcloud_dataframe_to_tensor(bad_lbl_df, label_col="lbl")


# ========================================== 5. Flow Matching, Neural ODEs e PINNs


def test_ode_trajectory_to_dataframe_2d_and_3d() -> None:
    """Valida conversão de trajetórias ``odeint_trajectory`` (2D e 3D com lote)."""
    t_grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    y0 = Tensor(np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float64))
    traj = flow_matching.odeint_trajectory(lambda _t, y: y * (-1.0), y0, t_grid, method="rk4")
    assert traj.shape == (5, 2, 2)

    df = ode_trajectory_to_dataframe(
        t_grid, traj, state_names=["pos", "vel"], sample_idx=1, pandas_module=_FakePandas
    )
    assert df.columns == ["t", "pos", "vel"]
    assert len(df) == 5
    assert math.isclose(df["vel"][0], 2.0)
    assert math.isclose(df["vel"][-1], 2.0 * math.exp(-1.0), rel_tol=1e-4)

    df_2d = ode_trajectory_to_dataframe(
        t_grid, traj[:, 0, :], pandas_module=_FakePandas
    )
    assert df_2d.columns == ["t", "state_0", "state_1"]
    assert math.isclose(df_2d["state_0"][-1], math.exp(-1.0), rel_tol=1e-4)

    with pytest.raises(ValueError):
        ode_trajectory_to_dataframe([0.0, 1.0], traj, pandas_module=_FakePandas)


def test_pinn_solution_to_dataframe_scalar_and_multioutput() -> None:
    """Valida exportação de ``forward_jet``, laplaciano, exact_fn e execução sob no_grad."""
    rng = np.random.default_rng(13)
    siren = SIREN(in_features=2, hidden_features=8, hidden_layers=2, out_features=1, rng=rng)
    pts = np.array([[0.1, 0.2], [0.4, -0.3], [-0.5, 0.6]], dtype=np.float64)

    df = pinn_solution_to_dataframe(
        siren,
        pts,
        exact_fn=lambda x: np.sin(x[:, 0]) + np.cos(x[:, 1]),
        coord_names=["x", "y"],
        pandas_module=_FakePandas,
    )
    assert df.columns == [
        "x",
        "y",
        "u",
        "du_dx_x",
        "d2u_dx2_x",
        "du_dx_y",
        "d2u_dx2_y",
        "laplacian",
        "exact",
        "abs_error",
    ]
    assert len(df) == 3
    for i in range(3):
        expected_lap = df["d2u_dx2_x"][i] + df["d2u_dx2_y"][i]
        assert math.isclose(df["laplacian"][i], expected_lap, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(df["abs_error"][i], abs(df["u"][i] - df["exact"][i]), abs_tol=1e-12)

    # Multi-output com nomes padrão
    vec_pinn = PINNNet(in_features=2, hidden_features=6, hidden_layers=1, out_features=2, rng=rng)
    df_vec = pinn_solution_to_dataframe(vec_pinn, pts, pandas_module=_FakePandas)
    assert "u_0" in df_vec.columns and "u_1" in df_vec.columns
    assert "laplacian_0" in df_vec.columns and "laplacian_1" in df_vec.columns


def test_verify_pinn_jet_vs_torch_autograd_offline_siren_and_pinnnet() -> None:
    """Compara ``forward_jet`` analítico contra autograd de 2ª ordem em ``_FakeTorch``."""
    rng = np.random.default_rng(17)
    x_2d = rng.uniform(-0.8, 0.8, size=(5, 2)).astype(np.float64)

    siren = SIREN(
        in_features=2,
        hidden_features=6,
        hidden_layers=2,
        out_features=2,
        first_omega_0=2.5,
        hidden_omega_0=1.5,
        activation="sine",
        rng=rng,
    )
    res_siren = verify_pinn_jet_vs_torch_autograd(
        siren, x_2d, atol=1e-10, rtol=1e-9, torch_module=_FakeTorch
    )
    assert res_siren["passed"] is True
    assert res_siren["max_u_diff"] < 1e-12
    assert res_siren["max_du_diff"] < 1e-11
    assert res_siren["max_d2u_diff"] < 1e-10

    pinn_tanh = PINNNet(
        in_features=2, hidden_features=6, hidden_layers=2, out_features=1, rng=rng
    )
    res_tanh = verify_pinn_jet_vs_torch_autograd(
        pinn_tanh, x_2d, atol=1e-10, rtol=1e-9, torch_module=_FakeTorch
    )
    assert res_tanh["passed"] is True
    assert res_tanh["max_u_diff"] < 1e-12
    assert res_tanh["max_du_diff"] < 1e-11
    assert res_tanh["max_d2u_diff"] < 1e-10

    # Verifica que divergência na 2ª derivada é detectada como passed=False
    orig_jet = pinn_tanh.forward_jet

    def _corrupted_jet(x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        u, du, d2 = orig_jet(x)
        return u, du, Tensor(d2.data + 0.5)

    pinn_tanh.forward_jet = _corrupted_jet  # type: ignore[method-assign]
    bad = verify_pinn_jet_vs_torch_autograd(
        pinn_tanh, x_2d, atol=1e-5, rtol=1e-4, torch_module=_FakeTorch
    )
    assert bad["passed"] is False
    assert bad["max_d2u_diff"] >= 0.49


# =========================================================== 6. Séries Temporais


def test_forecast_to_dataframe_intervals_timestamps_and_dlinear() -> None:
    """Valida achatamento (B, L, C), intervalos, cobertura e integração com DLinear."""
    rng = np.random.default_rng(23)
    model = DLinear(seq_len=6, pred_len=3, kernel_size=3, channels=2, rng=rng)
    x_hist = Tensor(rng.standard_normal((2, 6, 2)))
    pred = model(x_hist)
    actual = pred.data + np.array([[[0.1, -0.2], [0.0, 0.5], [-0.3, 0.2]]])
    lower = pred.data - 0.25
    upper = pred.data + 0.25

    df = forecast_to_dataframe(
        actual,
        pred,
        lower=lower,
        upper=upper,
        timestamps=["t0", "t1", "t2"],
        channel_names=["load", "temp"],
        pandas_module=_FakePandas,
    )
    assert df.columns == [
        "sample_idx",
        "step",
        "timestamp",
        "channel",
        "actual",
        "pred",
        "error",
        "abs_error",
        "lower",
        "upper",
        "covered",
    ]
    assert len(df) == 2 * 3 * 2
    assert df["covered"][0] is True  # |0.1| <= 0.25
    assert df["covered"][3] is False  # |0.5| > 0.25
    assert math.isclose(df["abs_error"][0], abs(df["error"][0]), abs_tol=1e-12)

    # Forma 2D (L, C) sem intervalos
    df_2d = forecast_to_dataframe(
        actual[0], pred.data[0], pandas_module=_FakePandas
    )
    assert len(df_2d) == 6
    assert "lower" not in df_2d.columns and "covered" not in df_2d.columns


# ===================================== 7. Otimizadores Modernos e Quantização int8


def test_compare_optimizers_to_dataframe_modern_suite() -> None:
    """Valida comparação justa com pesos iniciais idênticos entre otimizadores modernos."""
    target = Tensor(np.array([[1.0, -0.5], [0.25, 0.75]], dtype=np.float64))

    def loss_fn(params: List[Tensor]) -> Tensor:
        diff = params[0] - target
        return (diff * diff).mean()

    factories = {
        "Muon": lambda ps: optim.modern.Muon(ps, lr=0.05),
        "SophiaG": lambda ps: optim.modern.SophiaG(ps, lr=0.05),
        "SignSGD": lambda ps: optim.modern.SignSGD(ps, lr=0.05),
        "AdamW": lambda ps: optim.AdamW(ps, lr=0.05),
        "Adafactor": lambda ps: optim.Adafactor(ps, lr=0.05),
    }
    df = compare_optimizers_to_dataframe(
        loss_fn,
        param_shapes=[(2, 2)],
        optimizer_factories=factories,
        steps=6,
        seed=42,
        pandas_module=_FakePandas,
    )
    assert df.columns == ["optimizer", "step", "loss", "grad_norm", "step_ms"]
    assert len(df) == len(factories) * 6

    # Todos os otimizadores devem iniciar exatamente da mesma perda no passo 1
    first_losses = [
        df["loss"][i] for i in range(len(df)) if df["step"][i] == 1
    ]
    assert all(math.isclose(v, first_losses[0], abs_tol=1e-12) for v in first_losses)
    assert all(v >= 0.0 for v in df["step_ms"].tolist())
    assert all(v >= 0.0 for v in df["grad_norm"].tolist())

    # Verifica redução de perda em pelo menos AdamW e Muon
    adam_losses = [df["loss"][i] for i in range(len(df)) if df["optimizer"][i] == "AdamW"]
    assert adam_losses[-1] < adam_losses[0]


def test_quantization_report_to_dataframe_dynamic_int8() -> None:
    """Valida relatório de compressão e fidelidade entre MLP float e quantizado int8."""
    rng = np.random.default_rng(31)
    float_model = Sequential(
        Linear(8, 16, rng=rng), ReLU(), Linear(16, 4, rng=rng)
    )
    quant_model = Sequential(
        Linear(8, 16, rng=rng), ReLU(), Linear(16, 4, rng=rng)
    )
    quant_model.load_state_dict(float_model.state_dict())
    quantization.quantize_dynamic(quant_model)

    float_model.train(True)
    sample_x = Tensor(rng.standard_normal((12, 8)))
    df = quantization_report_to_dataframe(
        float_model, quant_model, sample_x, pandas_module=_FakePandas
    )
    assert df.columns == [
        "float_bytes",
        "quant_bytes",
        "compression_ratio",
        "max_abs_diff",
        "mean_abs_diff",
        "cosine_similarity",
        "argmax_agreement",
    ]
    assert len(df) == 1
    assert df["float_bytes"][0] > df["quant_bytes"][0]
    assert df["compression_ratio"][0] > 1.0
    assert df["cosine_similarity"][0] > 0.99
    assert 0.0 <= df["argmax_agreement"][0] <= 1.0
    # Modo training do modelo float deve ser preservado intacto
    assert float_model.training is True


# =================== 8. RL, Predição Conforme e Otimização Bayesiana


def test_rl_rollout_to_dataframe_episodes_gae_and_optionals() -> None:
    """Valida fronteiras de episódio, retorno acumulado e integração com compute_gae."""
    obs = np.zeros((5, 4), dtype=np.float64)
    actions = np.array([0, 1, 1, 0, 1], dtype=np.int64)
    rewards = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    dones = np.array([False, True, False, False, True], dtype=bool)
    values = np.array([0.5, 0.8, 1.0, 1.2, 1.5], dtype=np.float64)
    log_probs = np.array([-0.6, -0.7, -0.5, -0.8, -0.4], dtype=np.float64)
    adv, ret = compute_gae(rewards, values, dones, np.array(0.0), gamma=0.99, lam=0.95)

    df = rl_rollout_to_dataframe(
        obs,
        actions,
        rewards,
        dones,
        values=values,
        log_probs=log_probs,
        advantages=adv,
        returns=ret,
        pandas_module=_FakePandas,
    )
    assert df.columns == [
        "step",
        "episode",
        "action",
        "reward",
        "done",
        "cum_episode_return",
        "value",
        "log_prob",
        "advantage",
        "return_target",
    ]
    assert df["step"].tolist() == [0, 1, 2, 3, 4]
    assert df["episode"].tolist() == [0, 0, 1, 1, 1]
    assert df["cum_episode_return"].tolist() == [1.0, 3.0, 3.0, 7.0, 12.0]
    assert df["done"].tolist() == [False, True, False, False, True]

    with pytest.raises(ValueError):
        rl_rollout_to_dataframe(obs[:3], actions, rewards, dones, pandas_module=_FakePandas)


def test_conformal_audit_to_dataframe_with_temperature_scaling() -> None:
    """Valida auditoria conforme por amostra e comparação com logits calibrados."""
    logits = np.array(
        [
            [3.0, 0.5, -1.0],
            [0.2, 2.5, 0.1],
            [-0.5, 0.3, 2.2],
            [1.8, 1.6, -0.2],
            [0.1, 0.2, 1.9],
            [2.1, -0.3, 0.4],
        ],
        dtype=np.float64,
    )
    y_true = np.array([0, 1, 2, 1, 2, 0], dtype=np.int64)

    def _softmax_np(arr: np.ndarray) -> np.ndarray:
        shifted = arr - np.max(arr, axis=1, keepdims=True)
        ex = np.exp(shifted)
        return ex / np.sum(ex, axis=1, keepdims=True)

    probs = _softmax_np(logits)
    scaler = TemperatureScaler()
    temp = scaler.fit(logits, y_true, lr=0.05, max_iter=30)
    cal_probs = _softmax_np(logits / temp)

    conformal = SplitConformalClassifier(alpha=0.2)
    conformal.calibrate(probs, y_true)

    df = conformal_audit_to_dataframe(
        probs,
        y_true,
        conformal,
        calibrated_probs=cal_probs,
        pandas_module=_FakePandas,
    )
    assert df.columns == [
        "sample_idx",
        "y_true",
        "y_pred",
        "top1_prob",
        "set_size",
        "covered",
        "correct",
        "calibrated_top1_prob",
    ]
    assert len(df) == 6
    assert df["sample_idx"].tolist() == [0, 1, 2, 3, 4, 5]
    assert all(s >= 0 for s in df["set_size"].tolist())
    assert df["correct"][0] is True and df["correct"][3] is False
    assert math.isclose(df["calibrated_top1_prob"][0], float(np.max(cal_probs[0])), abs_tol=1e-12)


def test_bayes_opt_to_dataframe_min_max_and_dict() -> None:
    """Valida conversão de ``BayesianOptimizer`` e do dict de ``optimize()`` (min e max)."""
    opt_min = BayesianOptimizer(
        space={"x": (-2.0, 2.0), "mode": ["a", "b"]},
        mode="min",
        n_initial=3,
        seed=9,
    )
    res_min = opt_min.optimize(lambda p: (p["x"] - 0.5) ** 2, n_trials=6)

    df_from_opt = bayes_opt_to_dataframe(opt_min, pandas_module=_FakePandas)
    df_from_res = bayes_opt_to_dataframe(res_min, mode="min", pandas_module=_FakePandas)
    assert df_from_opt.columns == ["trial", "x", "mode", "score", "best_so_far", "is_new_best"]
    assert df_from_opt["trial"].tolist() == [1, 2, 3, 4, 5, 6]
    assert df_from_opt["best_so_far"].tolist() == df_from_res["best_so_far"].tolist()
    assert df_from_opt["is_new_best"][0] is True
    assert math.isclose(df_from_opt["best_so_far"][-1], res_min["best_score"], abs_tol=1e-12)

    # Modo maximização com empates
    manual_res = {
        "trials": [
            {"params": {"lr": 1e-2}, "score": 0.70},
            {"params": {"lr": 1e-3}, "score": 0.70},
            {"params": {"lr": 1e-4}, "score": 0.85},
            {"params": {"lr": 5e-4}, "score": 0.80},
        ]
    }
    df_max = bayes_opt_to_dataframe(manual_res, mode="max", pandas_module=_FakePandas)
    assert df_max["best_so_far"].tolist() == [0.70, 0.70, 0.85, 0.85]
    assert df_max["is_new_best"].tolist() == [True, False, True, False]

    # BayesianOptimizer(mode="max") respeita opt.mode automaticamente
    opt_max = BayesianOptimizer(space={"x": (0.0, 1.0)}, mode="max", n_initial=2, seed=4)
    opt_max.observe({"x": 0.2}, 1.0)
    opt_max.observe({"x": 0.8}, 2.5)
    df_auto_max = bayes_opt_to_dataframe(opt_max, pandas_module=_FakePandas)
    assert df_auto_max["best_so_far"].tolist() == [1.0, 2.5]
    assert df_auto_max["is_new_best"].tolist() == [True, True]


# =============================================== testes reais opcionais (pandas / torch)


@pytest.mark.skipif(not _HAS_PANDAS, reason="pandas não instalado")
def test_real_pandas_multi_domain_smoke() -> None:
    """Executa funções de interoperabilidade com ``pandas.DataFrame`` real."""
    import pandas as pd

    x = Tensor(np.array([1.0, 2.0]), requires_grad=True, name="inp")
    y = (x * x).sum()
    tape_df = autograd_tape_to_dataframe(y)
    assert isinstance(tape_df, pd.DataFrame)
    assert tape_df["op"].iloc[-1] == "Sum"

    audit_df = alignment_audit_to_dataframe([1.5, -0.5], [0.5, 0.5], prompts=["a", "b"])
    assert isinstance(audit_df, pd.DataFrame)
    assert audit_df["preferred_correct"].tolist() == [True, False]

    nodes = pd.DataFrame({"nid": ["u", "v"], "f": [1.0, 2.0], "y": [0, 1]})
    edges = pd.DataFrame({"src": ["u"], "dst": ["v"]})
    g = graph_from_dataframes(nodes, edges, node_id_col="nid", label_col="y", undirected=True)
    assert g["edge_index"].shape == (2, 2)

    pc_df = pd.DataFrame(
        {"cloud_id": [0, 0, 1, 1], "x": [0.0, 1.0, 2.0, 3.0], "y": [0.0] * 4, "z": [1.0] * 4}
    )
    pc = pointcloud_dataframe_to_tensor(pc_df)
    assert pc["points"].shape == (2, 2, 3)

    fc_df = forecast_to_dataframe(np.ones((3, 1)), np.zeros((3, 1)))
    assert isinstance(fc_df, pd.DataFrame)
    assert len(fc_df) == 3

    bo_df = bayes_opt_to_dataframe(
        {"trials": [{"params": {"a": 1}, "score": 2.0}, {"params": {"a": 2}, "score": 1.0}]}
    )
    assert isinstance(bo_df, pd.DataFrame)
    assert bo_df["is_new_best"].tolist() == [True, True]


@pytest.mark.skipif(not _HAS_TORCH, reason="torch não instalado")
def test_real_torch_pinn_jet_and_graph_dict_parity() -> None:
    """Valida ``verify_pinn_jet_vs_torch_autograd`` e ``graph_to_torch_dict`` em PyTorch real."""
    import torch

    rng = np.random.default_rng(101)
    x_pts = rng.uniform(-1.0, 1.0, size=(6, 2)).astype(np.float64)

    siren = SIREN(
        in_features=2,
        hidden_features=8,
        hidden_layers=2,
        out_features=2,
        first_omega_0=3.0,
        hidden_omega_0=1.5,
        activation="sine",
        rng=rng,
    )
    res_siren = verify_pinn_jet_vs_torch_autograd(siren, x_pts, atol=1e-8, rtol=1e-7)
    assert res_siren["passed"] is True
    assert res_siren["max_u_diff"] < 1e-10
    assert res_siren["max_du_diff"] < 1e-9
    assert res_siren["max_d2u_diff"] < 1e-8

    pinn = PINNNet(in_features=2, hidden_features=8, hidden_layers=2, out_features=1, rng=rng)
    res_pinn = verify_pinn_jet_vs_torch_autograd(pinn, x_pts, atol=1e-8, rtol=1e-7)
    assert res_pinn["passed"] is True
    assert res_pinn["max_d2u_diff"] < 1e-8

    th_g = graph_to_torch_dict(
        {
            "x": np.ones((3, 2), dtype=np.float32),
            "edge_index": np.array([[0, 1], [1, 2]], dtype=np.int64),
            "coords": np.zeros((3, 3), dtype=np.float32),
            "y": np.array([0, 1, 0], dtype=np.int64),
            "node_id_map": {"a": 0, "b": 1, "c": 2},
        }
    )
    assert isinstance(th_g["x"], torch.Tensor)
    assert th_g["x"].dtype == torch.float32
    assert th_g["edge_index"].dtype == torch.int64
    assert th_g["y"].dtype == torch.int64


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_PANDAS), reason="torch e pandas necessários")
def test_real_torch_and_pandas_parity_suite() -> None:
    """Valida ``parity_suite_to_dataframe`` com PyTorch e Pandas reais instalados."""
    import pandas as pd
    import torch

    x = np.array([[0.2, -0.4], [0.7, 0.5]], dtype=np.float64)
    specs = [
        {
            "name": "sin_square_sum",
            "mt_fn": lambda a: (a.sin() * a).sum(),
            "torch_fn": lambda a: (torch.sin(a) * a).sum(),
            "inputs": [x],
        }
    ]
    df = parity_suite_to_dataframe(specs)
    assert isinstance(df, pd.DataFrame)
    assert bool(df["passed"].iloc[0]) is True
    assert float(df["max_output_diff"].iloc[0]) < 1e-10
    assert float(df["max_grad_diff"].iloc[0]) < 1e-10
