"""Interoperabilidade unificada NumPy + Pandas + PyTorch nos 15 domínios do MiniTorch.

Conecta os domínios do MiniTorch (autograd define-by-run, paridade com PyTorch,
LLMs e alinhamento por preferências, visão computacional, grafos/EGNN, nuvens de
pontos 3D, ODEs neurais e Flow Matching, PINNs/SIREN, séries temporais,
otimizadores modernos, quantização ``int8``, aprendizado por reforço, predição
conforme e otimização bayesiana) a DataFrames Pandas e tensores PyTorch.

Tanto ``pandas`` quanto ``torch`` são carregados estritamente sob demanda,
preservando o núcleo 100% NumPy sem dependências extras no import do pacote.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from minitorch.data import TensorDataset
from minitorch.interop_pandas import (
    _col_to_numpy,
    _df_len,
    _extract_float_col,
    _is_missing,
    _normalize_scalar,
    _require_pandas,
    _validate_dataframe,
)
from minitorch.interop_torch import (
    _require_torch,
    _torch_tensor_to_numpy,
    to_torch_tensor,
    verify_forward_backward_parity,
)
from minitorch.quantization import model_size_bytes
from minitorch.tensor import Tensor, _to_int_array, get_default_dtype, no_grad

__all__ = [
    "autograd_tape_to_dataframe",
    "parity_suite_to_dataframe",
    "preference_dataframe_to_batches",
    "alignment_audit_to_dataframe",
    "image_manifest_to_dataset",
    "graph_from_dataframes",
    "graph_to_torch_dict",
    "pointcloud_dataframe_to_tensor",
    "ode_trajectory_to_dataframe",
    "pinn_solution_to_dataframe",
    "verify_pinn_jet_vs_torch_autograd",
    "forecast_to_dataframe",
    "compare_optimizers_to_dataframe",
    "quantization_report_to_dataframe",
    "rl_rollout_to_dataframe",
    "conformal_audit_to_dataframe",
    "bayes_opt_to_dataframe",
]


# ============================================================ utilitários internos


def _to_numpy(value: Any, *, dtype: Optional[Any] = None) -> np.ndarray:
    """Converte ``Tensor``, tensor PyTorch, ``Series``, ``ndarray`` ou sequência em ``ndarray``."""
    if isinstance(value, Tensor):
        arr = value.data
    elif isinstance(value, np.ndarray):
        arr = value
    elif hasattr(value, "to_numpy") and callable(value.to_numpy):
        arr = np.asarray(value.to_numpy())
    elif hasattr(value, "detach") or hasattr(value, "numpy"):
        arr = _torch_tensor_to_numpy(value)
    else:
        arr = np.asarray(value)
    if dtype is not None:
        return arr.astype(dtype, copy=False)
    return arr


def _check_positive_int(value: Any, name: str) -> int:
    """Valida que ``value`` é um inteiro estrito ``>= 1`` (rejeitando booleanos)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} deve ser um inteiro >= 1")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} deve ser um inteiro >= 1")
    return out


def _check_non_negative_int(value: Any, name: str) -> int:
    """Valida que ``value`` é um inteiro estrito ``>= 0`` (rejeitando booleanos)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} deve ser um inteiro >= 0")
    out = int(value)
    if out < 0:
        raise ValueError(f"{name} deve ser um inteiro >= 0")
    return out


def _extract_row_objects(df: Any, col: Any, n_rows: int) -> List[Any]:
    """Extrai elementos linha a linha de uma coluna sem achatar arrays aninhados."""
    series = df[col]
    if isinstance(series, np.ndarray):
        return [series[i] for i in range(n_rows)]
    if hasattr(series, "tolist") and callable(series.tolist):
        return list(series.tolist())
    if hasattr(series, "to_numpy") and callable(series.to_numpy):
        raw = series.to_numpy()
        return [raw[i] for i in range(n_rows)]
    return [series[i] for i in range(n_rows)]


def _encode_text(tokenizer: Any, text: Any) -> List[int]:
    """Codifica um texto via ``tokenizer.encode`` aceitando ``list``, ``ndarray`` ou ``.ids``."""
    raw = tokenizer.encode(str(text))
    if hasattr(raw, "ids"):
        raw = raw.ids
    arr = np.asarray(raw)
    if arr.ndim != 1:
        raise ValueError(f"tokenizer.encode deve retornar sequência 1D; recebeu shape {arr.shape}")
    if arr.size == 0:
        return []
    int_arr = _to_int_array(arr, ValueError, "token ids")
    if np.any(int_arr < 0):
        raise ValueError("tokenizer.encode retornou IDs negativos")
    return [int(v) for v in int_arr.tolist()]


def _sigmoid_stable(values: np.ndarray) -> np.ndarray:
    """Calcula ``1 / (1 + exp(-x))`` de forma numericamente estável para qualquer magnitude."""
    arr = np.asarray(values, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_neg = np.exp(arr[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def _snapshot_training_modes(model: Any) -> List[Tuple[Any, bool]]:
    """Salva o estado ``.training`` de cada submódulo para restauração segura."""
    if hasattr(model, "modules") and callable(model.modules):
        return [(mod, bool(getattr(mod, "training", False))) for mod in model.modules()]
    if hasattr(model, "training"):
        return [(model, bool(model.training))]
    return []


def _restore_training_modes(modes: List[Tuple[Any, bool]]) -> None:
    """Restaura os modos ``.training`` previamente capturados."""
    for mod, flag in modes:
        if hasattr(mod, "training"):
            object.__setattr__(mod, "training", flag)


# ========================================== 1. Autograd define-by-run e paridade


def autograd_tape_to_dataframe(output: Tensor, *, pandas_module: Any = None) -> Any:
    """Exporta a fita de autograd de ``output`` em ordem topológica para um DataFrame.

    Percorre ``output._ctx`` de forma estritamente iterativa (DFS pós-ordem sem
    limite de recursão) e registra por nó único: ``node_id``, ``op``, ``name``,
    ``shape``, ``dtype``, ``requires_grad``, ``is_leaf`` e ``n_parents``.
    """
    if not isinstance(output, Tensor):
        raise TypeError(f"output deve ser um minitorch.Tensor; recebeu {type(output).__name__}")
    pd = _require_pandas(pandas_module)

    def _node_parents(node: Tensor) -> List[Tensor]:
        ctx = node._ctx
        if ctx is None:
            return []
        return [p for p in getattr(ctx, "parents", ()) if isinstance(p, Tensor)]

    visited: set[int] = {id(output)}
    order: List[Tensor] = []
    stack: List[Tuple[Tensor, Iterator[Tensor]]] = [(output, iter(_node_parents(output)))]
    while stack:
        node, parents_iter = stack[-1]
        for parent in parents_iter:
            pid = id(parent)
            if pid not in visited:
                visited.add(pid)
                stack.append((parent, iter(_node_parents(parent))))
                break
        else:
            stack.pop()
            order.append(node)

    data: Dict[str, List[Any]] = {
        "node_id": [],
        "op": [],
        "name": [],
        "shape": [],
        "dtype": [],
        "requires_grad": [],
        "is_leaf": [],
        "n_parents": [],
    }
    for idx, tensor in enumerate(order):
        ctx = tensor._ctx
        data["node_id"].append(idx)
        data["op"].append(type(ctx).__name__ if ctx is not None else "Leaf")
        data["name"].append(str(getattr(tensor, "_name", "") or ""))
        data["shape"].append(tuple(int(d) for d in tensor.shape))
        data["dtype"].append(str(tensor.dtype))
        data["requires_grad"].append(bool(tensor.requires_grad))
        data["is_leaf"].append(bool(tensor.is_leaf))
        data["n_parents"].append(len(getattr(ctx, "parents", ())) if ctx is not None else 0)
    return pd.DataFrame(data)


def parity_suite_to_dataframe(
    specs: Sequence[Mapping[str, Any]],
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    torch_module: Any = None,
    pandas_module: Any = None,
) -> Any:
    """Executa uma suíte de paridade forward/backward contra PyTorch e gera placar em DataFrame.

    Cada especificação em ``specs`` deve conter ``name``, ``mt_fn``, ``torch_fn`` e
    ``inputs``. Retorna DataFrame com colunas ``name``, ``passed``,
    ``max_output_diff`` e ``max_grad_diff``.
    """
    pd = _require_pandas(pandas_module)
    torch = _require_torch(torch_module)

    rows: Dict[str, List[Any]] = {
        "name": [],
        "passed": [],
        "max_output_diff": [],
        "max_grad_diff": [],
    }
    required = ("name", "mt_fn", "torch_fn", "inputs")
    for spec in specs:
        if not isinstance(spec, Mapping):
            raise TypeError("cada item de specs deve ser um mapeamento com name/mt_fn/torch_fn")
        missing = [k for k in required if k not in spec]
        if missing:
            raise ValueError(f"especificação de paridade sem chaves obrigatórias: {missing}")
        res = verify_forward_backward_parity(
            spec["mt_fn"],
            spec["torch_fn"],
            spec["inputs"],
            atol=atol,
            rtol=rtol,
            torch_module=torch,
        )
        grad_diffs = res.get("max_grad_diffs", [])
        max_grad = float(max(grad_diffs)) if grad_diffs else 0.0
        rows["name"].append(str(spec["name"]))
        rows["passed"].append(bool(res["passed"]))
        rows["max_output_diff"].append(float(res["max_output_diff"]))
        rows["max_grad_diff"].append(max_grad)
    return pd.DataFrame(rows)


# ============================================== 2. LLM, Transformer e Alinhamento


def preference_dataframe_to_batches(
    df: Any,
    *,
    chosen_col: str = "chosen",
    rejected_col: str = "rejected",
    tokenizer: Any,
    max_len: int = 64,
    prompt_col: Optional[str] = None,
    pad_id: int = 0,
) -> Dict[str, np.ndarray]:
    """Converte pares de preferências em DataFrame para lotes prontos de DPO/IPO/SimPO/ORPO.

    Codifica cada linha com ``tokenizer.encode`` (concatenando ``prompt_col`` quando
    informado), aplica truncamento/preenchimento até ``max_len`` com ``pad_id`` e gera
    máscaras ``float64`` iguais a ``1.0`` apenas nos tokens da resposta (``0.0`` no
    prompt e no padding), compatíveis com ``minitorch.alignment.sequence_log_probs``.
    """
    if tokenizer is None or not callable(getattr(tokenizer, "encode", None)):
        raise TypeError("tokenizer deve expor um método callable .encode(text)")
    max_t = _check_positive_int(max_len, "max_len")
    pad_val = _check_non_negative_int(pad_id, "pad_id")

    all_cols = _validate_dataframe(df)
    n_rows = _df_len(df)
    if n_rows < 1:
        raise ValueError("DataFrame de preferências não pode estar vazio")
    for col in (chosen_col, rejected_col):
        if col not in all_cols:
            raise ValueError(f"coluna obrigatória ausente no DataFrame: {col!r}")
    if prompt_col is not None and prompt_col not in all_cols:
        raise ValueError(f"prompt_col ausente no DataFrame: {prompt_col!r}")

    chosen_texts = _extract_row_objects(df, chosen_col, n_rows)
    rejected_texts = _extract_row_objects(df, rejected_col, n_rows)
    prompt_texts = (
        _extract_row_objects(df, prompt_col, n_rows)
        if prompt_col is not None
        else [None] * n_rows
    )

    chosen_ids = np.full((n_rows, max_t), pad_val, dtype=np.int64)
    chosen_mask = np.zeros((n_rows, max_t), dtype=np.float64)
    rejected_ids = np.full((n_rows, max_t), pad_val, dtype=np.int64)
    rejected_mask = np.zeros((n_rows, max_t), dtype=np.float64)

    for i in range(n_rows):
        c_raw = chosen_texts[i]
        r_raw = rejected_texts[i]
        if _is_missing(c_raw) or _is_missing(r_raw):
            raise ValueError(
                f"linha {i} contém texto ausente em {chosen_col!r} ou {rejected_col!r}"
            )
        if prompt_col is not None:
            p_raw = prompt_texts[i]
            if _is_missing(p_raw):
                raise ValueError(f"linha {i} contém texto ausente em {prompt_col!r}")
            p_ids = _encode_text(tokenizer, p_raw)
        else:
            p_ids = []

        c_seq = (p_ids + _encode_text(tokenizer, c_raw))[:max_t]
        r_seq = (p_ids + _encode_text(tokenizer, r_raw))[:max_t]
        resp_start = min(len(p_ids), max_t)

        if c_seq:
            chosen_ids[i, : len(c_seq)] = c_seq
        if len(c_seq) > resp_start:
            chosen_mask[i, resp_start : len(c_seq)] = 1.0

        if r_seq:
            rejected_ids[i, : len(r_seq)] = r_seq
        if len(r_seq) > resp_start:
            rejected_mask[i, resp_start : len(r_seq)] = 1.0

    return {
        "chosen_ids": chosen_ids,
        "chosen_mask": chosen_mask,
        "rejected_ids": rejected_ids,
        "rejected_mask": rejected_mask,
    }


def alignment_audit_to_dataframe(
    chosen_rewards: Any,
    rejected_rewards: Any,
    *,
    prompts: Optional[Sequence[str]] = None,
    pandas_module: Any = None,
) -> Any:
    """Constrói tabela de auditoria de alinhamento com margem, acerto e probabilidade de vitória.

    Para cada par de recompensas calcula ``margin = chosen_reward - rejected_reward``,
    ``preferred_correct = (margin > 0)`` e ``win_probability = sigmoid(margin)``.
    """
    pd = _require_pandas(pandas_module)
    chosen = _to_numpy(chosen_rewards, dtype=np.float64).reshape(-1)
    rejected = _to_numpy(rejected_rewards, dtype=np.float64).reshape(-1)
    if chosen.shape != rejected.shape:
        raise ValueError(
            f"chosen_rewards e rejected_rewards devem ter o mesmo tamanho: "
            f"{chosen.shape} vs {rejected.shape}"
        )
    if not (np.isfinite(chosen).all() and np.isfinite(rejected).all()):
        raise ValueError("recompensas devem conter apenas valores finitos")

    data: Dict[str, List[Any]] = {}
    if prompts is not None:
        prompt_list = [str(p) for p in prompts]
        if len(prompt_list) != chosen.shape[0]:
            raise ValueError(
                f"prompts tem {len(prompt_list)} itens; esperado {chosen.shape[0]}"
            )
        data["prompt"] = prompt_list

    margin = chosen - rejected
    win_prob = _sigmoid_stable(margin)
    data["chosen_reward"] = [float(v) for v in chosen.tolist()]
    data["rejected_reward"] = [float(v) for v in rejected.tolist()]
    data["margin"] = [float(v) for v in margin.tolist()]
    data["preferred_correct"] = [bool(v > 0.0) for v in margin.tolist()]
    data["win_probability"] = [float(v) for v in win_prob.tolist()]
    return pd.DataFrame(data)


# ===================================================== 3. Visão / CNN / ConvNeXt


def image_manifest_to_dataset(
    df: Any,
    *,
    array_col: str = "image",
    label_col: Optional[str] = "label",
    image_shape: Optional[Tuple[int, ...]] = None,
    normalize_255: bool = False,
    dtype: Optional[Any] = None,
) -> TensorDataset:
    """Converte um catálogo Pandas de imagens em ``TensorDataset`` no formato ``(N, C, H, W)``.

    Aceita arrays ``(C, H, W)``, matrizes ``(H, W)`` (promovidas a ``(1, H, W)``) ou
    vetores achatados 1D (remodelados via ``image_shape`` ou raiz quadrada exata).
    Quando ``label_col`` é fornecido, retorna ``TensorDataset(X_nchw, y_int64)``.
    """
    all_cols = _validate_dataframe(df)
    n_rows = _df_len(df)
    if n_rows < 1:
        raise ValueError("DataFrame de imagens não pode estar vazio")
    if array_col not in all_cols:
        raise ValueError(f"array_col ausente no DataFrame: {array_col!r}")
    if label_col is not None and label_col not in all_cols:
        raise ValueError(f"label_col ausente no DataFrame: {label_col!r}")

    target_shape: Optional[Tuple[int, ...]] = None
    if image_shape is not None:
        dims = tuple(_check_positive_int(d, "dimensão de image_shape") for d in image_shape)
        if len(dims) not in (2, 3):
            raise ValueError("image_shape deve ter 2 (H, W) ou 3 (C, H, W) dimensões")
        target_shape = dims

    dt = np.dtype(get_default_dtype() if dtype is None else dtype)
    raw_items = _extract_row_objects(df, array_col, n_rows)
    images: List[np.ndarray] = []
    expected_chw: Optional[Tuple[int, int, int]] = None

    for idx, item in enumerate(raw_items):
        if item is None:
            raise ValueError(f"imagem ausente na linha {idx}")
        arr = np.asarray(item, dtype=dt)
        if not np.isfinite(arr).all():
            raise ValueError(f"imagem na linha {idx} contém NaN ou infinito")
        if target_shape is not None:
            try:
                arr = arr.reshape(target_shape)
            except ValueError as exc:
                raise ValueError(
                    f"imagem na linha {idx} de shape {arr.shape} incompatível com {target_shape}"
                ) from exc
            if arr.ndim == 2:
                arr = arr[None, :, :]
        else:
            if arr.ndim == 1:
                side = math.isqrt(arr.size)
                if side < 1 or side * side != arr.size:
                    raise ValueError(
                        f"vetor achatado na linha {idx} (tamanho {arr.size}) não é quadrado; "
                        "informe image_shape=(C, H, W)"
                    )
                arr = arr.reshape(1, side, side)
            elif arr.ndim == 2:
                arr = arr[None, :, :]
            elif arr.ndim != 3:
                raise ValueError(
                    f"imagem na linha {idx} deve ser 1D, 2D ou 3D; recebeu shape {arr.shape}"
                )
        chw = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
        if expected_chw is None:
            expected_chw = chw
        elif chw != expected_chw:
            raise ValueError(
                f"todas as imagens devem ter o mesmo shape; esperado {expected_chw}, "
                f"recebeu {chw} na linha {idx}"
            )
        images.append(arr)

    x_nchw = np.stack(images, axis=0).astype(dt, copy=False)
    if normalize_255:
        x_nchw = (x_nchw / 255.0).astype(dt, copy=False)

    if label_col is None:
        return TensorDataset(x_nchw)

    raw_y = _col_to_numpy(df, label_col)
    for val in raw_y.tolist():
        if _is_missing(val):
            raise ValueError("label_col não pode conter valores ausentes")
    y_arr = _to_int_array(raw_y, ValueError, "rótulos de imagem").reshape(-1)
    return TensorDataset(x_nchw, y_arr)


# =========================================== 4. GNN e Aprendizado Geométrico 3D


def graph_from_dataframes(
    nodes_df: Any,
    edges_df: Any,
    *,
    src_col: str = "src",
    dst_col: str = "dst",
    feature_cols: Optional[Sequence[str]] = None,
    coord_cols: Optional[Sequence[str]] = None,
    label_col: Optional[str] = None,
    edge_attr_cols: Sequence[str] = (),
    node_id_col: Optional[str] = None,
    undirected: bool = False,
    dtype: Optional[Any] = None,
) -> Dict[str, Any]:
    """Monta dicionário de grafo compatível com GNN/EGNN a partir de tabelas de nós e arestas.

    Mapeia IDs arbitrários de nós para ``0..N-1`` em ``node_id_map``, valida todas as
    extremidades de ``edges_df``, constrói ``x (N, F)``, ``edge_index (2, E)`` em
    ``int64`` (duplicando arestas reversas quando ``undirected=True``) e campos
    opcionais ``coords (N, D)``, ``edge_attr (E, E_dim)`` e ``y (N,)``.
    """
    node_cols = _validate_dataframe(nodes_df)
    edge_cols = _validate_dataframe(edges_df)
    n_nodes = _df_len(nodes_df)
    n_edges = _df_len(edges_df)
    if n_nodes < 1:
        raise ValueError("nodes_df não pode estar vazio")

    for col in (src_col, dst_col):
        if col not in edge_cols:
            raise ValueError(f"coluna de aresta ausente em edges_df: {col!r}")
    e_attr_list = list(edge_attr_cols)
    for col in e_attr_list:
        if col not in edge_cols:
            raise ValueError(f"coluna de atributo de aresta ausente em edges_df: {col!r}")

    if node_id_col is not None:
        if node_id_col not in node_cols:
            raise ValueError(f"node_id_col ausente em nodes_df: {node_id_col!r}")
        raw_ids = _col_to_numpy(nodes_df, node_id_col).tolist()
        node_id_map: Dict[Any, int] = {}
        for idx, raw_id in enumerate(raw_ids):
            if _is_missing(raw_id):
                raise ValueError(f"node_id_col contém valor ausente na linha {idx}")
            key = _normalize_scalar(raw_id)
            if key in node_id_map:
                raise ValueError(f"node_id_col contém ID duplicado: {key!r}")
            node_id_map[key] = idx
    else:
        node_id_map = {i: i for i in range(n_nodes)}

    coord_list = list(coord_cols) if coord_cols is not None else []
    if coord_cols is not None and not coord_list:
        raise ValueError("coord_cols não pode ser uma sequência vazia")
    for col in coord_list:
        if col not in node_cols:
            raise ValueError(f"coord_col ausente em nodes_df: {col!r}")
    if label_col is not None and label_col not in node_cols:
        raise ValueError(f"label_col ausente em nodes_df: {label_col!r}")

    if feature_cols is None:
        excluded = set(coord_list)
        if node_id_col is not None:
            excluded.add(node_id_col)
        if label_col is not None:
            excluded.add(label_col)
        feat_list = [c for c in node_cols if c not in excluded]
    else:
        feat_list = list(feature_cols)
        for col in feat_list:
            if col not in node_cols:
                raise ValueError(f"feature_col ausente em nodes_df: {col!r}")
    if not feat_list and not coord_list:
        raise ValueError("nenhuma coluna de feature ou coordenada disponível em nodes_df")

    dt = np.dtype(get_default_dtype() if dtype is None else dtype)
    if feat_list:
        feat_blocks = [_extract_float_col(nodes_df, c) for c in feat_list]
        x = np.column_stack(feat_blocks).astype(dt, copy=False)
        if not np.isfinite(x).all():
            raise ValueError("feature_cols contém NaN ou infinito")
    else:
        x = np.zeros((n_nodes, 0), dtype=dt)

    coords: Optional[np.ndarray] = None
    if coord_list:
        coord_blocks = [_extract_float_col(nodes_df, c) for c in coord_list]
        coords = np.column_stack(coord_blocks).astype(dt, copy=False)
        if not np.isfinite(coords).all():
            raise ValueError("coord_cols contém NaN ou infinito")

    y: Optional[np.ndarray] = None
    if label_col is not None:
        raw_y = _col_to_numpy(nodes_df, label_col)
        for val in raw_y.tolist():
            if _is_missing(val):
                raise ValueError("label_col contém valor ausente")
        y = _to_int_array(raw_y, ValueError, "rótulos de nós").reshape(-1)

    edge_attr: Optional[np.ndarray] = None
    if n_edges == 0:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        if e_attr_list:
            edge_attr = np.zeros((0, len(e_attr_list)), dtype=dt)
    else:
        src_raw = _col_to_numpy(edges_df, src_col).tolist()
        dst_raw = _col_to_numpy(edges_df, dst_col).tolist()
        mapped_src: List[int] = []
        mapped_dst: List[int] = []
        for idx, (s_val, d_val) in enumerate(zip(src_raw, dst_raw)):
            if _is_missing(s_val) or _is_missing(d_val):
                raise ValueError(f"aresta na linha {idx} contém extremidade ausente")
            s_key = _normalize_scalar(s_val)
            d_key = _normalize_scalar(d_val)
            if s_key not in node_id_map:
                raise ValueError(f"origem da aresta {s_key!r} não existe em node_id_map")
            if d_key not in node_id_map:
                raise ValueError(f"destino da aresta {d_key!r} não existe em node_id_map")
            mapped_src.append(node_id_map[s_key])
            mapped_dst.append(node_id_map[d_key])

        src_arr = np.asarray(mapped_src, dtype=np.int64)
        dst_arr = np.asarray(mapped_dst, dtype=np.int64)
        if e_attr_list:
            e_blocks = [_extract_float_col(edges_df, c) for c in e_attr_list]
            edge_attr = np.column_stack(e_blocks).astype(dt, copy=False)
            if not np.isfinite(edge_attr).all():
                raise ValueError("edge_attr_cols contém NaN ou infinito")

        if undirected:
            full_src = np.concatenate([src_arr, dst_arr])
            full_dst = np.concatenate([dst_arr, src_arr])
            edge_index = np.stack([full_src, full_dst], axis=0)
            if edge_attr is not None:
                edge_attr = np.concatenate([edge_attr, edge_attr], axis=0)
        else:
            edge_index = np.stack([src_arr, dst_arr], axis=0)

    return {
        "x": x,
        "edge_index": edge_index,
        "coords": coords,
        "edge_attr": edge_attr,
        "y": y,
        "node_id_map": node_id_map,
    }


def graph_to_torch_dict(
    graph_dict: Mapping[str, Any],
    *,
    device: Optional[str] = None,
    torch_module: Any = None,
) -> Dict[str, Any]:
    """Converte um dicionário de grafo NumPy/MiniTorch em dicionário de tensores PyTorch/PyG.

    Preserva ``int64`` em ``edge_index`` e ``y`` (com ``requires_grad=False``) e
    mantém o dtype de ponto flutuante em ``x``, ``coords`` e ``edge_attr``.
    """
    if not isinstance(graph_dict, Mapping):
        raise TypeError("graph_dict deve ser um mapeamento compatível")
    torch = _require_torch(torch_module)

    out: Dict[str, Any] = {}
    for key in ("x", "coords", "edge_attr"):
        val = graph_dict.get(key)
        if val is None:
            continue
        arr = _to_numpy(val)
        float_dt = arr.dtype if arr.dtype.kind == "f" else get_default_dtype()
        req = bool(val.requires_grad) if isinstance(val, Tensor) else False
        out[key] = to_torch_tensor(
            val,
            device=device,
            dtype=float_dt,
            requires_grad=req,
            torch_module=torch,
        )

    for key in ("edge_index", "y"):
        val = graph_dict.get(key)
        if val is None:
            continue
        int_arr = _to_int_array(_to_numpy(val), ValueError, key)
        out[key] = to_torch_tensor(
            int_arr,
            device=device,
            dtype=np.int64,
            requires_grad=False,
            torch_module=torch,
        )

    return out


def pointcloud_dataframe_to_tensor(
    df: Any,
    *,
    cloud_id_col: str = "cloud_id",
    coord_cols: Sequence[str] = ("x", "y", "z"),
    label_col: Optional[str] = None,
    dtype: Optional[Any] = None,
) -> Dict[str, Any]:
    """Agrupa pontos 3D de um DataFrame por ``cloud_id_col`` em tensor ``(B, N, D)``.

    Verifica contagem idêntica de pontos por nuvem (e consistência de rótulos quando
    ``label_col`` é informado), retornando ``{"points", "labels", "cloud_ids"}`` pronto
    para ``PointNetClassifier``, ``DeepSets`` e ``chamfer_distance``.
    """
    all_cols = _validate_dataframe(df)
    n_rows = _df_len(df)
    if n_rows < 1:
        raise ValueError("DataFrame de nuvens de pontos não pode estar vazio")
    if cloud_id_col not in all_cols:
        raise ValueError(f"cloud_id_col ausente no DataFrame: {cloud_id_col!r}")
    coords = list(coord_cols)
    if not coords:
        raise ValueError("coord_cols não pode ser vazio")
    for col in coords:
        if col not in all_cols:
            raise ValueError(f"coord_col ausente no DataFrame: {col!r}")
    if label_col is not None and label_col not in all_cols:
        raise ValueError(f"label_col ausente no DataFrame: {label_col!r}")

    dt = np.dtype(get_default_dtype() if dtype is None else dtype)
    coord_mat = np.column_stack([_extract_float_col(df, c) for c in coords]).astype(
        dt, copy=False
    )
    if not np.isfinite(coord_mat).all():
        raise ValueError("coord_cols contém NaN ou infinito")

    raw_cids = _col_to_numpy(df, cloud_id_col).tolist()
    groups: Dict[Any, List[int]] = {}
    for row_idx, raw_cid in enumerate(raw_cids):
        if _is_missing(raw_cid):
            raise ValueError(f"cloud_id_col contém valor ausente na linha {row_idx}")
        cid = _normalize_scalar(raw_cid)
        groups.setdefault(cid, []).append(row_idx)

    counts = {len(idxs) for idxs in groups.values()}
    if len(counts) != 1:
        raise ValueError(
            "todas as nuvens devem ter o mesmo número de pontos; "
            f"recebeu contagens {sorted(counts)}"
        )

    cloud_ids = list(groups.keys())
    points = np.stack([coord_mat[groups[cid]] for cid in cloud_ids], axis=0).astype(
        dt, copy=False
    )

    labels: Optional[np.ndarray] = None
    if label_col is not None:
        raw_labels = _col_to_numpy(df, label_col)
        raw_lbl_list = raw_labels.tolist()
        cloud_labels: List[Any] = []
        for cid in cloud_ids:
            vals = [_normalize_scalar(raw_lbl_list[i]) for i in groups[cid]]
            if any(_is_missing(v) for v in vals):
                raise ValueError(f"rótulo ausente na nuvem {cid!r}")
            first = vals[0]
            if any(v != first for v in vals[1:]):
                raise ValueError(f"rótulos inconsistentes dentro da nuvem {cid!r}")
            cloud_labels.append(first)
        lbl_arr = np.asarray(cloud_labels)
        if lbl_arr.dtype.kind in "iu":
            labels = lbl_arr.astype(np.int64)
        else:
            lbl_f = lbl_arr.astype(np.float64)
            if np.all(np.isfinite(lbl_f) & (lbl_f == np.floor(lbl_f))):
                labels = lbl_f.astype(np.int64)
            else:
                labels = lbl_f.astype(dt, copy=False)

    return {
        "points": points,
        "labels": labels,
        "cloud_ids": cloud_ids,
    }


# ========================================== 5. Flow Matching, Neural ODEs e PINNs


def ode_trajectory_to_dataframe(
    t_grid: Sequence[float],
    trajectory: Any,
    *,
    state_names: Optional[Sequence[str]] = None,
    sample_idx: int = 0,
    pandas_module: Any = None,
) -> Any:
    """Converte uma trajetória de ODE ``(T, D)`` ou ``(T, B, D)`` em DataFrame tabular.

    Seleciona a amostra ``sample_idx`` quando há eixo de lote e devolve colunas
    ``["t", state_0, state_1, ...]`` (ou nomes definidos em ``state_names``).
    """
    pd = _require_pandas(pandas_module)
    if isinstance(sample_idx, (bool, np.bool_)) or not isinstance(sample_idx, (int, np.integer)):
        raise TypeError("sample_idx deve ser um inteiro")

    t_arr = np.asarray(list(t_grid), dtype=np.float64).reshape(-1)
    traj = _to_numpy(trajectory, dtype=np.float64)
    if traj.ndim == 1:
        if int(sample_idx) != 0:
            raise IndexError(f"sample_idx={sample_idx} inválido para trajetória 1D")
        mat = traj.reshape(-1, 1)
    elif traj.ndim == 2:
        if int(sample_idx) != 0:
            raise IndexError(f"sample_idx={sample_idx} inválido para trajetória 2D sem lote")
        mat = traj
    elif traj.ndim == 3:
        bsz = traj.shape[1]
        if not (-bsz <= int(sample_idx) < bsz):
            raise IndexError(f"sample_idx={sample_idx} fora do intervalo para lote {bsz}")
        mat = traj[:, int(sample_idx), :]
    else:
        raise ValueError(f"trajectory deve ser 1D, 2D ou 3D; recebeu shape {traj.shape}")

    if mat.shape[0] != t_arr.shape[0]:
        raise ValueError(
            f"comprimento de t_grid ({t_arr.shape[0]}) difere da trajetória ({mat.shape[0]})"
        )

    n_dims = mat.shape[1]
    if state_names is None:
        names = [f"state_{i}" for i in range(n_dims)]
    else:
        names = [str(n) for n in state_names]
        if len(names) != n_dims:
            raise ValueError(f"state_names deve ter {n_dims} nomes; recebeu {len(names)}")
        if "t" in names or len(set(names)) != n_dims:
            raise ValueError("state_names não pode conter 't' nem duplicatas")

    data: Dict[str, List[float]] = {"t": [float(v) for v in t_arr.tolist()]}
    for j, cname in enumerate(names):
        data[cname] = [float(v) for v in mat[:, j].tolist()]
    return pd.DataFrame(data)


def pinn_solution_to_dataframe(
    model: Any,
    x_points: Any,
    *,
    exact_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    coord_names: Optional[Sequence[str]] = None,
    pandas_module: Any = None,
) -> Any:
    """Avalia ``model.forward_jet`` sob ``no_grad()`` e exporta campo e derivadas para DataFrame.

    Exporta coordenadas, ``u``, primeiras derivadas ``du_dx_*``, segundas derivadas
    ``d2u_dx2_*``, ``laplacian`` e, quando ``exact_fn`` é fornecida, ``exact`` e
    ``abs_error``.
    """
    if not callable(getattr(model, "forward_jet", None)):
        raise TypeError("model deve implementar forward_jet(x)")
    pd = _require_pandas(pandas_module)

    x_arr = _to_numpy(x_points)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)
    elif x_arr.ndim != 2:
        raise ValueError(f"x_points deve ser 1D ou 2D; recebeu shape {x_arr.shape}")
    if x_arr.shape[0] < 1:
        raise ValueError("x_points não pode estar vazio")

    n_pts, n_dims = x_arr.shape
    if coord_names is None:
        c_names = [f"x{i}" for i in range(n_dims)]
        deriv_suffixes = [str(i) for i in range(n_dims)]
    else:
        c_names = [str(n) for n in coord_names]
        if len(c_names) != n_dims or len(set(c_names)) != n_dims:
            raise ValueError(f"coord_names deve conter {n_dims} nomes únicos")
        deriv_suffixes = list(c_names)

    model_dtype = get_default_dtype()
    layers = getattr(model, "layers", None)
    if layers and hasattr(layers[0], "weight"):
        model_dtype = layers[0].weight.data.dtype
    x_eval = x_arr.astype(model_dtype, copy=False)

    with no_grad():
        u_t, du_t, d2u_t = model.forward_jet(Tensor(x_eval.copy(), dtype=model_dtype))

    u_arr = np.asarray(u_t.data, dtype=np.float64)
    du_arr = np.asarray(du_t.data, dtype=np.float64)
    d2u_arr = np.asarray(d2u_t.data, dtype=np.float64)
    lap_arr = d2u_arr.sum(axis=1)
    n_out = u_arr.shape[1]

    data: Dict[str, List[float]] = {}
    x_f64 = x_arr.astype(np.float64, copy=False)
    for d_idx, cname in enumerate(c_names):
        data[cname] = [float(v) for v in x_f64[:, d_idx].tolist()]

    if n_out == 1:
        data["u"] = [float(v) for v in u_arr[:, 0].tolist()]
        for d_idx, suf in enumerate(deriv_suffixes):
            data[f"du_dx_{suf}"] = [float(v) for v in du_arr[:, d_idx, 0].tolist()]
            data[f"d2u_dx2_{suf}"] = [float(v) for v in d2u_arr[:, d_idx, 0].tolist()]
        data["laplacian"] = [float(v) for v in lap_arr[:, 0].tolist()]
        if exact_fn is not None:
            ex = _to_numpy(exact_fn(x_f64), dtype=np.float64).reshape(n_pts, -1)
            if ex.shape != (n_pts, 1):
                raise ValueError(
                    f"exact_fn retornou shape incompatível {ex.shape}; esperado ({n_pts}, 1)"
                )
            err = np.abs(u_arr[:, 0] - ex[:, 0])
            data["exact"] = [float(v) for v in ex[:, 0].tolist()]
            data["abs_error"] = [float(v) for v in err.tolist()]
    else:
        for m in range(n_out):
            data[f"u_{m}"] = [float(v) for v in u_arr[:, m].tolist()]
            for d_idx, suf in enumerate(deriv_suffixes):
                data[f"du_{m}_dx_{suf}"] = [float(v) for v in du_arr[:, d_idx, m].tolist()]
                data[f"d2u_{m}_dx2_{suf}"] = [float(v) for v in d2u_arr[:, d_idx, m].tolist()]
            data[f"laplacian_{m}"] = [float(v) for v in lap_arr[:, m].tolist()]
        if exact_fn is not None:
            ex = _to_numpy(exact_fn(x_f64), dtype=np.float64).reshape(n_pts, n_out)
            for m in range(n_out):
                err = np.abs(u_arr[:, m] - ex[:, m])
                data[f"exact_{m}"] = [float(v) for v in ex[:, m].tolist()]
                data[f"abs_error_{m}"] = [float(v) for v in err.tolist()]

    return pd.DataFrame(data)


def verify_pinn_jet_vs_torch_autograd(
    pinn_model: Any,
    x_points: Any,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    torch_module: Any = None,
) -> Dict[str, Any]:
    """Compara o jato analítico ``forward_jet`` de ``SIREN``/``PINNNet`` com ``torch.autograd``.

    Reconstrói o forward exato da rede em PyTorch usando os mesmos pesos e ativações,
    calcula ``u``, ``du/dx`` e ``d²u/dx²`` via ``torch.autograd.grad(..., create_graph=True)``
    e retorna ``{"passed", "max_u_diff", "max_du_diff", "max_d2u_diff"}``.
    """
    required_attrs = ("layers", "activation", "first_omega_0", "hidden_omega_0", "forward_jet")
    if any(not hasattr(pinn_model, attr) for attr in required_attrs):
        raise TypeError("pinn_model deve ser uma instância compatível com SIREN/PINNNet")
    layers = list(pinn_model.layers)
    if not layers:
        raise ValueError("pinn_model.layers não pode estar vazio")
    activation = str(pinn_model.activation)
    if activation not in ("sine", "tanh"):
        raise ValueError(f"ativação não suportada em pinn_model: {activation!r}")

    torch = _require_torch(torch_module)
    weight_dtype = layers[0].weight.data.dtype

    x_arr = _to_numpy(x_points)
    in_features = int(getattr(pinn_model, "in_features", layers[0].weight.shape[1]))
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, in_features)
    if x_arr.ndim != 2 or x_arr.shape[1] != in_features:
        raise ValueError(f"x_points deve ter shape (N, {in_features}); recebeu {x_arr.shape}")
    x_eval = x_arr.astype(weight_dtype, copy=True)

    with no_grad():
        mt_u, mt_du, mt_d2u = pinn_model.forward_jet(Tensor(x_eval.copy(), dtype=weight_dtype))
    mt_u_arr = np.asarray(mt_u.data, dtype=np.float64)
    mt_du_arr = np.asarray(mt_du.data, dtype=np.float64)
    mt_d2u_arr = np.asarray(mt_d2u.data, dtype=np.float64)

    x_th = to_torch_tensor(x_eval.copy(), requires_grad=True, torch_module=torch)
    th_f = getattr(getattr(torch, "nn", None), "functional", None)
    use_f_linear = th_f is not None and callable(getattr(th_f, "linear", None))

    h = x_th
    n_layers = len(layers)
    for idx, layer in enumerate(layers):
        w_th = to_torch_tensor(
            layer.weight.data.copy(), requires_grad=False, torch_module=torch
        )
        b_th = (
            to_torch_tensor(layer.bias.data.copy(), requires_grad=False, torch_module=torch)
            if layer.bias is not None
            else None
        )
        if use_f_linear:
            z = th_f.linear(h, w_th, b_th)
        else:
            z = h @ w_th.T
            if b_th is not None:
                z = z + b_th
        if idx < n_layers - 1:
            if activation == "sine":
                omega = (
                    float(pinn_model.first_omega_0)
                    if idx == 0
                    else float(pinn_model.hidden_omega_0)
                )
                h = torch.sin(z * omega)
            else:
                h = torch.tanh(z)
        else:
            h = z

    u_th = h
    n_pts, n_out = mt_u_arr.shape
    th_u_arr = np.asarray(_torch_tensor_to_numpy(u_th), dtype=np.float64)
    th_du_arr = np.zeros((n_pts, in_features, n_out), dtype=np.float64)
    th_d2u_arr = np.zeros((n_pts, in_features, n_out), dtype=np.float64)

    for m in range(n_out):
        grad1 = torch.autograd.grad(
            u_th[:, m].sum(), x_th, create_graph=True, retain_graph=True
        )[0]
        th_du_arr[:, :, m] = np.asarray(_torch_tensor_to_numpy(grad1), dtype=np.float64)
        if bool(getattr(grad1, "requires_grad", False)):
            for d_idx in range(in_features):
                grad2_res = torch.autograd.grad(
                    grad1[:, d_idx].sum(),
                    x_th,
                    retain_graph=True,
                    allow_unused=True,
                )[0]
                if grad2_res is not None:
                    g2_arr = np.asarray(_torch_tensor_to_numpy(grad2_res), dtype=np.float64)
                    th_d2u_arr[:, d_idx, m] = g2_arr[:, d_idx]

    max_u_diff = float(np.max(np.abs(mt_u_arr - th_u_arr))) if mt_u_arr.size else 0.0
    max_du_diff = float(np.max(np.abs(mt_du_arr - th_du_arr))) if mt_du_arr.size else 0.0
    max_d2u_diff = float(np.max(np.abs(mt_d2u_arr - th_d2u_arr))) if mt_d2u_arr.size else 0.0
    passed = bool(
        np.allclose(mt_u_arr, th_u_arr, atol=atol, rtol=rtol)
        and np.allclose(mt_du_arr, th_du_arr, atol=atol, rtol=rtol)
        and np.allclose(mt_d2u_arr, th_d2u_arr, atol=atol, rtol=rtol)
    )
    return {
        "passed": passed,
        "max_u_diff": max_u_diff,
        "max_du_diff": max_du_diff,
        "max_d2u_diff": max_d2u_diff,
    }


# =========================================================== 6. Séries Temporais


def forecast_to_dataframe(
    actual: Any,
    pred: Any,
    *,
    lower: Optional[Any] = None,
    upper: Optional[Any] = None,
    timestamps: Optional[Sequence[Any]] = None,
    channel_names: Optional[Sequence[str]] = None,
    pandas_module: Any = None,
) -> Any:
    """Exporta previsões de séries temporais ``(L, C)`` ou ``(B, L, C)`` para DataFrame longo.

    Achata os eixos ``(sample_idx, step, channel)`` registrando ``actual``, ``pred``,
    ``error = pred - actual``, ``abs_error`` e, quando fornecidos, ``timestamp``,
    ``lower``, ``upper`` e o indicador de cobertura intervalar ``covered``.
    """
    pd = _require_pandas(pandas_module)
    act_raw = _to_numpy(actual, dtype=np.float64)
    prd_raw = _to_numpy(pred, dtype=np.float64)
    if act_raw.shape != prd_raw.shape:
        raise ValueError(
            f"actual e pred devem ter o mesmo shape: {act_raw.shape} vs {prd_raw.shape}"
        )
    orig_shape = act_raw.shape

    if act_raw.ndim == 1:
        act = act_raw.reshape(1, -1, 1)
        prd = prd_raw.reshape(1, -1, 1)
    elif act_raw.ndim == 2:
        act = act_raw[None, :, :]
        prd = prd_raw[None, :, :]
    elif act_raw.ndim == 3:
        act = act_raw
        prd = prd_raw
    else:
        raise ValueError(f"actual e pred devem ser 1D, 2D ou 3D; recebeu shape {orig_shape}")

    bsz, horizon, n_ch = act.shape
    lo_arr: Optional[np.ndarray] = None
    hi_arr: Optional[np.ndarray] = None
    if lower is not None:
        lo_raw = _to_numpy(lower, dtype=np.float64)
        if lo_raw.shape != orig_shape:
            raise ValueError(f"lower deve ter shape {orig_shape}; recebeu {lo_raw.shape}")
        lo_arr = lo_raw.reshape(bsz, horizon, n_ch)
    if upper is not None:
        hi_raw = _to_numpy(upper, dtype=np.float64)
        if hi_raw.shape != orig_shape:
            raise ValueError(f"upper deve ter shape {orig_shape}; recebeu {hi_raw.shape}")
        hi_arr = hi_raw.reshape(bsz, horizon, n_ch)

    if channel_names is None:
        ch_names = [f"channel_{c}" for c in range(n_ch)]
    else:
        ch_names = [str(name) for name in channel_names]
        if len(ch_names) != n_ch:
            raise ValueError(
                f"channel_names deve ter {n_ch} nomes; recebeu {len(ch_names)}"
            )

    ts_list: Optional[List[Any]] = None
    ts_mode = ""
    if timestamps is not None:
        ts_list = list(timestamps)
        if len(ts_list) == horizon:
            ts_mode = "per_step"
        elif len(ts_list) == bsz * horizon:
            ts_mode = "flat"
        else:
            raise ValueError(
                f"timestamps deve ter tamanho {horizon} ou {bsz * horizon}; recebeu {len(ts_list)}"
            )

    sample_col: List[int] = []
    step_col: List[int] = []
    ts_col: List[Any] = []
    ch_col: List[str] = []
    act_col: List[float] = []
    prd_col: List[float] = []
    err_col: List[float] = []
    abs_err_col: List[float] = []
    lo_col: List[float] = []
    hi_col: List[float] = []
    cov_col: List[bool] = []

    for b in range(bsz):
        for s in range(horizon):
            ts_val = (
                ts_list[s]
                if ts_mode == "per_step"
                else (ts_list[b * horizon + s] if ts_mode == "flat" else None)
            )
            for c in range(n_ch):
                a_v = float(act[b, s, c])
                p_v = float(prd[b, s, c])
                err = p_v - a_v
                sample_col.append(b)
                step_col.append(s)
                if ts_list is not None:
                    ts_col.append(ts_val)
                ch_col.append(ch_names[c])
                act_col.append(a_v)
                prd_col.append(p_v)
                err_col.append(err)
                abs_err_col.append(abs(err))
                if lo_arr is not None:
                    lo_col.append(float(lo_arr[b, s, c]))
                if hi_arr is not None:
                    hi_col.append(float(hi_arr[b, s, c]))
                if lo_arr is not None and hi_arr is not None:
                    cov_col.append(bool(lo_arr[b, s, c] <= a_v <= hi_arr[b, s, c]))

    data: Dict[str, List[Any]] = {
        "sample_idx": sample_col,
        "step": step_col,
    }
    if ts_list is not None:
        data["timestamp"] = ts_col
    data["channel"] = ch_col
    data["actual"] = act_col
    data["pred"] = prd_col
    data["error"] = err_col
    data["abs_error"] = abs_err_col
    if lo_arr is not None:
        data["lower"] = lo_col
    if hi_arr is not None:
        data["upper"] = hi_col
    if lo_arr is not None and hi_arr is not None:
        data["covered"] = cov_col
    return pd.DataFrame(data)


# ===================================== 7. Otimizadores Modernos e Quantização int8


def compare_optimizers_to_dataframe(
    loss_fn_factory: Callable[[List[Tensor]], Tensor],
    param_shapes: Sequence[Tuple[int, ...]],
    optimizer_factories: Mapping[str, Callable[[List[Tensor]], Any]],
    *,
    steps: int = 20,
    seed: int = 0,
    pandas_module: Any = None,
) -> Any:
    """Compara múltiplos otimizadores a partir dos mesmos pesos iniciais em um DataFrame.

    Inicializa tensores com ``seed`` fixo, clona os mesmos parâmetros iniciais para cada
    otimizador em ``optimizer_factories`` (como ``Muon``, ``SophiaG``, ``SignSGD``,
    ``AdamW`` e ``Adafactor``) e registra por passo ``optimizer``, ``step``, ``loss``,
    ``grad_norm`` e ``step_ms``.
    """
    if not callable(loss_fn_factory):
        raise TypeError("loss_fn_factory deve ser callable")
    if not isinstance(optimizer_factories, Mapping) or not optimizer_factories:
        raise ValueError("optimizer_factories deve ser um mapeamento não vazio")
    shapes = [tuple(_check_positive_int(d, "dimensão") for d in shp) for shp in param_shapes]
    if not shapes:
        raise ValueError("param_shapes não pode estar vazio")
    n_steps = _check_positive_int(steps, "steps")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed deve ser um inteiro")
    pd = _require_pandas(pandas_module)

    rng = np.random.default_rng(int(seed))
    dtype = get_default_dtype()
    init_arrays = [rng.standard_normal(shp).astype(dtype) for shp in shapes]

    opt_col: List[str] = []
    step_col: List[int] = []
    loss_col: List[float] = []
    gnorm_col: List[float] = []
    ms_col: List[float] = []

    for opt_name, factory in optimizer_factories.items():
        if not callable(factory):
            raise TypeError(f"fábrica de otimizador para {opt_name!r} deve ser callable")
        params = [Tensor(arr.copy(), requires_grad=True, dtype=arr.dtype) for arr in init_arrays]
        opt = factory(params)
        bound_loss_fn: Optional[Callable[[], Tensor]] = None

        def _make_direct_loss(ps: List[Tensor]) -> Callable[[], Tensor]:
            def _call() -> Tensor:
                return loss_fn_factory(ps)

            return _call

        for step_idx in range(1, n_steps + 1):
            t0 = time.perf_counter()
            opt.zero_grad()
            if bound_loss_fn is None:
                first_res = loss_fn_factory(params)
                if callable(first_res) and not isinstance(first_res, Tensor):
                    bound_loss_fn = first_res
                    loss_t = bound_loss_fn()
                else:
                    loss_t = first_res
                    bound_loss_fn = _make_direct_loss(params)
            else:
                loss_t = bound_loss_fn()

            if not isinstance(loss_t, Tensor):
                raise TypeError("loss_fn_factory deve produzir um minitorch.Tensor escalar")
            loss_t.backward()

            sq_norm = 0.0
            for p in params:
                if p.grad is not None:
                    g = np.asarray(p.grad, dtype=np.float64)
                    sq_norm += float(np.sum(g * g))
            grad_norm = math.sqrt(sq_norm)
            opt.step()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            loss_val = (
                float(loss_t.item())
                if loss_t.data.size == 1
                else float(np.mean(loss_t.data))
            )
            opt_col.append(str(opt_name))
            step_col.append(step_idx)
            loss_col.append(loss_val)
            gnorm_col.append(grad_norm)
            ms_col.append(elapsed_ms)

    return pd.DataFrame(
        {
            "optimizer": opt_col,
            "step": step_col,
            "loss": loss_col,
            "grad_norm": gnorm_col,
            "step_ms": ms_col,
        }
    )


def quantization_report_to_dataframe(
    float_model: Any,
    quant_model: Any,
    sample_x: Any,
    *,
    pandas_module: Any = None,
) -> Any:
    """Compara tamanho e fidelidade numérica entre modelo float e quantizado ``int8``.

    Retorna DataFrame estruturado com ``float_bytes``, ``quant_bytes``,
    ``compression_ratio``, ``max_abs_diff``, ``mean_abs_diff``,
    ``cosine_similarity`` e ``argmax_agreement``.
    """
    pd = _require_pandas(pandas_module)
    float_bytes = int(model_size_bytes(float_model))
    quant_bytes = int(model_size_bytes(quant_model))
    compression_ratio = (
        float(float_bytes / quant_bytes) if quant_bytes > 0 else float("inf")
    )

    x_tensor = (
        sample_x
        if isinstance(sample_x, Tensor)
        else Tensor(_to_numpy(sample_x), requires_grad=False)
    )
    f_modes = _snapshot_training_modes(float_model)
    q_modes = _snapshot_training_modes(quant_model)
    try:
        if hasattr(float_model, "eval") and callable(float_model.eval):
            float_model.eval()
        if hasattr(quant_model, "eval") and callable(quant_model.eval):
            quant_model.eval()
        with no_grad():
            y_float = _to_numpy(float_model(x_tensor), dtype=np.float64)
            y_quant = _to_numpy(quant_model(x_tensor), dtype=np.float64)
    finally:
        _restore_training_modes(f_modes)
        _restore_training_modes(q_modes)

    if y_float.shape != y_quant.shape:
        raise ValueError(
            f"saídas incompatíveis entre modelos: {y_float.shape} vs {y_quant.shape}"
        )

    diff = np.abs(y_float - y_quant)
    max_abs = float(np.max(diff)) if diff.size else 0.0
    mean_abs = float(np.mean(diff)) if diff.size else 0.0

    a_flat = y_float.ravel()
    b_flat = y_quant.ravel()
    na = float(np.linalg.norm(a_flat))
    nb = float(np.linalg.norm(b_flat))
    if na > 0.0 and nb > 0.0:
        cos_sim = float(np.dot(a_flat, b_flat) / (na * nb))
    elif na == 0.0 and nb == 0.0:
        cos_sim = 1.0
    else:
        cos_sim = 0.0

    if y_float.ndim >= 2:
        argmax_agree = float(np.mean(np.argmax(y_float, axis=-1) == np.argmax(y_quant, axis=-1)))
    elif y_float.ndim == 1 and y_float.size > 0:
        argmax_agree = float(int(np.argmax(y_float) == np.argmax(y_quant)))
    else:
        argmax_agree = 1.0

    return pd.DataFrame(
        {
            "float_bytes": [float_bytes],
            "quant_bytes": [quant_bytes],
            "compression_ratio": [compression_ratio],
            "max_abs_diff": [max_abs],
            "mean_abs_diff": [mean_abs],
            "cosine_similarity": [cos_sim],
            "argmax_agreement": [argmax_agree],
        }
    )


# =================== 8. RL, Predição Conforme e Otimização Bayesiana


def rl_rollout_to_dataframe(
    obs: Any,
    actions: Any,
    rewards: Any,
    dones: Any,
    *,
    values: Optional[Any] = None,
    log_probs: Optional[Any] = None,
    advantages: Optional[Any] = None,
    returns: Optional[Any] = None,
    pandas_module: Any = None,
) -> Any:
    """Exporta transições de rollout de RL com fronteiras de episódio e retorno acumulado.

    Gera colunas ``step``, ``episode``, ``action``, ``reward``, ``done`` e
    ``cum_episode_return``, além das colunas opcionais ``value``, ``log_prob``,
    ``advantage`` e ``return_target``.
    """
    pd = _require_pandas(pandas_module)
    obs_arr = _to_numpy(obs)
    act_arr = _to_numpy(actions)
    rew_arr = _to_numpy(rewards, dtype=np.float64).reshape(-1)
    done_arr = _to_numpy(dones).astype(bool).reshape(-1)

    if obs_arr.ndim < 1 or act_arr.ndim < 1:
        raise ValueError("obs e actions devem ter ao menos 1 dimensão")
    n_steps = int(rew_arr.shape[0])
    if obs_arr.shape[0] != n_steps or act_arr.shape[0] != n_steps or done_arr.shape[0] != n_steps:
        raise ValueError(
            "obs, actions, rewards e dones devem ter o mesmo número de passos: "
            f"obs={obs_arr.shape[0]}, actions={act_arr.shape[0]}, "
            f"rewards={n_steps}, dones={done_arr.shape[0]}"
        )
    if not np.isfinite(rew_arr).all():
        raise ValueError("rewards deve conter apenas valores finitos")

    episodes: List[int] = []
    cum_returns: List[float] = []
    ep_idx = 0
    running = 0.0
    for t in range(n_steps):
        episodes.append(ep_idx)
        running += float(rew_arr[t])
        cum_returns.append(running)
        if bool(done_arr[t]):
            ep_idx += 1
            running = 0.0

    if act_arr.ndim == 1:
        action_col: List[Any] = [_normalize_scalar(v) for v in act_arr.tolist()]
    else:
        action_col = [row.tolist() for row in act_arr]

    data: Dict[str, List[Any]] = {
        "step": list(range(n_steps)),
        "episode": episodes,
        "action": action_col,
        "reward": [float(v) for v in rew_arr.tolist()],
        "done": [bool(v) for v in done_arr.tolist()],
        "cum_episode_return": cum_returns,
    }

    optional_specs = (
        (values, "value"),
        (log_probs, "log_prob"),
        (advantages, "advantage"),
        (returns, "return_target"),
    )
    for raw_opt, col_name in optional_specs:
        if raw_opt is None:
            continue
        opt_arr = _to_numpy(raw_opt, dtype=np.float64).reshape(-1)
        if opt_arr.shape[0] != n_steps:
            raise ValueError(
                f"{col_name} tem {opt_arr.shape[0]} elementos; esperado {n_steps}"
            )
        data[col_name] = [float(v) for v in opt_arr.tolist()]

    return pd.DataFrame(data)


def conformal_audit_to_dataframe(
    probs: Any,
    y_true: Any,
    conformal: Any,
    *,
    calibrated_probs: Optional[Any] = None,
    pandas_module: Any = None,
) -> Any:
    """Exporta auditoria por amostra de predição conforme e calibração de confiança.

    Gera DataFrame com ``sample_idx``, ``y_true``, ``y_pred``, ``top1_prob``,
    ``set_size``, ``covered``, ``correct`` e, quando ``calibrated_probs`` é
    fornecido, ``calibrated_top1_prob``.
    """
    if not callable(getattr(conformal, "predict_sets", None)):
        raise TypeError("conformal deve implementar predict_sets(probs)")
    pd = _require_pandas(pandas_module)

    p_arr = _to_numpy(probs, dtype=np.float64)
    y_arr = _to_int_array(_to_numpy(y_true), ValueError, "y_true").reshape(-1)
    if p_arr.ndim != 2 or p_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"probs deve ter shape (N, K) compatível com y_true: {p_arr.shape} vs {y_arr.shape}"
        )
    n_samples, n_classes = p_arr.shape
    if n_samples > 0 and (np.any(y_arr < 0) or np.any(y_arr >= n_classes)):
        raise ValueError("y_true contém índices de classe fora do intervalo [0, K)")

    cal_top1: Optional[List[float]] = None
    if calibrated_probs is not None:
        cal_arr = _to_numpy(calibrated_probs, dtype=np.float64)
        if cal_arr.shape != p_arr.shape:
            raise ValueError(
                f"calibrated_probs deve ter shape {p_arr.shape}; recebeu {cal_arr.shape}"
            )
        cal_top1 = (
            [float(v) for v in np.max(cal_arr, axis=1).tolist()] if n_samples > 0 else []
        )

    if n_samples == 0:
        empty: Dict[str, List[Any]] = {
            "sample_idx": [],
            "y_true": [],
            "y_pred": [],
            "top1_prob": [],
            "set_size": [],
            "covered": [],
            "correct": [],
        }
        if cal_top1 is not None:
            empty["calibrated_top1_prob"] = []
        return pd.DataFrame(empty)

    sets = np.asarray(conformal.predict_sets(p_arr), dtype=bool)
    if sets.shape != p_arr.shape:
        raise ValueError(f"predict_sets retornou shape {sets.shape}; esperado {p_arr.shape}")

    y_pred = np.argmax(p_arr, axis=1)
    top1_prob = np.max(p_arr, axis=1)
    set_size = np.sum(sets, axis=1)
    covered = sets[np.arange(n_samples), y_arr]
    correct = y_pred == y_arr

    data: Dict[str, List[Any]] = {
        "sample_idx": list(range(n_samples)),
        "y_true": [int(v) for v in y_arr.tolist()],
        "y_pred": [int(v) for v in y_pred.tolist()],
        "top1_prob": [float(v) for v in top1_prob.tolist()],
        "set_size": [int(v) for v in set_size.tolist()],
        "covered": [bool(v) for v in covered.tolist()],
        "correct": [bool(v) for v in correct.tolist()],
    }
    if cal_top1 is not None:
        data["calibrated_top1_prob"] = cal_top1
    return pd.DataFrame(data)


def bayes_opt_to_dataframe(
    optimizer_or_result: Any,
    *,
    mode: str = "min",
    pandas_module: Any = None,
) -> Any:
    """Converte um ``BayesianOptimizer`` ou dicionário de ``optimize()`` em DataFrame.

    Retorna colunas ``trial``, todos os hiperparâmetros avaliados, ``score``,
    ``best_so_far`` e ``is_new_best`` de acordo com ``mode`` (``'min'`` ou ``'max'``).
    """
    if mode not in ("min", "max"):
        raise ValueError(f"mode inválido: {mode!r}; use 'min' ou 'max'")
    pd = _require_pandas(pandas_module)

    effective_mode = mode
    param_names: List[str] = []
    if isinstance(optimizer_or_result, Mapping):
        if "trials" not in optimizer_or_result:
            raise ValueError("dicionário de resultado deve conter a chave 'trials'")
        trials = list(optimizer_or_result["trials"])
    elif hasattr(optimizer_or_result, "trials"):
        trials = list(optimizer_or_result.trials)
        param_names = [str(n) for n in getattr(optimizer_or_result, "names", ())]
        opt_mode = getattr(optimizer_or_result, "mode", None)
        if opt_mode in ("min", "max") and mode == "min":
            effective_mode = str(opt_mode)
    else:
        raise TypeError("esperado BayesianOptimizer ou dicionário retornado por optimize()")

    seen_params = set(param_names)
    for tr in trials:
        if not isinstance(tr, Mapping) or "score" not in tr:
            raise ValueError("cada trial deve ser um mapeamento contendo 'params' e 'score'")
        for k in tr.get("params", {}).keys():
            ks = str(k)
            if ks not in seen_params:
                seen_params.add(ks)
                param_names.append(ks)

    data: Dict[str, List[Any]] = {"trial": []}
    for p_name in param_names:
        data[p_name] = []
    data["score"] = []
    data["best_so_far"] = []
    data["is_new_best"] = []

    best: Optional[float] = None
    for idx, tr in enumerate(trials, start=1):
        params = tr.get("params", {})
        score = float(tr["score"])
        if best is None:
            is_best = True
            best = score
        elif effective_mode == "min":
            is_best = score < best
            if is_best:
                best = score
        else:
            is_best = score > best
            if is_best:
                best = score

        data["trial"].append(idx)
        for p_name in param_names:
            data[p_name].append(params.get(p_name, None))
        data["score"].append(score)
        data["best_so_far"].append(float(best))
        data["is_new_best"].append(bool(is_best))

    return pd.DataFrame(data)
