"""Testes dos adaptadores opcionais de interoperabilidade com Pandas e PyTorch."""

from __future__ import annotations

import importlib.util
from typing import Any, Dict, List

import numpy as np
import pytest

from minitorch import Tensor, data, nn
from minitorch.interop_pandas import (
    DataFrameDataset,
    history_to_dataframe,
    report_to_dataframe,
    timeseries_from_dataframe,
)
from minitorch.interop_torch import (
    export_state_dict_to_torch,
    from_torch_tensor,
    load_torch_checkpoint,
    load_torch_state_dict,
    save_torch_checkpoint,
    to_torch_tensor,
    verify_forward_backward_parity,
)


class _FakeSeries:
    def __init__(self, values: List[Any]) -> None:
        self._values = list(values)

    def to_numpy(self) -> np.ndarray:
        return np.asarray(self._values)


class _FakeDataFrame:
    def __init__(self, cols: Any) -> None:
        if isinstance(cols, list):
            keys = list(cols[0].keys()) if cols else []
            self._data = {k: [row[k] for row in cols] for k in keys}
        else:
            self._data = {k: list(v) for k, v in cols.items()}
        self.columns = list(self._data.keys())

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, list):
            return _FakeDataFrame({k: self._data[k] for k in key})
        return _FakeSeries(self._data[key])

    def to_numpy(self) -> np.ndarray:
        return np.column_stack([np.asarray(self._data[k]) for k in self.columns])

    def sort_values(self, col: str) -> _FakeDataFrame:
        order = np.argsort(np.asarray(self._data[col]))
        return _FakeDataFrame({k: [self._data[k][i] for i in order] for k in self.columns})


class _FakePandas:
    DataFrame = _FakeDataFrame


class _FakeTorchTensor:
    def __init__(self, arr: np.ndarray, requires_grad: bool = False) -> None:
        self._arr = np.array(arr, copy=True)
        self.requires_grad = requires_grad
        self.grad: Any = None
        self._parents: List[Any] = []
        self._back: Any = None

    def is_floating_point(self) -> bool:
        return self._arr.dtype.kind == "f"

    def to(self, _device: str) -> _FakeTorchTensor:
        return self

    def detach(self) -> _FakeTorchTensor:
        return _FakeTorchTensor(self._arr, requires_grad=False)

    def requires_grad_(self, flag: bool = True) -> _FakeTorchTensor:
        self.requires_grad = flag
        return self

    def cpu(self) -> _FakeTorchTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def backward(self, grad_out: _FakeTorchTensor) -> None:
        if self._back is not None:
            self._back(grad_out._arr)


class _FakeTorch:
    def __init__(self) -> None:
        self._saved: Dict[str, Any] = {}

    @staticmethod
    def as_tensor(arr: np.ndarray) -> _FakeTorchTensor:
        return _FakeTorchTensor(np.asarray(arr))

    def save(self, obj: Any, path: str) -> None:
        self._saved[path] = obj

    def load(self, path: str, map_location: str = "cpu", weights_only: bool = True) -> Any:
        assert map_location == "cpu" and weights_only is True
        return self._saved[path]


def test_dataframe_dataset_and_dataloader_with_fake_pandas():
    df = _FakeDataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0],
            "x2": [0.5, 1.5, 2.5, 3.5],
            "cat": ["a", "b", "a", "c"],
            "y": [0, 1, 0, 1],
        }
    )
    ds = DataFrameDataset(df, feature_cols=["x1", "x2"], cat_cols=["cat"], target_col="y")
    assert len(ds) == 4 and ds.cardinalities == (3,)
    loader = data.DataLoader(ds, batch_size=2, shuffle=False)
    xb_num, xb_cat, yb = next(iter(loader))
    assert xb_num.shape == (2, 2) and xb_cat.shape == (2, 1) and yb.tolist() == [0, 1]

    # Reutilização de category_maps sem vazamento e rejeição de categoria desconhecida
    ds_val = DataFrameDataset(
        _FakeDataFrame({"x1": [5.0], "x2": [6.0], "cat": ["b"], "y": [1]}),
        feature_cols=["x1", "x2"],
        cat_cols=["cat"],
        target_col="y",
        category_maps=ds.category_maps,
    )
    assert ds_val[0][1].tolist() == [ds.category_maps["cat"]["b"]]
    with pytest.raises(ValueError, match="categoria desconhecida"):
        DataFrameDataset(
            _FakeDataFrame({"x1": [5.0], "cat": ["z"]}),
            feature_cols=["x1"],
            cat_cols=["cat"],
            category_maps=ds.category_maps,
        )


def test_timeseries_and_reports_with_fake_pandas():
    df = _FakeDataFrame(
        {"t": [3, 1, 2, 4, 5, 6], "v1": [30.0, 10.0, 20.0, 40.0, 50.0, 60.0], "v2": [3, 1, 2, 4, 5, 6]}
    )
    ts_ds = timeseries_from_dataframe(df, ["v1", "v2"], seq_len=3, pred_len=2, time_col="t")
    assert len(ts_ds) == 2
    x0, y0 = ts_ds[0]
    assert x0.shape == (3, 2) and y0.shape == (2, 2)
    assert x0[:, 0].tolist() == [10.0, 20.0, 30.0] and y0[:, 0].tolist() == [40.0, 50.0]

    hist_df = history_to_dataframe({"loss": [1.0, 0.5], "acc": [0.6, 0.9]}, pandas_module=_FakePandas)
    assert hist_df.columns == ["epoch", "loss", "acc"]
    rep_df = report_to_dataframe(
        {"trials": [{"params": {"lr": 0.01}, "score": 0.2}]}, pandas_module=_FakePandas
    )
    assert rep_df.columns == ["lr", "score"]


def test_torch_bridge_and_parity_with_fake_torch(tmp_path):
    fake_torch = _FakeTorch()
    t_mt = Tensor(np.array([1.0, -2.0, 3.0]), requires_grad=True)
    t_th = to_torch_tensor(t_mt, torch_module=fake_torch)
    assert t_th.requires_grad and np.allclose(t_th.numpy(), t_mt.data)
    t_back = from_torch_tensor(t_th)
    assert t_back.requires_grad and np.allclose(t_back.data, t_mt.data)

    lin_src = nn.Linear(3, 2, rng=np.random.default_rng(0))
    lin_dst = nn.Linear(3, 2, rng=np.random.default_rng(1))
    ckpt = tmp_path / "weights.pt"
    save_torch_checkpoint(lin_src, ckpt, torch_module=fake_torch)
    load_torch_checkpoint(lin_dst, ckpt, torch_module=fake_torch)
    assert np.allclose(lin_src.weight.data, lin_dst.weight.data)

    exported = export_state_dict_to_torch(lin_src, torch_module=fake_torch)
    load_torch_state_dict(lin_dst, exported)
    assert np.allclose(lin_src.bias.data, lin_dst.bias.data)

    def torch_square_sum(a: _FakeTorchTensor) -> _FakeTorchTensor:
        out = _FakeTorchTensor(np.sum(a._arr * a._arr))

        def _back(g: np.ndarray) -> None:
            a.grad = _FakeTorchTensor(2.0 * a._arr * g)

        out._back = _back
        return out

    report = verify_forward_backward_parity(
        lambda a: (a * a).sum(),
        torch_square_sum,
        [np.array([1.5, -2.5, 0.5])],
        torch_module=fake_torch,
    )
    assert report["passed"] and report["max_output_diff"] < 1e-12


@pytest.mark.skipif(importlib.util.find_spec("pandas") is None, reason="pandas não instalado")
def test_real_pandas_round_trip():
    import pandas as pd

    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0], "y": [0, 1, 0]})
    ds = DataFrameDataset(df, feature_cols=["a", "b"], target_col="y")
    assert len(ds) == 3
    hist_df = history_to_dataframe({"loss": [0.9, 0.4]})
    assert list(hist_df.columns) == ["epoch", "loss"]


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch não instalado")
def test_real_torch_parity_and_state_dict():
    import torch

    lin_mt = nn.Linear(4, 3, rng=np.random.default_rng(42))
    lin_th = torch.nn.Linear(4, 3, dtype=torch.float64)
    lin_th.load_state_dict(export_state_dict_to_torch(lin_mt))
    res = verify_forward_backward_parity(
        lambda x: lin_mt(x).tanh().sum(),
        lambda x: torch.tanh(lin_th(x)).sum(),
        [np.random.default_rng(0).standard_normal((2, 4))],
    )
    assert res["passed"]
