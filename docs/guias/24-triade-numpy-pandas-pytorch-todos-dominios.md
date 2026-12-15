# 24. Tríade unificada NumPy + Pandas + PyTorch em todos os domínios

Este guia apresenta a arquitetura unificada da **tríade NumPy + Pandas + PyTorch** formalizada na
[ADR 0030](../adr/0030-triade-unificada-numpy-pandas-pytorch.md) e implementada nos módulos
`minitorch.interop_hub` e `minitorch.interop_domains`, complementando o
[Guia 22 — Expansões avançadas (v11)](22-novos-modulos-v11.md) e o
[Guia 23 — Interoperabilidade opcional com Pandas e PyTorch](23-interoperabilidade-pandas-e-pytorch.md).

Pela [ADR 0001](../adr/0001-numpy-runtime.md), o núcleo do MiniTorch permanece 100% **NumPy**.
Sobre esse núcleo, **Pandas** e **PyTorch** atuam como extensões opcionais de carregamento tardio
(*lazy import*), conectando todos os **15 domínios** do framework em uma linguagem consistente de
ingestão, auditoria tabular, validação contra oráculo diferencial e exportação para produção.

---

## 1. Matriz arquitetural dos 15 domínios

| # | Domínio | Papel do **NumPy** (motor matemático e autograd) | Papel do **Pandas** (ingestão, auditoria e leaderboards) | Papel do **PyTorch** (tradução, oráculo e exportação) |
|---|---|---|---|---|
| 1 | **Autograd** | `Tensor`, grafo define-by-run, `grad`, `gradcheck`, `jacobian`/`hvp` | `autograd_tape_to_dataframe`, `parity_suite_to_dataframe` | `verify_forward_backward_parity`, `verify_module_parity`, oráculo diferencial |
| 2 | **CNN / ConvNeXt** | `Conv2d`, `ConvNeXtBlock`, `ConvNeXtTiny`, `CBAM2d`, `FeaturePyramidNeck` | `image_manifest_to_dataset`, métricas/predições em `DataFrame` | `convert_extended_module_to_torch` (`ConvNeXtTiny`, `CBAM2d`, `SE`, `FPN`), TorchScript/ONNX |
| 3 | **RNN** | `RNN`, `LSTM`, `GRU` e células recorrentes com BPTT em NumPy | Séries em painel e histórico de treino (`history_to_dataframe`) | `convert_extended_module_to_torch` mapeando pesos `weight_ih`/`weight_hh` para `torch.nn.RNN/LSTM/GRU` |
| 4 | **Transformer / LLM** | `MultiheadAttention`, `RMSNorm`, `SwiGLU`, `RotaryEmbedding`, `GroupedQueryAttention`, `TransformerLM`, `GPT`, `LoRALinear`, `IA3Linear` | `history_to_dataframe`, `experiment_runs_to_dataframe`, `predictions_to_dataframe` | `convert_extended_module_to_torch` + fusão PEFT zero-overhead (`merge_peft=True`), exportação GPU/ONNX |
| 5 | **GNN / EGNN 3D** | `GCNConv`, `SAGEConv`, `GATConv`, `GINConv`, `EGNNLayer`, `DeepSets`, `PointNetClassifier`, `chamfer_distance` | `graph_from_dataframes` (nós/arestas -> `edge_index`), `pointcloud_dataframe_to_tensor` | `graph_to_torch_dict` (dicionário estilo PyG), `convert_extended_module_to_torch` (`DeepSets`, `PointNetClassifier`) |
| 6 | **Flow Matching / Neural ODE** | `odeint`, `odeint_trajectory`, `NeuralODEBlock`, `VelocityMLP`, `ConditionalFlowMatching` | `ode_trajectory_to_dataframe` (estados por instante `t` para análise de fase) | `to_torch_tensor` / `convert_module_to_torch` para campos vetoriais e comparação numérica |
| 7 | **PINNs** | `SIREN`, `PINNNet`, `FourierFeatures`, `collocation_1d/2d`, `forward_jet` analítico (`u`, `du/dx`, `d2u/dx2`) | `pinn_solution_to_dataframe` (campo, derivadas, laplaciano e erro exato) | `verify_pinn_jet_vs_torch_autograd` (oráculo de 2ª ordem via `torch.autograd.grad(..., create_graph=True)`) |
| 8 | **Séries Temporais** | `RevIN`, `MovingAvgDecomposition`, `NLinear`, `DLinear`, `PatchTST`, `pinball_loss`, `smape`, `mase` | `timeseries_from_dataframe`, `add_lag_rolling_features`, `forecast_to_dataframe` (intervalos e cobertura) | `convert_extended_module_to_torch` (`RevIN`, `NLinear`, `DLinear`) + `TriadSession.benchmark` |
| 9 | **Otimizadores Modernos** | `Muon` (Newton-Schulz), `SophiaG`, `SignSGD`, `AdamW`, `Adafactor`, `SAM`, `LBFGS` | `compare_optimizers_to_dataframe` (curva `loss`, `grad_norm`, `step_ms` a partir dos mesmos pesos) | `verify_optimizer_step_parity` validando trajetórias passo a passo contra `torch.optim` |
| 10 | **Quantização `int8`** | `quantize_dynamic`, `prepare_qat`, `convert`, `QuantizedLinear`, `model_size_bytes` | `quantization_report_to_dataframe` (compressão, erro absoluto, similaridade de cosseno e acordo de argmax) | Exportação de modelo float equivalente via `convert_module_to_torch` / `save_torch_checkpoint` |
| 11 | **RL** | `CartPole`, `GridWorld`, `VectorEnv`, `PPO`, `DQN`, `A2C`, `REINFORCE`, `compute_gae` | `rl_rollout_to_dataframe` (episódios, recompensas, retorno acumulado, `value`, `advantage`) | `export_rl_policy_to_torch` extraindo `.actor` / `.policy` / `.q_net` em modo `eval()` |
| 12 | **Alinhamento (DPO / SimPO / ORPO)** | `sequence_log_probs`, `dpo_loss`, `ipo_loss`, `simpo_loss`, `orpo_loss` | `preference_dataframe_to_batches` (máscaras apenas na resposta), `alignment_audit_to_dataframe` (margem e `win_probability`) | Tradução do modelo de linguagem alinhado via `convert_extended_module_to_torch` (`TransformerLM`/`GPT` + fusão PEFT) |
| 13 | **Predição Conforme** | `TemperatureScaler`, `SplitConformalClassifier` (garantia de cobertura em amostra finita) | `conformal_audit_to_dataframe`, `predictions_to_dataframe` (`set_size`, `covered`, `predictive_entropy`) | `TriadSession.analyze_predictions` + validação de logits exportados em PyTorch |
| 14 | **Otimização Bayesiana** | `GaussianProcessSurrogate` (Cholesky), `latin_hypercube_sample`, `expected_improvement`, `BayesianOptimizer` | `bayes_opt_to_dataframe` (`trial`, hiperparâmetros, `score`, `best_so_far`, `is_new_best`) | Avaliação e benchmark de arquiteturas selecionadas via `TriadSession` em PyTorch |
| 15 | **Tabular** | `FTTransformer`, `TabResNetBlock`, `MLP`, `evaluate_dataframe_drift`, `fairness_dataframe_report` | `TriadSession.prepare_tabular`, `DataFramePreprocessor`, `split_dataframe`, `DataFrameDataset` | `convert_extended_module_to_torch` (`MLP`), `TriadSession.audit_parity` e `save_torch_checkpoint` |

---

## 2. Instalação, sondagem do ecossistema e sessão da tríade

Instale os extras desejados quando quiser usar os backends reais de Pandas e/ou PyTorch:

```bash
python -m pip install "minitorch[pandas]"   # apenas Pandas (>= 2.0)
python -m pip install "minitorch[torch]"    # apenas PyTorch (>= 2.1)
python -m pip install "minitorch[interop]"  # Pandas + PyTorch juntos
python -m minitorch doctor                  # verifica extras e aceleradores
```

Todos os trechos Python abaixo executam de forma autocontida tanto **com** `pandas`/`torch`
instalados quanto em ambientes mínimos **somente NumPy**, alternando automaticamente entre os
pacotes reais e dublês duck-typed leves compatíveis com `pandas_module=` e `torch_module=`:

```python
import copy
import importlib.util
from collections import OrderedDict

import numpy as np

import minitorch as mt
from minitorch import Tensor, functional as F, nn, optim
from minitorch.interop_hub import TriadSession, ecosystem_capabilities


class _MiniSeries:
    def __init__(self, values):
        self._values = list(values)

    def __len__(self):
        return len(self._values)

    def __getitem__(self, idx):
        return self._values[idx]

    def tolist(self):
        return list(self._values)

    def to_numpy(self, dtype=None, na_value=None):
        vals = [na_value if (na_value is not None and v is None) else v for v in self._values]
        return np.asarray(vals, dtype=dtype) if dtype is not None else np.asarray(vals)


class _MiniILoc:
    def __init__(self, df):
        self._df = df

    def __getitem__(self, idx):
        n = len(self._df)
        indices = list(range(*idx.indices(n))) if isinstance(idx, slice) else [int(i) for i in idx]
        return _MiniDataFrame(
            {c: [self._df._data[c][i] for i in indices] for c in self._df.columns}
        )


class _MiniDataFrame:
    def __init__(self, data=None):
        if data is None:
            self._data = {}
        elif isinstance(data, list):
            keys = list(dict.fromkeys(k for row in data for k in row))
            self._data = {k: [row.get(k, None) for row in data] for k in keys}
        else:
            self._data = {str(k): list(v) for k, v in data.items()}
        self.columns = list(self._data.keys())

    @property
    def iloc(self):
        return _MiniILoc(self)

    def __len__(self):
        return 0 if not self.columns else len(self._data[self.columns[0]])

    def __getitem__(self, key):
        if isinstance(key, (list, tuple)):
            return _MiniDataFrame({c: list(self._data[c]) for c in key})
        return _MiniSeries(self._data[key])

    def to_numpy(self):
        if not self.columns:
            return np.empty((0, 0))
        return np.column_stack([np.asarray(self._data[c]) for c in self.columns])


class _MiniPandas:
    DataFrame = _MiniDataFrame


class _MiniTorchTensor:
    def __init__(self, data, requires_grad=False):
        if isinstance(data, _MiniTorchTensor):
            arr = np.array(data._t.data, copy=True)
            self._t = Tensor(arr, requires_grad=requires_grad, dtype=arr.dtype)
        elif isinstance(data, Tensor):
            self._t = data
        else:
            arr = np.array(data, copy=True)
            self._t = Tensor(arr, requires_grad=requires_grad, dtype=arr.dtype)
        self._jet = None
        self._slice_jet = None
        self._grad2_table = None
        self._grad2_col = None

    @property
    def shape(self):
        return self._t.shape

    @property
    def dtype(self):
        return self._t.data.dtype

    @property
    def T(self):
        return _MiniTorchTensor(self._t.T)

    @property
    def requires_grad(self):
        return self._t.requires_grad

    @requires_grad.setter
    def requires_grad(self, flag):
        self._t.requires_grad = bool(flag)

    @property
    def grad(self):
        return None if self._t.grad is None else _MiniTorchTensor(self._t.grad, False)

    @grad.setter
    def grad(self, val):
        if val is None:
            self._t.grad = None
        else:
            arr = val._t.data if isinstance(val, _MiniTorchTensor) else np.asarray(val)
            self._t.grad = np.array(arr, copy=True)

    def is_floating_point(self):
        return self._t.data.dtype.kind == "f"

    def to(self, device=None, *, dtype=None):
        dt = dtype if dtype is not None else (
            device if isinstance(device, (type, np.dtype)) else None
        )
        if dt is not None:
            return _MiniTorchTensor(self._t.data.astype(np.dtype(dt)), self.requires_grad)
        return self

    def detach(self):
        return _MiniTorchTensor(self._t.data, False)

    def requires_grad_(self, flag=True):
        self._t.requires_grad = bool(flag)
        if flag and self._t.ndim == 2 and self._t.data.dtype.kind == "f":
            n_pts, dim = self._t.shape
            eye = np.broadcast_to(
                np.eye(dim, dtype=np.float64)[None, :, :], (n_pts, dim, dim)
            ).copy()
            self._jet = (eye, np.zeros_like(eye))
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._t.data

    def backward(self, grad=None):
        if grad is None:
            self._t.backward()
        else:
            g_arr = grad.detach().cpu().numpy()
            self._t.backward(np.asarray(g_arr, dtype=self._t.data.dtype))

    def __getitem__(self, idx):
        out = _MiniTorchTensor(self._t[idx])
        if (
            isinstance(idx, tuple)
            and len(idx) == 2
            and isinstance(idx[0], slice)
            and isinstance(idx[1], (int, np.integer))
        ):
            col = int(idx[1])
            if self._jet is not None:
                out._slice_jet = (self._jet[0][:, :, col], self._jet[1][:, :, col])
            if self._grad2_table is not None:
                out._grad2_col = (col, self._grad2_table[:, col])
        return out

    def __matmul__(self, other):
        rhs = other._t if isinstance(other, _MiniTorchTensor) else Tensor(np.asarray(other))
        return _MiniTorchTensor(self._t @ rhs)

    def __add__(self, other):
        rhs = other._t if isinstance(other, _MiniTorchTensor) else other
        return _MiniTorchTensor(self._t + rhs)

    def __sub__(self, other):
        rhs = other._t if isinstance(other, _MiniTorchTensor) else other
        return _MiniTorchTensor(self._t - rhs)

    def __mul__(self, other):
        rhs = other._t if isinstance(other, _MiniTorchTensor) else other
        out = _MiniTorchTensor(self._t * rhs)
        if self._jet is not None and isinstance(other, (int, float, np.number)):
            s = float(other)
            out._jet = (self._jet[0] * s, self._jet[1] * s)
        return out

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        rhs = other._t if isinstance(other, _MiniTorchTensor) else other
        return _MiniTorchTensor(self._t / rhs)

    def sum(self, dim=None, keepdim=False):
        out = _MiniTorchTensor(self._t.sum(axis=dim, keepdims=keepdim))
        if dim is None:
            out._slice_jet = self._slice_jet
            out._grad2_col = self._grad2_col
        return out

    def mean(self, dim=None, keepdim=False):
        return _MiniTorchTensor(self._t.mean(axis=dim, keepdims=keepdim))

    def max(self, dim=None, keepdim=False):
        return _MiniTorchTensor(self._t.max(axis=dim, keepdims=keepdim))

    def sqrt(self):
        return _MiniTorchTensor(self._t.sqrt())

    def tanh(self):
        out = _MiniTorchTensor(self._t.tanh())
        if self._jet is not None:
            a = np.tanh(self._t.data.astype(np.float64))
            d1 = 1.0 - a * a
            d2 = -2.0 * a * d1
            j1, j2 = self._jet
            out._jet = (j1 * d1[:, None, :], j2 * d1[:, None, :] + (j1 * j1) * d2[:, None, :])
        return out

    def sin(self):
        out = _MiniTorchTensor(self._t.sin())
        if self._jet is not None:
            arr = self._t.data.astype(np.float64)
            a, d1, d2 = np.sin(arr), np.cos(arr), -np.sin(arr)
            j1, j2 = self._jet
            out._jet = (j1 * d1[:, None, :], j2 * d1[:, None, :] + (j1 * j1) * d2[:, None, :])
        return out

    def permute(self, *dims):
        return _MiniTorchTensor(self._t.permute(*dims))

    def reshape(self, *shape):
        return _MiniTorchTensor(self._t.reshape(*shape))

    def unsqueeze(self, dim):
        return _MiniTorchTensor(self._t.unsqueeze(dim))

    def expand(self, *shape):
        return _MiniTorchTensor(self._t.expand(*shape))


class _MiniParameter(_MiniTorchTensor):
    def __init__(self, data, requires_grad=True):
        super().__init__(data, requires_grad=requires_grad)


class _MiniModule:
    def __init__(self):
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "_buffers", OrderedDict())
        object.__setattr__(self, "training", True)

    def __setattr__(self, name, val):
        if isinstance(val, _MiniParameter):
            self._parameters[name] = val
        elif isinstance(val, _MiniModule):
            self._modules[name] = val
        elif val is None and name in self._parameters:
            self._parameters.pop(name, None)
        object.__setattr__(self, name, val)

    def register_buffer(self, name, tensor):
        self._buffers[name] = tensor
        object.__setattr__(self, name, tensor)

    def train(self, mode=True):
        object.__setattr__(self, "training", bool(mode))
        for child in self._modules.values():
            child.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def named_children(self):
        return iter(self._modules.items())

    def named_parameters(self, prefix=""):
        for name, p in self._parameters.items():
            yield (f"{prefix}.{name}" if prefix else name), p
        for m_name, child in self._modules.items():
            yield from child.named_parameters(f"{prefix}.{m_name}" if prefix else m_name)

    def parameters(self):
        for _, p in self.named_parameters():
            yield p

    def buffers(self):
        for b in self._buffers.values():
            yield b
        for child in self._modules.values():
            yield from child.buffers()

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class _MiniLinear(_MiniModule):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.weight = _MiniParameter(np.zeros((out_features, in_features), dtype=np.float64))
        self.bias = _MiniParameter(np.zeros(out_features, dtype=np.float64)) if bias else None

    def forward(self, x):
        out = x._t @ self.weight._t.T
        return _MiniTorchTensor(out + self.bias._t if self.bias is not None else out)


class _MiniReLU(_MiniModule):
    def forward(self, x):
        return _MiniTorchTensor(F.relu(x._t))


class _MiniTanh(_MiniModule):
    def forward(self, x):
        return x.tanh()


class _MiniDropout(_MiniModule):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = float(p)

    def forward(self, x):
        return x


class _MiniSequential(_MiniModule):
    def __init__(self, *args):
        super().__init__()
        items = args[0].items() if (len(args) == 1 and isinstance(args[0], OrderedDict)) else (
            (str(i), m) for i, m in enumerate(args)
        )
        for k, m in items:
            self._modules[str(k)] = m

    def forward(self, x):
        for m in self._modules.values():
            x = m(x)
        return x


class _MiniModuleList(_MiniModule):
    def __init__(self, modules=()):
        super().__init__()
        for i, m in enumerate(modules):
            self._modules[str(i)] = m

    def __getitem__(self, idx):
        return list(self._modules.values())[idx]

    def __iter__(self):
        return iter(self._modules.values())


class _MiniFunctional:
    @staticmethod
    def linear(x, weight, bias=None):
        out_t = x._t @ weight._t.T + (bias._t if bias is not None else 0.0)
        out = _MiniTorchTensor(out_t)
        if x._jet is not None and x._jet[0].shape[-1] == weight._t.shape[1]:
            w_t = weight._t.data.astype(np.float64).T
            out._jet = (x._jet[0] @ w_t, x._jet[1] @ w_t)
        return out

    @staticmethod
    def relu(x):
        return _MiniTorchTensor(F.relu(x._t))

    @staticmethod
    def silu(x):
        return _MiniTorchTensor(F.silu(x._t))

    @staticmethod
    def avg_pool1d(x, kernel_size, stride=1):
        return _MiniTorchTensor(F.avg_pool1d(x._t, kernel_size=kernel_size, stride=stride))


class _MiniAutograd:
    @staticmethod
    def grad(output, inputs, create_graph=False, retain_graph=False, allow_unused=False):
        del retain_graph, allow_unused
        if output._slice_jet is not None:
            j1, j2 = output._slice_jet
            g1 = _MiniTorchTensor(j1.copy(), requires_grad=bool(create_graph))
            g1._grad2_table = j2.copy()
            return (g1,)
        if output._grad2_col is not None:
            col_idx, vals = output._grad2_col
            g2 = np.zeros_like(inputs._t.data, dtype=np.float64)
            g2[:, col_idx] = vals
            return (_MiniTorchTensor(g2, False),)
        return (None,)


class _MiniTorch:
    float32, float64, int64 = np.float32, np.float64, np.int64
    autograd = _MiniAutograd

    class nn:
        Module = _MiniModule
        Parameter = _MiniParameter
        Linear = _MiniLinear
        ReLU = _MiniReLU
        Tanh = _MiniTanh
        Dropout = _MiniDropout
        Sequential = _MiniSequential
        ModuleList = _MiniModuleList
        functional = _MiniFunctional

    @staticmethod
    def as_tensor(arr):
        return _MiniTorchTensor(np.asarray(arr), False)

    @staticmethod
    def cat(tensors, dim=0):
        return _MiniTorchTensor(mt.cat([t._t for t in tensors], axis=dim))

    @staticmethod
    def tanh(x):
        return x.tanh()

    @staticmethod
    def sin(x):
        return x.sin()

    @staticmethod
    def no_grad():
        return mt.no_grad()


if importlib.util.find_spec("pandas") is not None:
    import pandas as pd_mod
else:
    pd_mod = _MiniPandas()

if importlib.util.find_spec("torch") is not None:
    import torch as th_mod
else:
    th_mod = _MiniTorch()

mt.manual_seed(42)
rng = np.random.default_rng(42)
caps = ecosystem_capabilities()
session = TriadSession("guia-24", seed=42, pandas_module=pd_mod, torch_module=th_mod)
assert "numpy" in caps["packages"] and len(caps["supported_domains"]) >= 10
assert session.capabilities()["session_name"] == "guia-24"
```

---

## 3. Autograd, paridade numérica e fluxo tabular na `TriadSession`

`autograd_tape_to_dataframe` percorre iterativamente o grafo define-by-run do `Tensor` e gera uma
tabela ordenada topologicamente com operação, shape, dtype e número de pais. Já
`parity_suite_to_dataframe` valida uma lista de especificações contra o PyTorch e devolve o placar
de concordância. No domínio tabular, `session.prepare_tabular` divide o `DataFrame` sem vazamento,
ajusta o `DataFramePreprocessor` apenas no treino e integra-se diretamente ao `FTTransformer` e ao
`session.analyze_predictions`.

```python
from minitorch.interop_domains import autograd_tape_to_dataframe, parity_suite_to_dataframe
from minitorch.nn.tabular import FTTransformer

x_ag = Tensor(np.array([[1.2, -0.4], [0.5, 1.5]]), requires_grad=True)
w_ag = Tensor(np.array([[0.7], [-0.9]]), requires_grad=True)
loss_ag = ((x_ag @ w_ag).tanh() * (x_ag @ w_ag).tanh()).sum()
loss_ag.backward()
tape_df = autograd_tape_to_dataframe(loss_ag, pandas_module=pd_mod)
assert len(tape_df) >= 5 and "op" in tape_df.columns and "is_leaf" in tape_df.columns

a_in = rng.standard_normal((3, 4))
b_in = rng.standard_normal((4, 2))
parity_df = parity_suite_to_dataframe(
    [
        {
            "name": "matmul_tanh",
            "mt_fn": lambda a, b: (a @ b).tanh().sum(),
            "torch_fn": lambda a, b: th_mod.tanh(a @ b).sum(),
            "inputs": [a_in, b_in],
        }
    ],
    torch_module=th_mod,
    pandas_module=pd_mod,
)
assert bool(parity_df["passed"].to_numpy()[0])

n_tab = 40
x1 = rng.normal(0.0, 1.0, size=n_tab)
x2 = rng.normal(2.0, 0.8, size=n_tab)
tab_df = pd_mod.DataFrame(
    {
        "x1": x1.tolist(),
        "x2": x2.tolist(),
        "regiao": [["norte", "sul"][i % 2] for i in range(n_tab)],
        "alvo": ((x1 + 0.5 * (x2 - 2.0)) > 0.0).astype(np.int64).tolist(),
    }
)
tab = session.prepare_tabular(
    tab_df, num_cols=["x1", "x2"], cat_cols=["regiao"], target_col="alvo",
    val_size=0.2, test_size=0.2,
)
val_ds = tab["val_dataset"]
ft = FTTransformer(
    n_num_features=len(tab["feature_names"]), d_token=8, n_heads=2, n_layers=1,
    n_classes=2, cardinalities=tab["cardinalities"], rng=np.random.default_rng(1),
)
tab_preds = session.analyze_predictions(
    ft, (val_ds.x_num, val_ds.x_cat), targets=val_ds.y, class_names=("neg", "pos")
)
assert len(tab_preds) == len(val_ds) and "predictive_entropy" in tab_preds.columns
```

---

## 4. Visão (`ConvNeXtTiny`), Grafos/EGNN 3D e Nuvens de Pontos (`PointNet`)

- `image_manifest_to_dataset` transforma um catálogo tabular de imagens em `TensorDataset` NCHW
  pronto para `Conv2d` e `ConvNeXtTiny`;
- `graph_from_dataframes` converte tabelas de nós e arestas em dicionário compatível com GNN/EGNN
  (`x`, `coords`, `edge_index`, `edge_attr`, `y`, `node_id_map`), enquanto `graph_to_torch_dict`
  exporta o mesmo grafo para tensores estilo PyG;
- `pointcloud_dataframe_to_tensor` agrupa nuvens 3D por `cloud_id` em tensores `(B, N, D)` para
  `PointNetClassifier` e `DeepSets`.

```python
from minitorch.interop_domains import (
    graph_from_dataframes,
    graph_to_torch_dict,
    image_manifest_to_dataset,
    pointcloud_dataframe_to_tensor,
)
from minitorch.nn.attention_vision import ConvNeXtTiny
from minitorch.nn.geometric import EGNNLayer, PointNetClassifier

img_df = pd_mod.DataFrame(
    {"image": [rng.integers(0, 255, size=(1, 8, 8)) for _ in range(4)], "label": [0, 1, 0, 1]}
)
img_ds = image_manifest_to_dataset(img_df, normalize_255=True)
cn = ConvNeXtTiny(
    in_channels=1, num_classes=2, dims=(4, 8), depths=(1, 1), patch_size=2,
    kernel_size=3, rng=np.random.default_rng(2),
)
assert cn(Tensor(img_ds.tensors[0])).shape == (4, 2)

nodes_df = pd_mod.DataFrame(
    {
        "node_id": ["a0", "a1", "a2", "a3"],
        "f0": [1.0, 0.2, -0.5, 0.8],
        "f1": [0.3, -0.7, 0.9, 0.1],
        "x": [0.0, 1.0, 0.0, 1.0],
        "y": [0.0, 0.0, 1.0, 1.0],
        "z": [0.0, 0.5, 0.5, 1.0],
        "label": [0, 0, 1, 1],
    }
)
edges_df = pd_mod.DataFrame(
    {"src": ["a0", "a1", "a2"], "dst": ["a1", "a2", "a3"], "bond": [1.0, 0.5, 1.0]}
)
graph = graph_from_dataframes(
    nodes_df, edges_df, node_id_col="node_id", feature_cols=["f0", "f1"],
    coord_cols=["x", "y", "z"], label_col="label", edge_attr_cols=["bond"], undirected=True,
)
egnn = EGNNLayer(node_dim=2, hidden_dim=6, edge_dim=1, rng=np.random.default_rng(3))
h_out, x_out = egnn(
    Tensor(graph["x"]), Tensor(graph["coords"]), graph["edge_index"], Tensor(graph["edge_attr"])
)
th_graph = graph_to_torch_dict(graph, torch_module=th_mod)
assert h_out.shape == (4, 2) and x_out.shape == (4, 3) and "edge_index" in th_graph

pc_df = pd_mod.DataFrame(
    {
        "cloud_id": ["c0"] * 6 + ["c1"] * 6,
        "x": rng.normal(size=12).tolist(),
        "y": rng.normal(size=12).tolist(),
        "z": rng.normal(size=12).tolist(),
        "label": [0] * 6 + [1] * 6,
    }
)
pc = pointcloud_dataframe_to_tensor(pc_df, label_col="label")
pointnet = PointNetClassifier(
    in_dims=3, num_classes=2, hidden_dim=8, use_tnet=True, dropout=0.0,
    rng=np.random.default_rng(4),
)
pn_logits = pointnet(Tensor(pc["points"]))
assert pn_logits.shape == (2, 2)
```

---

## 5. Transformer/LLM e Alinhamento por Preferências (DPO / SimPO / ORPO)

`preference_dataframe_to_batches` tokeniza `prompt` + `chosen`/`rejected`, aplica preenchimento até
`max_len` e zera automaticamente a máscara nos tokens de prompt e padding para que
`sequence_log_probs` avalie apenas a resposta. Após calcular `dpo_loss`, `simpo_loss` ou
`orpo_loss`, `alignment_audit_to_dataframe` consolida margens, acertos e `win_probability`.

```python
from minitorch.alignment import dpo_loss, orpo_loss, sequence_log_probs, simpo_loss
from minitorch.interop_domains import (
    alignment_audit_to_dataframe,
    preference_dataframe_to_batches,
)
from minitorch.models import TransformerLM
from minitorch.text import CharTokenizer

pref_df = pd_mod.DataFrame(
    {
        "prompt": ["soma:", "cor:", "item:"],
        "chosen": ["dois", "azul", "ok"],
        "rejected": ["erro", "nulo", "x"],
    }
)
tok = CharTokenizer(["<pad>"] + sorted(set("soma:cor:item:doisazulokerronulox?")), unk="?")
pref = preference_dataframe_to_batches(
    pref_df, prompt_col="prompt", tokenizer=tok, max_len=12, pad_id=0
)

lm_pi = TransformerLM(
    vocab_size=tok.vocab_size, d_model=8, n_heads=2, n_layers=1,
    max_seq_len=16, rng=np.random.default_rng(5),
)
lm_ref = copy.deepcopy(lm_pi)

pi_c = sequence_log_probs(lm_pi(pref["chosen_ids"]), pref["chosen_ids"], pref["chosen_mask"])
pi_r = sequence_log_probs(lm_pi(pref["rejected_ids"]), pref["rejected_ids"], pref["rejected_mask"])
ref_c = sequence_log_probs(lm_ref(pref["chosen_ids"]), pref["chosen_ids"], pref["chosen_mask"])
ref_r = sequence_log_probs(
    lm_ref(pref["rejected_ids"]), pref["rejected_ids"], pref["rejected_mask"]
)

loss_dpo, chosen_rew, rejected_rew = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.2)
loss_dpo.backward()

pi_c_avg = sequence_log_probs(
    lm_pi(pref["chosen_ids"]), pref["chosen_ids"], pref["chosen_mask"], average_log_prob=True
)
pi_r_avg = sequence_log_probs(
    lm_pi(pref["rejected_ids"]), pref["rejected_ids"], pref["rejected_mask"], average_log_prob=True
)
loss_simpo = simpo_loss(pi_c_avg, pi_r_avg, beta=1.5, gamma=0.3)
loss_orpo = orpo_loss((-pi_c_avg).mean(), pi_c_avg, pi_r_avg, lambd=0.1)

align_df = alignment_audit_to_dataframe(
    chosen_rew, rejected_rew, prompts=pref_df["prompt"].tolist(), pandas_module=pd_mod
)
assert np.isfinite(loss_dpo.item()) and np.isfinite(loss_simpo.item())
assert np.isfinite(loss_orpo.item()) and "win_probability" in align_df.columns
```

---

## 6. Dinâmica contínua: Flow Matching / Neural ODE e PINNs com oráculo de 2ª ordem

- `ode_trajectory_to_dataframe` exporta trajetórias `(T, B, D)` produzidas por `odeint_trajectory`
  ou `ConditionalFlowMatching.sample(..., return_trajectory=True)`;
- `pinn_solution_to_dataframe` avalia `forward_jet` sob `no_grad()` e tabula coordenadas, campo `u`,
  primeiras e segundas derivadas, `laplacian` e erro absoluto contra `exact_fn`;
- `verify_pinn_jet_vs_torch_autograd` audita `u`, `du/dx` e `d2u/dx2` da PINN contra o autograd de
  segunda ordem do PyTorch (`torch.autograd.grad(..., create_graph=True)`).

```python
from minitorch.flow_matching import odeint_trajectory
from minitorch.interop_domains import (
    ode_trajectory_to_dataframe,
    pinn_solution_to_dataframe,
    verify_pinn_jet_vs_torch_autograd,
)
from minitorch.pinn import PINNNet, collocation_1d

t_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
y0 = Tensor(np.array([[1.0, 0.0]], dtype=np.float64))
traj = odeint_trajectory(
    lambda _t, y: mt.stack([y[:, 1], y[:, 0] * (-1.0)], axis=-1), y0, t_grid, method="rk4"
)
ode_df = ode_trajectory_to_dataframe(
    t_grid, traj, state_names=("q", "p"), sample_idx=0, pandas_module=pd_mod
)
assert len(ode_df) == 6 and list(ode_df.columns) == ["t", "q", "p"]

pinn_net = PINNNet(
    in_features=1, hidden_features=8, hidden_layers=1, out_features=1,
    rng=np.random.default_rng(6),
)
x_colloc = collocation_1d(6, 0.0, 1.0)
pinn_df = pinn_solution_to_dataframe(
    pinn_net, x_colloc, exact_fn=lambda x: np.sin(np.pi * x),
    coord_names=("x",), pandas_module=pd_mod,
)
jet_report = verify_pinn_jet_vs_torch_autograd(pinn_net, x_colloc, torch_module=th_mod)
assert "laplacian" in pinn_df.columns and "abs_error" in pinn_df.columns
assert jet_report["passed"] and jet_report["max_d2u_diff"] < 1e-10
```

---

## 7. Séries temporais, RNN e comparativo de otimizadores modernos

`forecast_to_dataframe` achata janelas `(B, L, C)` em formato longo com erro absoluto e cobertura de
intervalos (`lower`, `upper`, `covered`), enquanto `compare_optimizers_to_dataframe` clona os mesmos
pesos iniciais para comparar `Muon`, `SophiaG` e `AdamW` passo a passo em um único `DataFrame`.

```python
from minitorch.interop_domains import compare_optimizers_to_dataframe, forecast_to_dataframe
from minitorch.optim.modern import Muon, SophiaG
from minitorch.timeseries import DLinear, RevIN

x_ts = rng.normal(size=(2, 8, 2))
y_ts = rng.normal(size=(2, 4, 2))
revin = RevIN(num_features=2)
dlinear = DLinear(seq_len=8, pred_len=4, kernel_size=3, channels=2, rng=np.random.default_rng(7))
pred_ts = revin(dlinear(revin(Tensor(x_ts), mode="norm")), mode="denorm")
fc_df = forecast_to_dataframe(
    y_ts, pred_ts, lower=pred_ts.data - 0.5, upper=pred_ts.data + 0.5,
    channel_names=("carga", "temp"), pandas_module=pd_mod,
)
assert len(fc_df) == 16 and "covered" in fc_df.columns

rnn_layer = nn.RNN(input_size=2, hidden_size=4, batch_first=True, rng=np.random.default_rng(8))
rnn_out, _ = rnn_layer(Tensor(x_ts[:, :6, :]))
assert rnn_out.shape == (2, 6, 4)

target_mat = np.eye(4, dtype=np.float64)
opt_df = compare_optimizers_to_dataframe(
    lambda ps: ((ps[0] - Tensor(target_mat)) * (ps[0] - Tensor(target_mat))).mean(),
    [(4, 4)],
    {
        "Muon": lambda ps: Muon(ps, lr=0.05),
        "SophiaG": lambda ps: SophiaG(ps, lr=0.05),
        "AdamW": lambda ps: optim.AdamW(ps, lr=0.05),
    },
    steps=6,
    seed=7,
    pandas_module=pd_mod,
)
assert len(opt_df) == 18 and "grad_norm" in opt_df.columns
```

---

## 8. Quantização `int8`, RL (`PPO`), Predição Conforme e Otimização Bayesiana

Quatro auditores em `minitorch.interop_domains` fecham o ciclo de engenharia:

- `quantization_report_to_dataframe`: mede compressão em bytes, erro absoluto, similaridade de
  cosseno e concordância de argmax entre o modelo float e o modelo `int8`;
- `rl_rollout_to_dataframe`: organiza transições de episódios de `PPO` / `DQN` / `A2C` / `REINFORCE`
  com fronteiras de episódio e retorno acumulado;
- `conformal_audit_to_dataframe` e `predictions_to_dataframe`: auditam cobertura por amostra, tamanho
  dos conjuntos conformes e probabilidades calibradas via `TemperatureScaler`;
- `bayes_opt_to_dataframe`: transforma o histórico do `BayesianOptimizer` em tabela com `best_so_far`
  e `is_new_best`.

```python
from minitorch.bayes_opt import BayesianOptimizer
from minitorch.interop_domains import (
    bayes_opt_to_dataframe,
    conformal_audit_to_dataframe,
    quantization_report_to_dataframe,
    rl_rollout_to_dataframe,
)
from minitorch.interop_hub import predictions_to_dataframe
from minitorch.models import MLP
from minitorch.quantization import quantize_dynamic
from minitorch.rl.envs import CartPole
from minitorch.rl.ppo import PPO
from minitorch.uncertainty import SplitConformalClassifier, TemperatureScaler

fp_mlp = MLP(4, [8], 3, activation="relu", rng=np.random.default_rng(9))
q_mlp = quantize_dynamic(copy.deepcopy(fp_mlp))
q_df = quantization_report_to_dataframe(
    fp_mlp, q_mlp, rng.standard_normal((6, 4)), pandas_module=pd_mod
)
assert float(q_df["compression_ratio"].to_numpy()[0]) > 1.0

env = CartPole(max_steps=20)
ppo = PPO(obs_dim=4, n_actions=2, hidden=8, rng=np.random.default_rng(10))
obs_cur, _ = env.reset(seed=42)
obs_l, act_l, rew_l, done_l, val_l, lp_l = [], [], [], [], [], []
for _ in range(10):
    act, lp, val = ppo.act(obs_cur)
    nxt, rew, term, trunc, _ = env.step(act)
    done = bool(term or trunc)
    obs_l.append(obs_cur)
    act_l.append(act)
    rew_l.append(rew)
    done_l.append(done)
    val_l.append(val)
    lp_l.append(lp)
    obs_cur = env.reset(seed=43)[0] if done else nxt

rl_df = rl_rollout_to_dataframe(
    obs_l, act_l, rew_l, done_l, values=val_l, log_probs=lp_l, pandas_module=pd_mod
)
assert len(rl_df) == 10 and "cum_episode_return" in rl_df.columns

logits_cal = rng.normal(size=(12, 3))
y_cal = np.argmax(logits_cal, axis=1)
scaler = TemperatureScaler()
scaler.fit(logits_cal, y_cal, lr=0.05, max_iter=15)
conf = SplitConformalClassifier(alpha=0.2)
conf.calibrate(F.softmax(Tensor(logits_cal), axis=-1).data, y_cal)

logits_te = rng.normal(size=(6, 3))
y_te = np.argmax(logits_te, axis=1)
probs_te = F.softmax(Tensor(logits_te), axis=-1).data
cal_probs_te = F.softmax(scaler(Tensor(logits_te)), axis=-1).data
conf_df = conformal_audit_to_dataframe(
    probs_te, y_te, conf, calibrated_probs=cal_probs_te, pandas_module=pd_mod
)
preds_df = predictions_to_dataframe(
    logits_te, targets=y_te, conformal=conf, scaler=scaler,
    class_names=("baixo", "medio", "alto"), pandas_module=pd_mod,
)
assert len(conf_df) == 6 and "calibrated_top1_prob" in conf_df.columns
assert len(preds_df) == 6 and "set_size" in preds_df.columns and "covered" in preds_df.columns

bo = BayesianOptimizer(
    {"lr": ("log", 1e-3, 1e-1), "wd": (0.0, 0.1)}, mode="min", n_initial=3, n_candidates=24, seed=0
)
bo_res = bo.optimize(lambda p: (np.log10(p["lr"]) + 2.0) ** 2 + p["wd"], n_trials=6)
bo_df = bayes_opt_to_dataframe(bo_res, mode="min", pandas_module=pd_mod)
assert len(bo_df) == 6 and "best_so_far" in bo_df.columns
```

---

## 9. Tradutor estendido para PyTorch, política RL e trilha da `TriadSession`

`convert_extended_module_to_torch` estende o tradutor de `interop_torch` para módulos avançados
(`RNN`/`LSTM`/`GRU`, `MultiheadAttention`, `RMSNorm`, `SwiGLU`, `LayerScale`, `ConvNeXtTiny`,
`CBAM2d`, `FeaturePyramidNeck`, `RevIN`, `NLinear`, `DLinear`, `DeepSets`, `PointNetClassifier`,
`TransformerLM`, `GPT`, `MLP`), enquanto `export_rl_policy_to_torch` extrai a política pronta para
inferência em modo `eval()`. Por fim, `session.summary_dataframe()` consolida todos os eventos da
sessão em um `DataFrame` auditável.

```python
from minitorch.interop_hub import convert_extended_module_to_torch, export_rl_policy_to_torch
from minitorch.interop_torch import to_torch_tensor
from minitorch.nn.llm import SwiGLU

th_pnet = convert_extended_module_to_torch(pointnet, torch_module=th_mod)
th_pnet_out = th_pnet(to_torch_tensor(pc["points"], torch_module=th_mod)).detach().cpu().numpy()
assert np.allclose(pn_logits.data, th_pnet_out, atol=1e-10)

th_rmsnorm = convert_extended_module_to_torch(nn.RMSNorm(8), torch_module=th_mod)
x_norm = rng.standard_normal((2, 4, 8))
th_norm_out = th_rmsnorm(to_torch_tensor(x_norm, torch_module=th_mod)).detach().cpu().numpy()
assert th_norm_out.shape == (2, 4, 8)

th_policy = export_rl_policy_to_torch(ppo, torch_module=th_mod)
obs_test = rng.standard_normal((2, 4))
mt_pol = ppo.actor(Tensor(obs_test)).data
th_pol = th_policy(to_torch_tensor(obs_test, torch_module=th_mod)).detach().cpu().numpy()
assert np.allclose(mt_pol, th_pol, atol=1e-10)

swiglu = SwiGLU(d_model=8, hidden=16, rng=np.random.default_rng(11))
sw_parity = session.audit_parity(swiglu, [x_norm])
dlin_bench = session.benchmark(dlinear, [x_ts], repeats=4)
summary_df = session.summary_dataframe()
assert sw_parity["passed"] and dlin_bench["max_output_diff"] < 1e-10 and len(summary_df) >= 4
```

---

## 10. Exemplos executáveis e referências

- [`examples/triad_numpy_pandas_pytorch_demo.py`](../../examples/triad_numpy_pandas_pytorch_demo.py)
  — demonstração integrada conectando os 15 domínios via `TriadSession` e `interop_domains`.
- [`examples/pandas_tabular_timeseries_demo.py`](../../examples/pandas_tabular_timeseries_demo.py)
  — fluxo tabular, séries em painel, drift e equidade em `interop_pandas`.
- [`examples/pytorch_bridge_parity_demo.py`](../../examples/pytorch_bridge_parity_demo.py) — ponte
  bidirecional de módulos, fusão `LoRALinear`, paridade e benchmark em `interop_torch`.
- Guias relacionados: [Guia 22 — Expansões avançadas (v11)](22-novos-modulos-v11.md) e
  [Guia 23 — Interoperabilidade opcional com Pandas e PyTorch](23-interoperabilidade-pandas-e-pytorch.md).
- Referências de API: [`minitorch.interop_pandas`](../referencia/minitorch.interop_pandas.md) e
  [`minitorch.interop_torch`](../referencia/minitorch.interop_torch.md).
- Decisões de arquitetura: [ADR 0001](../adr/0001-numpy-runtime.md),
  [ADR 0028](../adr/0028-expansao-v11.md),
  [ADR 0029](../adr/0029-interoperabilidade-opcional-pandas-pytorch.md) e
  [ADR 0030](../adr/0030-triade-unificada-numpy-pandas-pytorch.md).
