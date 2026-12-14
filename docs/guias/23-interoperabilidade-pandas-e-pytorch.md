# 23. Interoperabilidade opcional com Pandas e PyTorch

Este guia apresenta em profundidade os módulos [`minitorch.interop_pandas`](../referencia/minitorch.interop_pandas.md)
e [`minitorch.interop_torch`](../referencia/minitorch.interop_torch.md), formalizados na
[ADR 0029](../adr/0029-interoperabilidade-opcional-pandas-pytorch.md). O objetivo é conectar o
núcleo educacional 100% NumPy do MiniTorch aos dois ecossistemas mais usados em ciência de dados e
pesquisa aplicada: **Pandas** (engenharia tabular, séries em painel e auditoria) e **PyTorch**
(tradução de arquiteturas, validação numérica contra oráculo e exportação para produção).

---

## 1. Arquitetura de dependência opcional

Pela [ADR 0001](../adr/0001-numpy-runtime.md), o MiniTorch mantém **NumPy** como única dependência
obrigatória de execução. Isso preserva instalação instantânea, transparência total do grafo de
autograd e portabilidade em qualquer ambiente Python >= 3.11. Assim como ocorre em
[integrações opcionais de tokenizers e Gymnasium](16-integracoes-opcionais.md), `pandas` e `torch`
**nunca** são importados no carregamento de `minitorch`:

- Todo ponto de entrada de `interop_pandas` e `interop_torch` carrega o backend externo sob demanda
  (*lazy import*) apenas quando necessário;
- Quando o pacote opcional não está instalado, o adaptador lança `ImportError` com a instrução exata
  de instalação — ou aceita um backend duck-typed via `pandas_module=` / `torch_module=` para
  testes determinísticos e ambientes restritos;
- O comando de diagnóstico do CLI detecta automaticamente os extras disponíveis.

### Instalação dos extras opcionais

```bash
python -m pip install "minitorch[pandas]"   # apenas Pandas (>= 2.0)
python -m pip install "minitorch[torch]"    # apenas PyTorch (>= 2.1)
python -m pip install "minitorch[interop]"  # Pandas + PyTorch juntos
python -m minitorch doctor                  # verifica extras detectados
```

### Verificação de carregamento tardio e configuração do guia

Todos os blocos Python abaixo rodam tanto em ambientes **com** `pandas`/`torch` instalados quanto
em ambientes mínimos **somente NumPy**, alternando automaticamente entre a biblioteca real e um
dublê duck-typed leve para exercitar a mesma API pública:

```python
import importlib.util
from collections import OrderedDict
from pathlib import Path

import numpy as np

import minitorch as mt
from minitorch import interop_pandas, interop_torch

assert "DataFramePreprocessor" in interop_pandas.__all__
assert "convert_module_to_torch" in interop_torch.__all__


class _MiniSeries:
    def __init__(self, values):
        self._values = list(values)

    def __len__(self):
        return len(self._values)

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


if importlib.util.find_spec("pandas") is not None:
    import pandas as pd_mod
else:
    pd_mod = _MiniPandas()
```

---

## 2. Onde o Pandas brilha no MiniTorch

No aprendizado profundo tabular e em séries temporais, grande parte dos erros silenciosos não está
na rede neural, mas no **pré-processamento**: vazamento de estatísticas da validação para o treino,
janelas temporais cruzando entidades diferentes, categorias inéditas em produção e falta de
rastreabilidade entre experimentos. O módulo `minitorch.interop_pandas` resolve esses quatro pontos
diretamente sobre `DataFrame`:

| Necessidade | API em `minitorch.interop_pandas` | Integração direta no MiniTorch |
|---|---|---|
| Divisão sem vazamento (estratificada, grupo ou tempo) | `split_dataframe` | `DataFrameDataset` / `DataLoader` |
| Pré-processamento com estado e serialização JSON | `DataFramePreprocessor` | `FTTransformer`, `TabResNetBlock` |
| Lags e médias móveis estritamente causais | `add_lag_rolling_features` | Tabelas de séries e `DataFrameDataset` |
| Janelas deslizantes multi-entidade + exógenas | `timeseries_from_dataframe` | `RevIN`, `NLinear`, `DLinear`, `PatchTST` |
| Monitoramento de deriva e equidade | `evaluate_dataframe_drift`, `fairness_dataframe_report` | `minitorch.evaluation` (PSI, W1, DP, EO) |
| Curvas de treino e leaderboard de experimentos | `history_to_dataframe`, `experiment_runs_to_dataframe` | `Trainer` e `ExperimentRun` |

### 2.1 Pré-processamento tabular sem vazamento para `FTTransformer`

`DataFramePreprocessor` concentra imputação (`median`, `mean`, `constant`), recorte de outliers por
quantis (`clip_quantiles`), escalonamento (`standard`, `minmax`, `robust`, `none`), codificação
cíclica (`sin`/`cos` de mês, dia da semana e hora) para `datetime_cols` e codificação categórica
(`ordinal` com índice `0` reservado para `<UNK>`, `onehot` ou `frequency`).

Regras essenciais para evitar vazamento:

1. Divida o `DataFrame` bruto **antes** de ajustar qualquer estatística usando `split_dataframe`
   (`target_col=` para estratificação, `group_col=` para isolamento de sujeitos ou `time_col=` para
   corte cronológico);
2. Chame `.fit(train_df)` ou `.fit_transform(train_df)` **somente** no conjunto de treino;
3. Passe o mesmo `preprocessor` para `DataFrameDataset(val_df, preprocessor=prep)` e salve o estado
   JSON determinístico via `prep.state_dict()` / `prep.load_state_dict(state)` para inferência.

```python
from minitorch import functional as F, optim
from minitorch.data import DataLoader
from minitorch.interop_pandas import (
    DataFrameDataset,
    DataFramePreprocessor,
    split_dataframe,
)
from minitorch.nn.tabular import FTTransformer

mt.manual_seed(0)
rng = np.random.default_rng(0)
n_rows = 60
idade = rng.normal(35.0, 8.0, size=n_rows).tolist()
renda = rng.normal(5.0, 1.5, size=n_rows).tolist()
idade[2] = float("nan")
renda[7] = float("nan")
regioes = ["norte", "sul", "leste"]
regiao = [regioes[i % 3] for i in range(n_rows)]
timestamps = [f"2026-02-{(i // 24) + 1:02d}T{i % 24:02d}:00:00" for i in range(n_rows)]
alvo = [1 if (r > 5.0 or np.isnan(r)) else 0 for r in renda]

df_tab = pd_mod.DataFrame(
    {
        "idade": idade,
        "renda": renda,
        "regiao": regiao,
        "timestamp": timestamps,
        "alvo": alvo,
    }
)
train_df, val_df, test_df = split_dataframe(
    df_tab, target_col="alvo", val_size=0.2, test_size=0.2, seed=42
)

prep = DataFramePreprocessor(
    num_cols=["idade", "renda"],
    cat_cols=["regiao"],
    datetime_cols=["timestamp"],
    target_col="alvo",
    impute="median",
    scale="standard",
    clip_quantiles=(0.05, 0.95),
    cat_encoding="ordinal",
)
train_batch = prep.fit_transform(train_df)
assert np.isfinite(train_batch["x_num"]).all()
assert len(train_batch["feature_names"]) > 2

# Categorias inéditas em produção mapeiam para o índice 0 (<UNK>) sem erro
novo_df = pd_mod.DataFrame(
    {
        "idade": [float("nan")],
        "renda": [6.2],
        "regiao": ["centro-oeste"],
        "timestamp": ["2026-02-05T14:00:00"],
        "alvo": [1],
    }
)
novo_out = prep.transform(novo_df)
assert int(novo_out["x_cat"][0, 0]) == 0

# Serialização JSON pura + inversão de escala numérica
prep_copy = DataFramePreprocessor().load_state_dict(prep.state_dict())
assert np.allclose(prep_copy.transform(val_df)["x_num"], prep.transform(val_df)["x_num"])
assert prep.inverse_transform_num(train_batch["x_num"]).shape == (len(train_df), 2)

# Treino direto no FTTransformer com DataFrameDataset + DataLoader
train_ds = DataFrameDataset(train_df, preprocessor=prep)
loader = DataLoader(train_ds, batch_size=12, shuffle=True, seed=0)
ft = FTTransformer(
    n_num_features=train_batch["x_num"].shape[1],
    d_token=8,
    n_heads=2,
    n_layers=1,
    n_classes=2,
    cardinalities=train_ds.cardinalities,
    rng=np.random.default_rng(0),
)
opt_ft = optim.AdamW(ft.parameters(), lr=1e-2)
xb_num, xb_cat, yb = next(iter(loader))
opt_ft.zero_grad()
loss_ft = F.cross_entropy(ft(xb_num, xb_cat), yb)
loss_ft.backward()
opt_ft.step()
assert np.isfinite(loss_ft.item())
```

### 2.2 Janelas causais multi-entidade para `PatchTST` e `DLinear`

Em séries em painel (múltiplas lojas, sensores ou ativos em um único `DataFrame`), gerar janelas
deslizantes sobre a tabela inteira mistura o fim de uma entidade com o início de outra. Com
`entity_col=` e `time_col=`, tanto `add_lag_rolling_features` quanto `timeseries_from_dataframe`
ordenam cada entidade separadamente e garantem **zero vazamento entre entidades** e **zero vazamento
futuro**:

- `add_lag_rolling_features` aplica deslocamento estrito (`.shift(1).rolling(w)`) para médias e
  desvios móveis causais;
- `timeseries_from_dataframe` aceita `exog_cols=` adicionais, gerando `X` com shape
  `(N, seq_len, C + E)` e `Y` com shape `(N, pred_len, C)`, prontos para `RevIN`, `DLinear` e
  `PatchTST`.

```python
from minitorch.interop_pandas import (
    add_lag_rolling_features,
    timeseries_from_dataframe,
)
from minitorch.timeseries import DLinear, PatchTST, RevIN

steps = list(range(20))
panel_df = pd_mod.DataFrame(
    {
        "loja": (["loja_a"] * 20) + (["loja_b"] * 20),
        "t": steps + steps,
        "demanda": (
            [100.0 + 3.0 * np.sin(i / 3.0) for i in steps]
            + [20.0 + 1.5 * np.cos(i / 3.0) for i in steps]
        ),
        "promo": ([1.0 if i % 5 == 0 else 0.0 for i in steps] * 2),
    }
)

# Atributos causais de defasagem e janela móvel isolados por loja
lag_df = add_lag_rolling_features(
    panel_df,
    "demanda",
    lags=(1, 2),
    windows=(3,),
    entity_col="loja",
    time_col="t",
    pandas_module=pd_mod,
)
assert "demanda_lag_1" in lag_df.columns and "demanda_roll_mean_3" in lag_df.columns
assert len(lag_df) == 34  # 20 - 3 linhas válidas por loja x 2 lojas

# Janelas com variável exógena: X=(N, seq_len, C+E), Y=(N, pred_len, C)
ts_exog = timeseries_from_dataframe(
    panel_df,
    value_cols=["demanda"],
    seq_len=8,
    pred_len=4,
    stride=2,
    time_col="t",
    entity_col="loja",
    exog_cols=["promo"],
)
assert len(ts_exog) == 10 and ts_exog[0][0].shape == (8, 2) and ts_exog[0][1].shape == (4, 1)

# Painel univariado alimentando RevIN + DLinear e PatchTST
ts_uni = timeseries_from_dataframe(
    panel_df,
    value_cols=["demanda"],
    seq_len=8,
    pred_len=4,
    stride=2,
    time_col="t",
    entity_col="loja",
)
x_ts, y_ts = next(iter(DataLoader(ts_uni, batch_size=4, shuffle=False)))

revin = RevIN(num_features=1)
dlinear = DLinear(seq_len=8, pred_len=4, kernel_size=3, channels=1, rng=np.random.default_rng(1))
pred_dl = revin(dlinear(revin(x_ts, mode="norm")), mode="denorm")

patchtst = PatchTST(
    seq_len=8,
    pred_len=4,
    channels=1,
    patch_len=4,
    stride=2,
    d_model=8,
    n_heads=2,
    n_layers=1,
    rng=np.random.default_rng(2),
)
pred_pt = patchtst(x_ts)
assert pred_dl.shape == y_ts.shape == pred_pt.shape == (4, 4, 1)
```

### 2.3 Painéis de drift, auditoria de equidade e leaderboard de `ExperimentRun`

Depois do treino, o Pandas acelera a análise operacional de modelos e execuções (veja também o
[Guia 20 sobre reprodutibilidade e `ExperimentRun`](20-reprodutibilidade-e-gestao-de-experimentos.md)):

- `evaluate_dataframe_drift`: calcula **PSI**, estatística **KS** de duas amostras, distância de
  **Wasserstein-1** e deslocamento de média por coluna, classificando automaticamente cada feature
  como `"ok"`, `"warning"` ou `"drift"`;
- `fairness_dataframe_report`: agrega contagem, acurácia, taxa de seleção, TPR e FPR por grupo
  sensível junto de `dp_diff` (paridade demográfica) e `eo_diff` (oportunidades igualadas);
- `history_to_dataframe`: transforma o histórico de métricas por época em `DataFrame`, com
  suavização exponencial opcional via `smooth_alpha`;
- `experiment_runs_to_dataframe`: varre um diretório de execuções do `ExperimentRun` e compila um
  leaderboard achatando hiperparâmetros (`cfg.*`) e métricas (`metric.*`).

```python
from minitorch.experiment import ExperimentRun
from minitorch.interop_pandas import (
    evaluate_dataframe_drift,
    experiment_runs_to_dataframe,
    fairness_dataframe_report,
    history_to_dataframe,
)

# 1. Monitoramento de deriva entre referência e lote de produção
cur_df = pd_mod.DataFrame(
    {
        "idade": np.random.default_rng(9).normal(35.0, 8.0, size=36).tolist(),
        "renda": np.random.default_rng(10).normal(11.0, 1.5, size=36).tolist(),
        "regiao": (["norte"] * 28) + (["sul"] * 4) + (["leste"] * 4),
    }
)
drift_df = evaluate_dataframe_drift(
    train_df,
    cur_df,
    num_cols=["idade", "renda"],
    cat_cols=["regiao"],
    bins=6,
    warn_psi=0.1,
    drift_psi=0.25,
    pandas_module=pd_mod,
)
assert len(drift_df) == 3 and "drift" in drift_df["status"].to_numpy().tolist()

# 2. Auditoria de equidade algorítmica por grupo sensível
audit_df = pd_mod.DataFrame(
    {
        "alvo": [1, 1, 0, 0, 1, 1, 0, 0],
        "pred": [1, 1, 0, 0, 1, 0, 0, 1],
        "regiao": ["norte", "norte", "norte", "norte", "sul", "sul", "sul", "sul"],
    }
)
fair_df = fairness_dataframe_report(
    audit_df, "alvo", "pred", "regiao", pandas_module=pd_mod
)
assert len(fair_df) == 2 and "dp_diff" in fair_df.columns and "eo_diff" in fair_df.columns

# 3. Histórico de treino com suavização exponencial (EMA)
hist_df = history_to_dataframe(
    {"loss": [0.95, 0.62, 0.41], "val_acc": [0.64, 0.81, 0.89]},
    smooth_alpha=0.5,
    pandas_module=pd_mod,
)
assert len(hist_df) == 3 and "loss_ema" in hist_df.columns

# 4. Leaderboard automático a partir de execuções ExperimentRun
runs_dir = Path("runs_guia23")
for run_name, lr_val, acc_val in (("mlp_a", 1e-2, 0.86), ("mlp_b", 3e-3, 0.91)):
    with ExperimentRun(runs_dir, run_name, {"lr": lr_val, "hidden": 32}, seed=42) as run:
        run.write_json("metrics.json", {"val_acc": acc_val, "val_loss": 1.0 - acc_val})
        run.record_artifact("metrics.json")

leaderboard_df = experiment_runs_to_dataframe(runs_dir, pandas_module=pd_mod)
assert len(leaderboard_df) == 2
assert "cfg.lr" in leaderboard_df.columns and "metric.val_acc" in leaderboard_df.columns
```

---

## 3. Onde o PyTorch brilha no MiniTorch

O MiniTorch foi desenhado para ser legível linha por linha sobre NumPy, enquanto o PyTorch lidera
em kernels compilados (CPU/CUDA/MPS) e implantação em produção. O módulo `minitorch.interop_torch`
cria uma ponte simétrica em quatro níveis:

| Capacidade | Funções em `minitorch.interop_torch` | Caso de uso principal |
|---|---|---|
| Ponte de tensores e pesos | `to_torch_tensor`, `from_torch_tensor`, `export_state_dict_to_torch`, `load_torch_state_dict` | Compartilhar lotes e pesos com PyTorch |
| Tradução bidirecional de arquiteturas | `convert_module_to_torch`, `convert_module_from_torch` | Migrar MLP/CNN/Norm/PEFT sem reescrever |
| Validação contra oráculo numérico | `verify_forward_backward_parity`, `verify_module_parity`, `verify_optimizer_step_parity` | Provar exatidão matemática de ops, redes e otimizadores |
| Produção e benchmarking | `save_torch_checkpoint`, `load_torch_checkpoint`, `export_torchscript`, `export_onnx_via_torch`, `benchmark_vs_pytorch` | Servir modelos em C++/ONNX e medir latência |

### 3.1 Tradução bidirecional de arquiteturas com fusão automática de LoRA e IA³

`convert_module_to_torch` e `convert_module_from_torch` traduzem recursivamente:

- **Contêineres**: `Sequential`, `ModuleList`, `ModuleDict`;
- **Camadas lineares, forma e embeddings**: `Linear`, `Bilinear`, `Flatten`, `Identity`, `Dropout`,
  `Embedding`;
- **Convoluções e pooling**: `Conv1d`, `Conv2d`, `ConvTranspose2d`, `MaxPool1d/2d`, `AvgPool1d/2d`,
  `AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`, `PixelShuffle`, `PixelUnshuffle`;
- **Normalização**: `BatchNorm1d/2d` (incluindo buffers `running_mean`, `running_var` e
  `num_batches_tracked`), `LayerNorm`, `GroupNorm`, `InstanceNorm2d`;
- **Ativações**: `ReLU`, `ReLU6`, `LeakyReLU`, `ELU`, `SELU`, `GELU`, `SiLU`, `Mish`, `Sigmoid`,
  `Hardsigmoid`, `Hardswish`, `Hardtanh`, `Tanh`, `Softplus`, `LogSigmoid`, `Softmax`, `LogSoftmax`;
- **Fusão PEFT sem overhead (`merge_peft=True`)**: `LoRALinear` (`W_eff = W + (alpha/r) * B @ A`) e
  `IA3Linear` (reescala das linhas ou colunas de `W` por `ia3_l`) são exportados diretamente como
  `torch.nn.Linear` limpos **sem mutar** o módulo MiniTorch original (`merged` permanece `False`).

```python
from minitorch import nn
from minitorch.interop_torch import (
    convert_module_from_torch,
    convert_module_to_torch,
    export_state_dict_to_torch,
    from_torch_tensor,
    load_torch_state_dict,
    to_torch_tensor,
)
from minitorch.nn.lora import LoRALinear
from minitorch.nn.peft import IA3Linear


class _StubTensor:
    def __init__(self, data, requires_grad=False):
        if isinstance(data, _StubTensor):
            arr = np.array(data._t.data, copy=True)
            self._t = mt.Tensor(arr, requires_grad=requires_grad, dtype=arr.dtype)
        elif isinstance(data, mt.Tensor):
            self._t = data
        else:
            arr = np.array(data, copy=True)
            self._t = mt.Tensor(arr, requires_grad=requires_grad, dtype=arr.dtype)

    @property
    def requires_grad(self):
        return self._t.requires_grad

    @requires_grad.setter
    def requires_grad(self, flag):
        self._t.requires_grad = bool(flag)

    @property
    def grad(self):
        return None if self._t.grad is None else _StubTensor(self._t.grad, False)

    @grad.setter
    def grad(self, val):
        self._t.grad = None if val is None else np.array(val.detach().cpu().numpy(), copy=True)

    def is_floating_point(self):
        return self._t.data.dtype.kind == "f"

    def to(self, device=None, *, dtype=None):
        dt = dtype if dtype is not None else (
            device if isinstance(device, (type, np.dtype)) else None
        )
        return _StubTensor(self._t.data.astype(np.dtype(dt)), self.requires_grad) if dt else self

    def detach(self):
        return _StubTensor(self._t.data, False)

    def requires_grad_(self, flag=True):
        self._t.requires_grad = bool(flag)
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._t.data

    def backward(self, grad=None):
        if grad is None:
            self._t.backward()
        else:
            self._t.backward(np.asarray(grad.detach().cpu().numpy(), dtype=self._t.data.dtype))

    def __matmul__(self, other):
        return _StubTensor(self._t @ other._t)

    def tanh(self):
        return _StubTensor(self._t.tanh())

    def sum(self):
        return _StubTensor(self._t.sum())


class Parameter(_StubTensor):
    def __init__(self, data, requires_grad=True):
        super().__init__(data, requires_grad=requires_grad)


class Module:
    def __init__(self):
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "training", True)

    def __setattr__(self, name, val):
        if isinstance(val, Parameter):
            self._parameters[name] = val
        elif isinstance(val, Module):
            self._modules[name] = val
        elif val is None and name in self._parameters:
            self._parameters.pop(name, None)
        object.__setattr__(self, name, val)

    def train(self, mode=True):
        object.__setattr__(self, "training", bool(mode))
        for child in self._modules.values():
            child.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def to(self, device=None, *, dtype=None):
        dt = dtype if dtype is not None else (
            device if isinstance(device, (type, np.dtype)) else None
        )
        if dt is not None:
            np_dt = np.dtype(dt)
            for name, p in list(self._parameters.items()):
                new_p = Parameter(p._t.data.astype(np_dt, copy=True), p.requires_grad)
                self._parameters[name] = new_p
                object.__setattr__(self, name, new_p)
            for child in self._modules.values():
                child.to(dtype=np_dt)
        return self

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

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def load_state_dict(self, state, strict=True):
        named = dict(self.named_parameters())
        for name, p in named.items():
            if name in state:
                p._t.data = np.asarray(state[name].detach().cpu().numpy(), dtype=p._t.data.dtype)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.weight = Parameter(np.zeros((out_features, in_features), dtype=np.float64))
        self.bias = Parameter(np.zeros(out_features, dtype=np.float64)) if bias else None

    def forward(self, x):
        out = x._t @ self.weight._t.T
        return _StubTensor(out + self.bias._t if self.bias is not None else out)


class ReLU(Module):
    def forward(self, x):
        return _StubTensor(F.relu(x._t))


class Sequential(Module):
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


class _StubSGD:
    def __init__(self, params, lr=0.01, momentum=0.0):
        self.params = list(params)
        self.lr, self.momentum = float(lr), float(momentum)
        self._buf = {}

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad.detach().cpu().numpy().copy()
            if self.momentum:
                buf = self._buf.get(id(p))
                buf = g.copy() if buf is None else self.momentum * buf + g
                self._buf[id(p)] = buf
                g = buf
            p._t.data = p._t.data - self.lr * g


class _StubTraced:
    def save(self, path):
        Path(path).write_bytes(b"MINITORCH_TORCHSCRIPT_STUB")


class _StubJit:
    @staticmethod
    def trace(mod, example_input):
        mod(example_input)
        return _StubTraced()


class _StubOnnx:
    @staticmethod
    def export(mod, example_input, path, **kwargs):
        mod(example_input)
        Path(path).write_bytes(b"MINITORCH_ONNX_STUB")


class _StubTorch:
    float32, float64, int64 = np.float32, np.float64, np.int64

    class nn:
        Module, Parameter, Linear, ReLU, Sequential = Module, Parameter, Linear, ReLU, Sequential

    class optim:
        SGD = _StubSGD

    jit = _StubJit
    onnx = _StubOnnx

    def __init__(self):
        self._saved = {}

    @staticmethod
    def as_tensor(arr):
        return _StubTensor(np.asarray(arr), False)

    @staticmethod
    def tanh(x):
        return x.tanh()

    @staticmethod
    def no_grad():
        return mt.no_grad()

    def save(self, obj, path):
        Path(path).write_bytes(b"MINITORCH_PT_STUB")
        self._saved[str(path)] = obj

    def load(self, path, map_location="cpu", weights_only=True):
        assert map_location == "cpu" and weights_only is True
        return self._saved[str(path)]


is_real_torch = importlib.util.find_spec("torch") is not None
if is_real_torch:
    import torch as th_mod
else:
    th_mod = _StubTorch()

# Round-trip de tensores e state_dict
t_mt = mt.Tensor(np.array([[1.0, -2.0], [3.0, 0.5]]), requires_grad=True)
t_back = from_torch_tensor(to_torch_tensor(t_mt, torch_module=th_mod))
assert t_back.requires_grad and np.allclose(t_back.data, t_mt.data)

mt_mlp = nn.Sequential(
    nn.Linear(4, 8, rng=np.random.default_rng(10)),
    nn.ReLU(),
    nn.Linear(8, 2, rng=np.random.default_rng(11)),
)
x_sample = np.random.default_rng(12).standard_normal((3, 4))
th_mlp = convert_module_to_torch(mt_mlp, torch_module=th_mod)
mt_roundtrip = convert_module_from_torch(th_mlp)
assert np.allclose(mt_roundtrip(mt.Tensor(x_sample)).data, mt_mlp(mt.Tensor(x_sample)).data)

mt_loaded = nn.Sequential(
    nn.Linear(4, 8, rng=np.random.default_rng(20)),
    nn.ReLU(),
    nn.Linear(8, 2, rng=np.random.default_rng(21)),
)
load_torch_state_dict(mt_loaded, export_state_dict_to_torch(mt_mlp, torch_module=th_mod))
assert np.allclose(mt_loaded(mt.Tensor(x_sample)).data, mt_mlp(mt.Tensor(x_sample)).data)

# Fusão zero-overhead de LoRALinear e IA3Linear para torch.nn.Linear
lora = LoRALinear(nn.Linear(4, 3, rng=np.random.default_rng(30)), r=2, alpha=4.0)
lora.lora_B.data = np.random.default_rng(31).normal(0.0, 0.2, size=lora.lora_B.shape)
th_lora_fused = convert_module_to_torch(lora, merge_peft=True, torch_module=th_mod)
assert not lora.merged and type(th_lora_fused).__name__ == "Linear"
assert np.allclose(
    lora(mt.Tensor(x_sample)).data,
    th_lora_fused(to_torch_tensor(x_sample, torch_module=th_mod)).detach().cpu().numpy(),
    atol=1e-10,
)

ia3 = IA3Linear(nn.Linear(4, 3, rng=np.random.default_rng(32)))
ia3.ia3_l.data = np.array([1.2, 0.7, 1.5], dtype=ia3.ia3_l.data.dtype)
th_ia3_fused = convert_module_to_torch(ia3, merge_peft=True, torch_module=th_mod)
assert not ia3.merged and type(th_ia3_fused).__name__ == "Linear"
assert np.allclose(
    ia3(mt.Tensor(x_sample)).data,
    th_ia3_fused(to_torch_tensor(x_sample, torch_module=th_mod)).detach().cpu().numpy(),
    atol=1e-10,
)
```

### 3.2 Validação numérica contra oráculo PyTorch (forward, backward e otimizadores)

Além do `gradcheck` por diferenças finitas, o PyTorch atua como **oráculo diferencial exato** para
novas operações, módulos compostos e otimizadores:

- `verify_forward_backward_parity`: valida saída forward e gradientes em relação a cada entrada;
- `verify_module_parity`: sincroniza pesos (`sync_weights=True`) e compara saída, gradientes de
  entrada e o gradiente de **cada parâmetro nomeado**;
- `verify_optimizer_step_parity`: aplica exatamente a mesma sequência de gradientes por `K` passos
  em ambos os otimizadores e verifica se as trajetórias de parâmetros coincidem.

```python
from minitorch.interop_torch import (
    verify_forward_backward_parity,
    verify_module_parity,
    verify_optimizer_step_parity,
)

a_in = np.random.default_rng(40).standard_normal((3, 4))
b_in = np.random.default_rng(41).standard_normal((4, 2))
op_parity = verify_forward_backward_parity(
    lambda a, b: (a @ b).tanh().sum(),
    lambda a, b: th_mod.tanh(a @ b).sum(),
    [a_in, b_in],
    torch_module=th_mod,
)
assert op_parity["passed"] and op_parity["max_output_diff"] < 1e-10

mod_parity = verify_module_parity(
    mt_mlp, th_mlp, [x_sample], sync_weights=True, torch_module_lib=th_mod
)
assert mod_parity["passed"] and max(mod_parity["max_param_grad_diffs"].values()) < 1e-10

init_w = [np.array([1.5, -2.0, 0.5], dtype=np.float64)]
grad_seq = [
    [np.array([0.2, -0.4, 0.1], dtype=np.float64)],
    [np.array([-0.1, 0.3, 0.25], dtype=np.float64)],
    [np.array([0.05, -0.15, -0.2], dtype=np.float64)],
]
opt_parity = verify_optimizer_step_parity(
    lambda ps: mt.optim.SGD(ps, lr=0.1, momentum=0.9),
    lambda ps: th_mod.optim.SGD(ps, lr=0.1, momentum=0.9),
    init_w,
    grad_seq,
    torch_module=th_mod,
)
assert opt_parity["passed"] and opt_parity["steps"] == 3
```

### 3.3 Checkpoints seguros `.pt`, exportação TorchScript/ONNX e benchmark comparativo

Para levar um modelo prototipado no MiniTorch à produção ou comparar latências:

- `save_torch_checkpoint` e `load_torch_checkpoint` gravam e carregam `.pt` usando
  `weights_only=True` e `map_location="cpu"`, evitando execução arbitrária de `pickle`;
- `export_torchscript` converte o módulo, coloca em `.eval()`, executa `torch.jit.trace` e grava o
  artefato `.pt` pronto para `libtorch` (C++) ou serving sem código Python;
- `export_onnx_via_torch` exporta o grafo para `.onnx` (padrão `opset_version=17`) para ONNX
  Runtime, TensorRT ou WebGPU;
- `benchmark_vs_pytorch` mede `minitorch_ms`, `torch_ms`, `ratio_mt_over_torch` e `max_output_diff`
  em execuções aquecidas (`warmup`) e repetidas (`repeats`).

```python
from minitorch.interop_torch import (
    benchmark_vs_pytorch,
    export_onnx_via_torch,
    export_torchscript,
    load_torch_checkpoint,
    save_torch_checkpoint,
)

# Checkpoint .pt seguro com weights_only=True
ckpt_path = save_torch_checkpoint(mt_mlp, "mlp_weights.pt", torch_module=th_mod)
mt_from_ckpt = nn.Sequential(
    nn.Linear(4, 8, rng=np.random.default_rng(50)),
    nn.ReLU(),
    nn.Linear(8, 2, rng=np.random.default_rng(51)),
)
load_torch_checkpoint(mt_from_ckpt, ckpt_path, strict=True, torch_module=th_mod)
assert ckpt_path.is_file()
assert np.allclose(mt_from_ckpt(mt.Tensor(x_sample)).data, mt_mlp(mt.Tensor(x_sample)).data)

# Exportação TorchScript (.pt) e ONNX (.onnx)
ts_path = export_torchscript(mt_mlp, x_sample, "mlp_traced.pt", torch_module=th_mod)
assert ts_path.is_file()

onnx_ready = (
    is_real_torch
    and importlib.util.find_spec("onnx") is not None
    and importlib.util.find_spec("onnxscript") is not None
)
onnx_backend = th_mod if onnx_ready else _StubTorch()
onnx_path = export_onnx_via_torch(
    mt_mlp, x_sample, "mlp_model.onnx", opset_version=17, torch_module=onnx_backend
)
assert onnx_path.is_file()

# Benchmark comparativo MiniTorch vs PyTorch
bench = benchmark_vs_pytorch(
    mt_mlp, [x_sample], repeats=6, warmup=1, device="cpu", torch_module=th_mod
)
assert bench["repeats"] == 6 and bench["max_output_diff"] < 1e-10
```

---

## 4. Exemplos executáveis e referências

- [`examples/pandas_tabular_timeseries_demo.py`](../../examples/pandas_tabular_timeseries_demo.py)
  — fluxo ponta a ponta com `DataFramePreprocessor`, `split_dataframe`, `FTTransformer`,
  `timeseries_from_dataframe` multi-entidade + `RevIN`/`DLinear`, drift, equidade e histórico.
- [`examples/pytorch_bridge_parity_demo.py`](../../examples/pytorch_bridge_parity_demo.py) — ponte
  de tensores, `state_dict`, tradução bidirecional com fusão `LoRALinear`, paridade forward/backward
  e benchmark comparativo.
- Referências de API: [`minitorch.interop_pandas`](../referencia/minitorch.interop_pandas.md) e
  [`minitorch.interop_torch`](../referencia/minitorch.interop_torch.md).
- Decisões de arquitetura: [ADR 0001](../adr/0001-numpy-runtime.md),
  [ADR 0029](../adr/0029-interoperabilidade-opcional-pandas-pytorch.md) e
  [Guia 22 — Expansões avançadas (v11)](22-novos-modulos-v11.md).
