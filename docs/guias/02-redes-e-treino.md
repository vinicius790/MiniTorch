# Guia 2 — Redes, otimização e treino

Da anatomia de um `Module` ao `Trainer` com callbacks, passando por grupos de
parâmetros, schedulers, checkpoints e poda.

## 1. Anatomia de um módulo

```python
import numpy as np
import minitorch as mt
from minitorch import nn, optim


class Classificador(nn.Module):
    def __init__(self):
        super().__init__()
        self.corpo = nn.Sequential(nn.Linear(2, 32), nn.BatchNorm1d(32), nn.ReLU())
        self.cabeca = nn.Linear(32, 3)

    def forward(self, x):
        return self.cabeca(self.corpo(x))


model = Classificador()
print(model)  # repr no estilo PyTorch
print([n for n, _ in model.named_parameters()])  # corpo.0.weight, ..., cabeca.bias
print([n for n, _ in model.named_buffers()])  # médias móveis do BatchNorm
print(nn.utils.summary(model, np.zeros((4, 2))))  # tabela de camadas e shapes
```

- atribuir `nn.Parameter`/`nn.Module` a um atributo **registra** (via `__setattr__`);
- `register_buffer` guarda estado não treinável (entra no `state_dict`);
- `train()`/`eval()` alternam Dropout e BatchNorm em toda a árvore;
- `apply(fn)` + `nn.init` reinicializam pesos:

```python
model.apply(
    lambda m: (
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu") if isinstance(m, nn.Linear) else None
    )
)
```

## 2. Grupos de parâmetros e otimizadores

```python
opt = optim.AdamW(
    [
        {"params": model.corpo.parameters(), "lr": 1e-3},  # corpo: lr menor
        {"params": model.cabeca.parameters(), "weight_decay": 0.0},
    ],
    lr=1e-2,
    weight_decay=1e-2,
)
print(opt)
```

Disponíveis: `SGD` (momentum, Nesterov), `Adam` (AMSGrad), `AdamW`, `Adamax`,
`NAdam`, `RAdam`, `RMSprop`, `Adadelta`, `Adagrad`, `Lion`. Todos guardam o estado
sob demanda e têm `state_dict()`/`load_state_dict()`.

## 3. Schedulers

```python
from minitorch.optim import lr_scheduler as S

opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
warmup = S.LinearLR(opt, start_factor=0.1, total_iters=3)
cosine = S.CosineAnnealingLR(opt, T_max=17)
sched = S.SequentialLR(opt, [warmup, cosine], milestones=[3])  # warmup + cosseno
lrs = []
for epoch in range(20):
    lrs.append(round(opt.lr, 4))
    sched.step()
print(lrs[:5], "...", lrs[-2:])
```

Por época: `StepLR`, `MultiStepLR`, `ExponentialLR`, `ConstantLR`, `LinearLR`,
`PolynomialLR`, `CosineAnnealingLR`, `CosineAnnealingWarmRestarts`, `LambdaLR`,
`SequentialLR`, `ReduceLROnPlateau`. Por lote: `OneCycleLR`, `CyclicLR`.

## 4. O Trainer

```python
from minitorch import data, metrics
from minitorch.training import CSVLogger, EarlyStopping, Trainer

X, y = mt.datasets.make_spirals(n_samples=300, n_classes=3, seed=0)
treino, val = data.random_split(data.TensorDataset(X, y), [0.8, 0.2], seed=0)
model = Classificador()
trainer = Trainer(
    model,
    optim.Adam(model.parameters(), lr=0.01),
    nn.CrossEntropyLoss(),
    metrics={"acc": metrics.accuracy},
    callbacks=[EarlyStopping("val_acc", mode="max", patience=5), CSVLogger("treino.csv")],
    grad_clip_norm=5.0,
)
hist = trainer.fit(
    data.DataLoader(treino, 32, shuffle=True, seed=0),
    epochs=30,
    val_loader=data.DataLoader(val, 64),
)
print(len(hist["loss"]), "épocas; melhor val_acc =", max(hist["val_acc"]))
```

O `Trainer` cuida de `train()/eval()`, `zero_grad`, backward, clipping,
**acumulação de gradiente** (`accumulation_steps`), métricas ponderadas pelo
tamanho do lote e da ordem dos callbacks. Callbacks prontos: `History`,
`EarlyStopping` (restaura os melhores pesos), `ModelCheckpoint`,
`LRSchedulerCallback` (por época ou por lote), `CSVLogger`, `ProgressPrinter` e
`LambdaCallback`.

## 5. Checkpoints

```python
ckpt = {f"model.{k}": v for k, v in model.state_dict().items()}
ckpt.update({f"optim.{k}": v for k, v in trainer.optimizer.state_dict().items()})
caminho = mt.save(ckpt, "checkpoint.npz")  # ZIP de .npy, sem pickle, escrita atômica
estado = mt.load(caminho)
model.load_state_dict({k[6:]: v for k, v in estado.items() if k.startswith("model.")})
```

## 6. Poda (pruning)

```python
camada = nn.Linear(64, 64)
nn.prune.l1_unstructured(camada, "weight", amount=0.7)  # zera os 70% menores |w|
print(nn.prune.sparsity(camada.weight))  # o forward usa weight_orig · weight_mask
nn.prune.remove(camada, "weight")  # torna a poda permanente
```

A máscara é aplicada por um *forward pre-hook*; o gradiente das posições podadas
é zero, então o ajuste fino só mexe nos pesos vivos (veja `examples/pruning_demo.py`).


## Retomar o DataLoader entre épocas (5.0.0)

Para repetir a próxima época após uma interrupção, salve o estado do loader **depois de consumir a época inteira**. O estado inclui a permutação/RNG do sampler e os geradores `rng` públicos dos transforms compatíveis. Não inclui o estado do modelo ou do otimizador; salve esses objetos em seu próprio checkpoint.

```python
import numpy as np
from minitorch.data import DataLoader, TensorDataset

resume_data = TensorDataset(np.arange(8.0))
loader = DataLoader(resume_data, batch_size=2, shuffle=True, seed=123)
for _batch in loader:  # consome a época completa
    pass
loader.save_state("checkpoints/loader-state.npz")

# Em outra execução, reconstrua o mesmo dataset e configuração:
resumed = DataLoader(resume_data, batch_size=2, shuffle=True, seed=123)
resumed.load_state("checkpoints/loader-state.npz")
for batch in resumed:
    print(batch[0].shape)  # consome a próxima época retomada
```

O arquivo contém JSON dentro de NPZ e é carregado com `allow_pickle=False`. O loader rejeita estado incompatível e não permite salvar durante uma iteração ativa. Para os detalhes e limitações de fingerprints de datasets customizados, veja [MIGRACAO_5.md](../MIGRACAO_5.md).
