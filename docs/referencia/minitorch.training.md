# `minitorch.training` — Trainer e callbacks

Loop de treino reutilizável com callbacks (no espírito do Keras/Lightning, em pequeno).

| Nome | Tipo | Descrição |
|---|---|---|
| [`Callback`](#callback) | classe | Ganchos chamados pelo ``Trainer``; sobrescreva só o que precisar. |
| [`History`](#history) | classe | Guarda os logs de cada época: ``history["val_loss"]`` é uma lista. |
| [`EarlyStopping`](#earlystopping) | classe | Interrompe o treino quando ``monitor`` não melhora por ``patience`` épocas e, por padrão, restaura os pesos da melhor época. |
| [`ModelCheckpoint`](#modelcheckpoint) | classe | Salva o ``state_dict`` em ``filepath`` (pode usar ``{epoch}`` e nomes de métricas, ex.: ``"ckpt_{epoch:02d}_{val_loss:.3f}.npz"``). |
| [`LRSchedulerCallback`](#lrschedulercallback) | classe | Chama ``scheduler.step()`` por época (padrão) ou por lote (``interval="batch"``); ``ReduceLROnPlateau`` recebe a métrica ``monitor``. |
| [`CSVLogger`](#csvlogger) | classe | Grava uma linha por época (``epoch`` + todos os logs) num CSV. |
| [`JSONLLogger`](#jsonllogger) | classe | Logger de experimentos em JSON Lines sem dependências externas. |
| [`TrainingCheckpoint`](#trainingcheckpoint) | classe | Checkpoint de retomada completa, incluindo DataLoader, RNG e otimizador. |
| [`save_training_checkpoint`](#save_training_checkpoint) | função | Salva estado completo e não executável de uma execução em um único NPZ. |
| [`load_training_checkpoint`](#load_training_checkpoint) | função | Restaura checkpoint; valida tipos/estados antes de aplicar os componentes. |
| [`ProgressPrinter`](#progressprinter) | classe | Imprime os logs a cada ``every`` épocas (e na última). |
| [`LambdaCallback`](#lambdacallback) | classe | Callback a partir de funções soltas (todas opcionais). |
| [`SVGReport`](#svgreport) | classe | Relatório HTML com as curvas (SVG) de todas as métricas registradas. |
| [`Trainer`](#trainer) | classe | Treina ``model`` com ``optimizer`` e ``loss_fn(saída, alvo)``. |

## Detalhes

### Callback

```python
Callback()
```

Ganchos chamados pelo ``Trainer``; sobrescreva só o que precisar.

### History

```python
History() -> 'None'
```

Guarda os logs de cada época: ``history["val_loss"]`` é uma lista.

### EarlyStopping

```python
EarlyStopping(monitor: 'str' = 'val_loss', mode: 'str' = 'min', patience: 'int' = 5, min_delta: 'float' = 0.0, restore_best_weights: 'bool' = True) -> 'None'
```

Interrompe o treino quando ``monitor`` não melhora por ``patience`` épocas e, por padrão, restaura os pesos da melhor época.

### ModelCheckpoint

```python
ModelCheckpoint(filepath: 'Union[str, os.PathLike]', monitor: 'str' = 'val_loss', mode: 'str' = 'min', save_best_only: 'bool' = True, include_optimizer: 'bool' = False) -> ...)
```

Salva o ``state_dict`` em ``filepath`` (pode usar ``{epoch}`` e nomes de métricas, ex.: ``"ckpt_{epoch:02d}_{val_loss:.3f}.npz"``).

### LRSchedulerCallback

```python
LRSchedulerCallback(scheduler: 'Any', interval: 'str' = 'epoch', monitor: 'str' = 'val_loss') -> 'None'
```

Chama ``scheduler.step()`` por época (padrão) ou por lote (``interval="batch"``); ``ReduceLROnPlateau`` recebe a métrica ``monitor``.

### CSVLogger

```python
CSVLogger(filename: 'Union[str, os.PathLike]', separator: 'str' = ',') -> 'None'
```

Grava uma linha por época (``epoch`` + todos os logs) num CSV.

### JSONLLogger

```python
JSONLLogger(filename: 'Union[str, os.PathLike]', run_name: 'Optional[str]' = None) -> 'None'
```

Logger de experimentos em JSON Lines sem dependências externas.

### TrainingCheckpoint

```python
TrainingCheckpoint(filepath: 'Union[str, os.PathLike]', *, scheduler: 'Optional[Any]' = None, every: 'int' = 1, extra: 'Optional[Dict[str, Any]]' = None) -> 'None'
```

Checkpoint de retomada completa, incluindo DataLoader, RNG e otimizador.

### save_training_checkpoint

```python
save_training_checkpoint(path: 'Union[str, os.PathLike]', trainer: 'Trainer', *, train_loader: 'Optional[Any]' = None, scheduler: 'Optional[Any]' = None, extra: 'Optional[Dict[str, ...)
```

Salva estado completo e não executável de uma execução em um único NPZ.

### load_training_checkpoint

```python
load_training_checkpoint(path: 'Union[str, os.PathLike]', trainer: 'Trainer', *, train_loader: 'Optional[Any]' = None, scheduler: 'Optional[Any]' = None) -> 'Dict[str, Any]'
```

Restaura checkpoint; valida tipos/estados antes de aplicar os componentes.

### ProgressPrinter

```python
ProgressPrinter(every: 'int' = 1, printer: 'Callable[[str], Any]' = <built-in function print>) -> 'None'
```

Imprime os logs a cada ``every`` épocas (e na última).

### LambdaCallback

```python
LambdaCallback(on_train_begin: 'Optional[Callable[..., Any]]' = None, on_train_end: 'Optional[Callable[..., Any]]' = None, on_epoch_begin: 'Optional[Callable[..., Any]]' =...)
```

Callback a partir de funções soltas (todas opcionais).

### SVGReport

```python
SVGReport(path: 'Union[str, os.PathLike]', every: 'int' = 0, title: 'str' = 'Treino') -> 'None'
```

Relatório HTML com as curvas (SVG) de todas as métricas registradas.

### Trainer

```python
Trainer(model: 'Module', optimizer: 'Optimizer', loss_fn: 'Callable[[Tensor, Any], Tensor]', metrics: 'Optional[Dict[str, MetricFn]]' = None, callbacks: 'Optional[S...)
```

Treina ``model`` com ``optimizer`` e ``loss_fn(saída, alvo)``.
