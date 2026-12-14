"""Loop de treino reutilizável com callbacks (no espírito do Keras/Lightning, em pequeno).

::

    trainer = Trainer(model, optim.Adam(model.parameters()), nn.CrossEntropyLoss(),
                      metrics={"acc": metrics.accuracy},
                      callbacks=[EarlyStopping("val_acc", mode="max", patience=5)])
    history = trainer.fit(train_loader, epochs=50, val_loader=val_loader)
    print(history["val_acc"][-1])

O ``Trainer`` cuida de ``train()/eval()``, ``zero_grad``, backward, clipping de
gradiente, acumulação de gradiente, métricas ponderadas pelo tamanho do lote,
avaliação sem fita e da ordem das chamadas dos callbacks.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from minitorch.data import DataLoader
from minitorch.nn.module import Module
from minitorch.nn.utils import clip_grad_norm_
from minitorch.optim.lr_scheduler import ReduceLROnPlateau
from minitorch.optim.optimizer import Optimizer
from minitorch.reproducibility import capture_rng_state, restore_rng_state
from minitorch.serialization import save
from minitorch.tensor import Tensor, get_rng, no_grad

__all__ = [
    "Callback",
    "History",
    "EarlyStopping",
    "ModelCheckpoint",
    "LRSchedulerCallback",
    "CSVLogger",
    "JSONLLogger",
    "TrainingCheckpoint",
    "save_training_checkpoint",
    "load_training_checkpoint",
    "ProgressPrinter",
    "LambdaCallback",
    "SVGReport",
    "Trainer",
]

Logs = Dict[str, float]
MetricFn = Callable[[Tensor, Any], float]


class Callback:
    """Ganchos chamados pelo ``Trainer``; sobrescreva só o que precisar."""

    def on_train_begin(self, trainer: Trainer) -> None:
        pass

    def on_train_end(self, trainer: Trainer) -> None:
        pass

    def on_epoch_begin(self, trainer: Trainer, epoch: int) -> None:
        pass

    def on_epoch_end(self, trainer: Trainer, epoch: int, logs: Logs) -> None:
        pass

    def on_batch_end(self, trainer: Trainer, step: int, logs: Logs) -> None:
        pass


def _improved(value: float, best: float, mode: str, min_delta: float) -> bool:
    if mode == "min":
        return value < best - min_delta
    return value > best + min_delta


def _check_mode(mode: str) -> None:
    if mode not in ("min", "max"):
        raise ValueError(f"mode deve ser 'min' ou 'max'; recebeu {mode!r}")


def _get(logs: Logs, key: str) -> float:
    if key not in logs:
        raise KeyError(f"métrica {key!r} não está nos logs (disponíveis: {sorted(logs)})")
    return float(logs[key])


class History(Callback):
    """Guarda os logs de cada época: ``history["val_loss"]`` é uma lista."""

    def __init__(self) -> None:
        self.history: Dict[str, List[float]] = {}
        self.epochs: List[int] = []

    def on_train_begin(self, trainer: Trainer) -> None:
        self.history, self.epochs = {}, []

    def on_epoch_end(self, trainer: Trainer, epoch: int, logs: Logs) -> None:
        self.epochs.append(epoch)
        for key, value in logs.items():
            self.history.setdefault(key, []).append(float(value))

    def __getitem__(self, key: str) -> List[float]:
        return self.history[key]

    def __contains__(self, key: object) -> bool:
        return key in self.history

    def best(self, key: str, mode: str = "min") -> Tuple[int, float]:
        """(época, valor) do melhor resultado de ``key``."""
        _check_mode(mode)
        values = self.history[key]
        i = int(np.argmin(values) if mode == "min" else np.argmax(values))
        return self.epochs[i], values[i]


class EarlyStopping(Callback):
    """Interrompe o treino quando ``monitor`` não melhora por ``patience`` épocas e,
    por padrão, restaura os pesos da melhor época."""

    def __init__(
        self,
        monitor: str = "val_loss",
        mode: str = "min",
        patience: int = 5,
        min_delta: float = 0.0,
        restore_best_weights: bool = True,
    ) -> None:
        _check_mode(mode)
        if (
            isinstance(patience, bool)
            or not isinstance(patience, (int, np.integer))
            or patience < 1
        ):
            raise ValueError(f"patience deve ser um inteiro >= 1; recebeu {patience!r}")
        if (
            isinstance(min_delta, bool)
            or not isinstance(min_delta, (int, float, np.number))
            or not math.isfinite(float(min_delta))
            or min_delta < 0
        ):
            raise ValueError("min_delta deve ser um número finito >= 0")
        if not isinstance(restore_best_weights, bool):
            raise TypeError("restore_best_weights deve ser bool")
        self.monitor, self.mode, self.patience = monitor, mode, int(patience)
        self.min_delta, self.restore_best_weights = float(min_delta), restore_best_weights
        self.best = math.inf if mode == "min" else -math.inf
        self.wait = 0
        self.best_epoch: Optional[int] = None
        self.stopped_epoch: Optional[int] = None
        self._best_state: Optional[Dict[str, np.ndarray]] = None

    def on_train_begin(self, trainer: Trainer) -> None:
        self.best = math.inf if self.mode == "min" else -math.inf
        self.wait, self.best_epoch, self.stopped_epoch, self._best_state = 0, None, None, None

    def on_epoch_end(self, trainer: Trainer, epoch: int, logs: Logs) -> None:
        value = _get(logs, self.monitor)
        if _improved(value, self.best, self.mode, self.min_delta):
            self.best, self.wait, self.best_epoch = value, 0, epoch
            if self.restore_best_weights:
                self._best_state = trainer.model.state_dict()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                trainer.stop_training = True
                self.stopped_epoch = epoch

    def on_train_end(self, trainer: Trainer) -> None:
        if self.restore_best_weights and self._best_state is not None:
            trainer.model.load_state_dict(self._best_state)


class ModelCheckpoint(Callback):
    """Salva o ``state_dict`` em ``filepath`` (pode usar ``{epoch}`` e nomes de métricas,
    ex.: ``"ckpt_{epoch:02d}_{val_loss:.3f}.npz"``)."""

    def __init__(
        self,
        filepath: Union[str, os.PathLike],
        monitor: str = "val_loss",
        mode: str = "min",
        save_best_only: bool = True,
        include_optimizer: bool = False,
    ) -> None:
        _check_mode(mode)
        self.filepath = str(filepath)
        self.monitor, self.mode = monitor, mode
        self.save_best_only, self.include_optimizer = save_best_only, include_optimizer
        self.best = math.inf if mode == "min" else -math.inf
        self.saved: List[str] = []
        self.best_path: Optional[str] = None

    def on_epoch_end(self, trainer: Trainer, epoch: int, logs: Logs) -> None:
        if self.save_best_only:
            value = _get(logs, self.monitor)
            if not _improved(value, self.best, self.mode, 0.0):
                return
            self.best = value
        path = self.filepath.format(epoch=epoch, **logs)
        if self.include_optimizer:
            state = {f"model.{k}": v for k, v in trainer.model.state_dict().items()}
            state.update({f"optim.{k}": v for k, v in trainer.optimizer.state_dict().items()})
        else:
            state = dict(trainer.model.state_dict())
        written = str(save(state, path))
        self.saved.append(written)
        self.best_path = written


class LRSchedulerCallback(Callback):
    """Chama ``scheduler.step()`` por época (padrão) ou por lote (``interval="batch"``);
    ``ReduceLROnPlateau`` recebe a métrica ``monitor``."""

    def __init__(self, scheduler: Any, interval: str = "epoch", monitor: str = "val_loss") -> None:
        if interval not in ("epoch", "batch"):
            raise ValueError(f"interval deve ser 'epoch' ou 'batch'; recebeu {interval!r}")
        if interval == "batch" and isinstance(scheduler, ReduceLROnPlateau):
            raise ValueError("ReduceLROnPlateau só faz sentido por época")
        self.scheduler, self.interval, self.monitor = scheduler, interval, monitor

    def on_batch_end(self, trainer: Trainer, step: int, logs: Logs) -> None:
        if self.interval == "batch":
            self.scheduler.step()

    def on_epoch_end(self, trainer: Trainer, epoch: int, logs: Logs) -> None:
        if self.interval != "epoch":
            return
        if isinstance(self.scheduler, ReduceLROnPlateau):
            self.scheduler.step(_get(logs, self.monitor))
        else:
            self.scheduler.step()


class CSVLogger(Callback):
    """Grava uma linha por época (``epoch`` + todos os logs) num CSV."""

    def __init__(self, filename: Union[str, os.PathLike], separator: str = ",") -> None:
        self.filename = str(filename)
        self.separator = separator
        self._keys: Optional[List[str]] = None

    def on_train_begin(self, trainer: Trainer) -> None:
        self._keys = None
        open(self.filename, "w", encoding="utf-8").close()

    def on_epoch_end(self, trainer: Trainer, epoch: int, logs: Logs) -> None:
        with open(self.filename, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter=self.separator)
            if self._keys is None:
                self._keys = sorted(logs)
                writer.writerow(["epoch", *self._keys])
            writer.writerow([epoch, *[f"{logs.get(k, float('nan')):.6g}" for k in self._keys]])


class JSONLLogger(Callback):
    """Logger de experimentos em JSON Lines sem dependências externas.

    Cada execução acrescenta eventos `run_start`, `epoch` e `run_end` ao arquivo;
    não sobrescreve execuções anteriores. O cabeçalho registra versão, Python,
    NumPy, plataforma, modelo, número de parâmetros e otimizador.
    """

    def __init__(self, filename: Union[str, os.PathLike], run_name: Optional[str] = None) -> None:
        self.filename = str(filename)
        self.run_name = run_name
        self._started = False

    @staticmethod
    def _write(stream: Any, payload: Dict[str, Any]) -> None:
        texto = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write(texto + "\n")
        stream.flush()

    def on_train_begin(self, trainer: Trainer) -> None:
        from minitorch import __version__

        os.makedirs(os.path.dirname(os.path.abspath(self.filename)), exist_ok=True)
        metadata = {
            "event": "run_start",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_name": self.run_name,
            "minitorch_version": __version__,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "model": type(trainer.model).__qualname__,
            "optimizer": type(trainer.optimizer).__qualname__,
            "parameters": trainer.model.num_parameters(),
            "trainable_parameters": trainer.model.num_parameters(trainable_only=True),
            "optimizer_lr": trainer.optimizer.lr,
        }
        with open(self.filename, "a", encoding="utf-8") as stream:
            self._write(stream, metadata)
        self._started = True

    def on_epoch_end(self, trainer: Trainer, epoch: int, logs: Logs) -> None:
        if not self._started:
            raise RuntimeError("JSONLLogger recebeu epoch_end antes de train_begin")
        payload = {
            "event": "epoch",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_name": self.run_name,
            "epoch": epoch,
            "global_step": trainer.global_step,
            "metrics": {key: float(value) for key, value in logs.items()},
        }
        with open(self.filename, "a", encoding="utf-8") as stream:
            self._write(stream, payload)

    def on_train_end(self, trainer: Trainer) -> None:
        if self._started:
            with open(self.filename, "a", encoding="utf-8") as stream:
                self._write(
                    stream,
                    {
                        "event": "run_end",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "run_name": self.run_name,
                        "epoch": trainer.epoch,
                        "global_step": trainer.global_step,
                        "stopped_early": trainer.stop_training,
                    },
                )
        self._started = False


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"estado contém valor não serializável em JSON: {type(value).__name__}")


def _module_generators(model: Module) -> Dict[str, Any]:
    states: Dict[str, Any] = {}
    for module_name, module in model.named_modules():
        for attribute, value in vars(module).items():
            if isinstance(value, np.random.Generator):
                key = f"{module_name}:{attribute}"
                states[key] = _json_safe(value.bit_generator.state)
    return states


def save_training_checkpoint(
    path: Union[str, os.PathLike],
    trainer: Trainer,
    *,
    train_loader: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Salva estado completo e não executável de uma execução em um único NPZ.

    Inclui pesos/buffers, otimizador, scheduler opcional, época, passo global,
    RNG global do MiniTorch, RNGs dos módulos e estado do DataLoader. O formato
    usa NPZ + JSON, sem pickle. O DataLoader precisa estar entre épocas.
    """
    loader = (
        train_loader if train_loader is not None else getattr(trainer, "_active_train_loader", None)
    )
    loader_state = None if loader is None else loader.state_dict()
    scheduler_state = None if scheduler is None else scheduler.state_dict()
    metadata = {
        "schema_version": 1,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "minitorch_version": __import__("minitorch").__version__,
        "trainer": {
            "epoch": int(trainer.epoch),
            "global_step": int(trainer.global_step),
            "total_epochs": int(trainer.total_epochs),
        },
        "model_type": type(trainer.model).__qualname__,
        "optimizer_type": type(trainer.optimizer).__qualname__,
        "scheduler_type": None if scheduler is None else type(scheduler).__qualname__,
        "loader_state": None if loader_state is None else _json_safe(loader_state),
        "scheduler_state": None if scheduler_state is None else _json_safe(scheduler_state),
        # Mantém os campos legados para leitores 5.1.x e adiciona estado
        # abrangente (Python random, NumPy legado, MiniTorch e RNGs de módulos).
        "global_rng_state": _json_safe(get_rng().bit_generator.state),
        "module_rng_states": _module_generators(trainer.model),
        "rng_state": capture_rng_state(trainer.model),
        "extra": _json_safe(extra or {}),
    }
    payload: Dict[str, Any] = {
        "__metadata_json__": np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False))
    }
    payload.update({f"model.{key}": value for key, value in trainer.model.state_dict().items()})
    payload.update(
        {f"optimizer.{key}": value for key, value in trainer.optimizer.state_dict().items()}
    )
    if scheduler is not None:
        for key, value in scheduler_state.items():
            payload[f"scheduler.{key}"] = np.asarray(value)
    written = save(payload, path)
    return str(written)


def load_training_checkpoint(
    path: Union[str, os.PathLike],
    trainer: Trainer,
    *,
    train_loader: Optional[Any] = None,
    scheduler: Optional[Any] = None,
) -> Dict[str, Any]:
    """Restaura checkpoint; valida tipos/estados antes de aplicar os componentes.

    A função é estrita: se o checkpoint contém DataLoader ou scheduler, os objetos
    correspondentes devem ser fornecidos. Retorna os metadados e `extra` salvos.
    """
    from minitorch.serialization import load

    archive = load(path)
    if "__metadata_json__" not in archive:
        raise ValueError("checkpoint não contém metadados")
    raw = np.asarray(archive.pop("__metadata_json__"))
    if raw.ndim != 0 or raw.dtype.kind not in "US":
        raise ValueError("metadados do checkpoint inválidos")
    metadata = json.loads(str(raw.item()))
    if metadata.get("schema_version") != 1:
        raise ValueError("versão de schema do checkpoint não suportada")
    if metadata.get("model_type") != type(trainer.model).__qualname__:
        raise ValueError("tipo de modelo incompatível com checkpoint")
    if metadata.get("optimizer_type") != type(trainer.optimizer).__qualname__:
        raise ValueError("tipo de otimizador incompatível com checkpoint")
    if metadata.get("loader_state") is not None and train_loader is None:
        raise ValueError("checkpoint contém DataLoader; forneça train_loader")
    if metadata.get("scheduler_state") is not None and scheduler is None:
        raise ValueError("checkpoint contém scheduler; forneça scheduler")
    if scheduler is not None and metadata.get("scheduler_type") != type(scheduler).__qualname__:
        raise ValueError("tipo de scheduler incompatível com checkpoint")

    model_state = {key[6:]: value for key, value in archive.items() if key.startswith("model.")}
    optimizer_state = {
        key[10:]: value for key, value in archive.items() if key.startswith("optimizer.")
    }
    scheduler_state = {
        key[10:]: value for key, value in archive.items() if key.startswith("scheduler.")
    }
    if not model_state or not optimizer_state:
        raise ValueError("checkpoint não contém pesos do modelo e estado do otimizador")

    # Snapshot para rollback: uma falha de compatibilidade não deixa estado parcial.
    old_model = trainer.model.state_dict()
    old_optimizer = trainer.optimizer.state_dict()
    old_scheduler = None if scheduler is None else scheduler.state_dict()
    old_loader = None if train_loader is None else train_loader.state_dict()
    old_rng_state = capture_rng_state(trainer.model)
    old_trainer = (trainer.epoch, trainer.global_step, trainer.total_epochs)
    try:
        trainer.model.load_state_dict(model_state, strict=True)
        trainer.optimizer.load_state_dict(optimizer_state)
        if scheduler is not None:
            scheduler.load_state_dict(metadata["scheduler_state"])
        if train_loader is not None and metadata.get("loader_state") is not None:
            train_loader.load_state_dict(metadata["loader_state"])
        if "rng_state" in metadata:
            restore_rng_state(metadata["rng_state"], trainer.model, strict=True)
        else:
            # Compatibilidade com checkpoints 5.1.0 criados antes da inclusão
            # dos estados globais de Python e NumPy legado.
            get_rng().bit_generator.state = metadata["global_rng_state"]
            current_rngs = _module_generators(trainer.model)
            saved_rngs = metadata.get("module_rng_states", {})
            if set(current_rngs) != set(saved_rngs):
                raise ValueError("estrutura de RNGs dos módulos difere do checkpoint")
            modules = dict(trainer.model.named_modules())
            for key, state in saved_rngs.items():
                module_name, attribute = key.rsplit(":", 1)
                generator = getattr(modules[module_name], attribute)
                generator.bit_generator.state = state
        trainer.epoch = int(metadata["trainer"]["epoch"])
        trainer.global_step = int(metadata["trainer"]["global_step"])
        trainer.total_epochs = int(metadata["trainer"]["total_epochs"])
    except Exception:
        trainer.model.load_state_dict(old_model, strict=True)
        trainer.optimizer.load_state_dict(old_optimizer)
        if scheduler is not None and old_scheduler is not None:
            scheduler.load_state_dict(old_scheduler)
        if train_loader is not None and old_loader is not None:
            train_loader.load_state_dict(old_loader)
        restore_rng_state(old_rng_state, trainer.model, strict=False)
        trainer.epoch, trainer.global_step, trainer.total_epochs = old_trainer
        raise
    return metadata


class TrainingCheckpoint(Callback):
    """Checkpoint de retomada completa, incluindo DataLoader, RNG e otimizador."""

    def __init__(
        self,
        filepath: Union[str, os.PathLike],
        *,
        scheduler: Optional[Any] = None,
        every: int = 1,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if isinstance(every, bool) or not isinstance(every, (int, np.integer)) or every < 1:
            raise ValueError("every deve ser um inteiro >= 1")
        self.filepath, self.scheduler, self.every = str(filepath), scheduler, int(every)
        self.extra = dict(extra or {})
        self.saved: List[str] = []

    def on_epoch_end(self, trainer: Trainer, epoch: int, logs: Logs) -> None:
        if epoch % self.every:
            return
        path = self.filepath.format(epoch=epoch, **logs)
        self.saved.append(
            save_training_checkpoint(path, trainer, scheduler=self.scheduler, extra=self.extra)
        )


class ProgressPrinter(Callback):
    """Imprime os logs a cada ``every`` épocas (e na última)."""

    def __init__(self, every: int = 1, printer: Callable[[str], Any] = print) -> None:
        if isinstance(every, bool) or not isinstance(every, (int, np.integer)) or every < 1:
            raise ValueError(f"every deve ser um inteiro >= 1; recebeu {every!r}")
        self.every, self.printer = int(every), printer

    def on_epoch_end(self, trainer: Trainer, epoch: int, logs: Logs) -> None:
        if epoch % self.every == 0 or epoch == trainer.total_epochs or trainer.stop_training:
            parts = " | ".join(f"{k}={v:.4g}" for k, v in logs.items())
            self.printer(f"época {epoch:3d}/{trainer.total_epochs} | {parts}")


class SVGReport(Callback):
    """Relatório HTML com as curvas (SVG) de todas as métricas registradas.

    Gerado no fim do treino e, com ``every > 0``, a cada ``every`` épocas.
    ``loss``/``val_loss`` (e ``x``/``val_x``) ficam no mesmo gráfico.
    """

    def __init__(
        self, path: Union[str, os.PathLike], every: int = 0, title: str = "Treino"
    ) -> None:
        if isinstance(every, bool) or not isinstance(every, (int, np.integer)) or every < 0:
            raise ValueError("every deve ser um inteiro >= 0")
        self.path, self.every, self.title = path, int(every), title
        self.history: Dict[str, List[float]] = {}

    def on_train_begin(self, trainer: Trainer) -> None:
        self.history = {}

    def on_epoch_end(self, trainer: Trainer, epoch: int, logs: Logs) -> None:
        for key, value in logs.items():
            self.history.setdefault(key, []).append(float(value))
        if self.every and (epoch + 1) % self.every == 0:
            self.write()

    def on_train_end(self, trainer: Trainer) -> None:
        self.write()

    def write(self) -> str:
        """Grava o relatório e devolve o caminho."""
        from minitorch.plot import html_report, line_chart, save_html

        sections = []
        done = set()
        for key in self.history:
            base = key[4:] if key.startswith("val_") else key
            if base in done:
                continue
            done.add(base)
            series = {k: self.history[k] for k in (base, "val_" + base) if k in self.history}
            positive = all(v > 0 for vals in series.values() for v in vals)
            log_y = base == "loss" and positive
            sections.append((base, line_chart(series, title=base, xlabel="época", log_y=log_y)))
        save_html(html_report(self.title, sections), self.path)
        return str(self.path)


class LambdaCallback(Callback):
    """Callback a partir de funções soltas (todas opcionais)."""

    def __init__(
        self,
        on_train_begin: Optional[Callable[..., Any]] = None,
        on_train_end: Optional[Callable[..., Any]] = None,
        on_epoch_begin: Optional[Callable[..., Any]] = None,
        on_epoch_end: Optional[Callable[..., Any]] = None,
        on_batch_end: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._fns = {
            "on_train_begin": on_train_begin,
            "on_train_end": on_train_end,
            "on_epoch_begin": on_epoch_begin,
            "on_epoch_end": on_epoch_end,
            "on_batch_end": on_batch_end,
        }

    def _call(self, name: str, *args: Any) -> None:
        fn = self._fns[name]
        if fn is not None:
            fn(*args)

    def on_train_begin(self, trainer: Trainer) -> None:
        self._call("on_train_begin", trainer)

    def on_train_end(self, trainer: Trainer) -> None:
        self._call("on_train_end", trainer)

    def on_epoch_begin(self, trainer: Trainer, epoch: int) -> None:
        self._call("on_epoch_begin", trainer, epoch)

    def on_epoch_end(self, trainer: Trainer, epoch: int, logs: Logs) -> None:
        self._call("on_epoch_end", trainer, epoch, logs)

    def on_batch_end(self, trainer: Trainer, step: int, logs: Logs) -> None:
        self._call("on_batch_end", trainer, step, logs)


class Trainer:
    """Treina ``model`` com ``optimizer`` e ``loss_fn(saída, alvo)``.

    Os loaders devem produzir pares ``(entradas, alvos)``. ``metrics`` mapeia nomes
    para ``fn(saída, alvo) -> float`` (ex.: ``minitorch.metrics.accuracy``) e é
    calculado no treino e na validação (prefixo ``val_``). ``accumulation_steps``
    acumula gradientes de vários lotes antes de cada passo (lote efetivo maior).
    A acumulação pondera cada perda média pelo número de amostras do lote, de modo
    que um último lote incompleto tenha o peso correto no gradiente efetivo.
    """

    def __init__(
        self,
        model: Module,
        optimizer: Optimizer,
        loss_fn: Callable[[Tensor, Any], Tensor],
        metrics: Optional[Dict[str, MetricFn]] = None,
        callbacks: Optional[Sequence[Callback]] = None,
        grad_clip_norm: Optional[float] = None,
        accumulation_steps: int = 1,
        loss_reduction: str = "mean",
    ) -> None:
        if loss_reduction not in ("mean", "sum"):
            raise ValueError(f"loss_reduction deve ser 'mean' ou 'sum'; recebeu {loss_reduction!r}")
        if (
            isinstance(accumulation_steps, bool)
            or not isinstance(accumulation_steps, (int, np.integer))
            or accumulation_steps < 1
        ):
            raise ValueError(
                f"accumulation_steps deve ser um inteiro >= 1; recebeu {accumulation_steps!r}"
            )
        if grad_clip_norm is not None:
            if (
                isinstance(grad_clip_norm, bool)
                or not isinstance(grad_clip_norm, (int, float, np.number))
                or not math.isfinite(float(grad_clip_norm))
                or grad_clip_norm <= 0
            ):
                raise ValueError("grad_clip_norm deve ser um número finito > 0")
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metrics = dict(metrics or {})
        self.callbacks = list(callbacks or [])
        self.grad_clip_norm = grad_clip_norm
        self.accumulation_steps = int(accumulation_steps)
        self.loss_reduction = loss_reduction
        self.history = History()
        self.stop_training = False
        self.epoch = 0
        self.total_epochs = 0
        self.global_step = 0

    # ------------------------------------------------------------- internos
    @staticmethod
    def _split(batch: Any) -> Tuple[Any, Any]:
        if isinstance(batch, (tuple, list)) and len(batch) >= 2:
            return batch[0], batch[1]
        raise ValueError("o loader deve produzir pares (entradas, alvos)")

    def _optimizer_step(self, normalizer: float = 1.0) -> None:
        """Aplica o passo após normalizar a soma dos gradientes pelo nº de amostras.

        As perdas do framework usam redução média por lote. Durante a acumulação,
        cada gradiente é ponderado pelo tamanho do lote; a normalização só ocorre
        no passo efetivo, o que também trata corretamente o último lote incompleto.
        """
        if normalizer <= 0:
            raise ValueError("normalizer deve ser > 0")
        if normalizer != 1.0:
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad = parameter.grad / normalizer
        if self.grad_clip_norm is not None:
            clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
        self.optimizer.step()
        self.optimizer.zero_grad()

    def _accumulate(self, sums: Dict[str, float], out: Tensor, y: Any, loss: Tensor) -> int:
        bs = int(out.shape[0]) if out.ndim else 1
        # perda média: o valor do lote é multiplicado pelo tamanho; perda somada: já é o total
        valor = loss.item() * bs if self.loss_reduction == "mean" else loss.item()
        sums["loss"] = sums.get("loss", 0.0) + valor
        for name, fn in self.metrics.items():
            sums[name] = sums.get(name, 0.0) + float(fn(out, y)) * bs
        return bs

    # ---------------------------------------------------------------- API
    def fit(
        self,
        train_loader: Any,
        epochs: int = 1,
        val_loader: Optional[Any] = None,
        verbose: bool = False,
        start_epoch: Optional[int] = None,
    ) -> History:
        """Treina ``epochs`` épocas; ``start_epoch`` permite continuar um checkpoint."""
        if isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer)) or epochs < 1:
            raise ValueError(f"epochs deve ser um inteiro >= 1; recebeu {epochs!r}")
        epochs = int(epochs)
        if start_epoch is None:
            start_epoch = self.epoch
        if (
            isinstance(start_epoch, bool)
            or not isinstance(start_epoch, (int, np.integer))
            or start_epoch < 0
        ):
            raise ValueError("start_epoch deve ser um inteiro >= 0")
        callbacks: List[Callback] = [self.history, *self.callbacks]
        if verbose:
            callbacks.append(ProgressPrinter())
        self.stop_training = False
        self.total_epochs = start_epoch + epochs
        self._active_train_loader = train_loader
        try:
            for cb in callbacks:
                cb.on_train_begin(self)
            for epoch in range(start_epoch + 1, start_epoch + epochs + 1):
                self.epoch = epoch
                for cb in callbacks:
                    cb.on_epoch_begin(self, epoch)
                self.model.train()
                self.optimizer.zero_grad()
                sums: Dict[str, float] = {}
                count = pending = pending_samples = 0
                for batch in train_loader:
                    x, y = self._split(batch)
                    out = self.model(x)
                    loss = self.loss_fn(out, y)
                    batch_samples = int(out.shape[0]) if out.ndim else 1
                    # Soma gradientes ponderados por amostras. Dividir simplesmente
                    # por accumulation_steps dá peso igual a lotes de tamanhos distintos
                    # e diverge do gradiente do lote concatenado no último lote parcial.
                    if self.loss_reduction == "mean":
                        (loss * batch_samples).backward()
                    else:
                        loss.backward()  # perda somada: o gradiente já é a soma do lote
                    pending += 1
                    pending_samples += batch_samples
                    if pending == self.accumulation_steps:
                        self._optimizer_step(float(pending_samples))
                        pending = pending_samples = 0
                    count += self._accumulate(sums, out, y, loss)
                    self.global_step += 1
                    for cb in callbacks:
                        cb.on_batch_end(self, self.global_step, {"loss": loss.item()})
                if pending:
                    self._optimizer_step(float(pending_samples))
                if count == 0:
                    raise ValueError("o loader de treino não produziu nenhum lote")
                logs: Logs = {k: v / count for k, v in sums.items()}
                if val_loader is not None:
                    logs.update({f"val_{k}": v for k, v in self.evaluate(val_loader).items()})
                logs["lr"] = self.optimizer.lr
                for cb in callbacks:
                    cb.on_epoch_end(self, epoch, logs)
                if self.stop_training:
                    break
            return self.history
        finally:
            # Callbacks como logger e SVGReport precisam fechar/registrar a execução
            # mesmo quando o forward, a validação ou outro callback falha.
            active_exception = sys.exc_info()[0] is not None
            try:
                for cb in callbacks:
                    try:
                        cb.on_train_end(self)
                    except Exception:
                        if not active_exception:
                            raise
            finally:
                self._active_train_loader = None

    def evaluate(self, loader: Any) -> Logs:
        """Perda e métricas médias (ponderadas pelo lote), em ``eval`` e sem fita."""
        was_training = self.model.training
        self.model.eval()
        sums: Dict[str, float] = {}
        count = 0
        try:
            with no_grad():
                for batch in loader:
                    x, y = self._split(batch)
                    out = self.model(x)
                    count += self._accumulate(sums, out, y, self.loss_fn(out, y))
        finally:
            self.model.train(was_training)
        if count == 0:
            raise ValueError("o loader de avaliação não produziu nenhum lote")
        return {k: v / count for k, v in sums.items()}

    def predict(self, data: Any, batch_size: int = 256) -> np.ndarray:
        """Saídas do modelo para um ``DataLoader`` (usa o 1º elemento de cada lote),
        um ``Tensor`` ou um array — em ``eval`` e sem fita."""
        was_training = self.model.training
        self.model.eval()
        outs: List[np.ndarray] = []
        try:
            with no_grad():
                if isinstance(data, DataLoader):
                    for batch in data:
                        x = batch[0] if isinstance(batch, (tuple, list)) else batch
                        outs.append(self.model(x).data)
                else:
                    arr = data.data if isinstance(data, Tensor) else np.asarray(data)
                    for start in range(0, len(arr), batch_size):
                        outs.append(self.model(Tensor(arr[start : start + batch_size])).data)
        finally:
            self.model.train(was_training)
        return np.concatenate(outs, axis=0)
