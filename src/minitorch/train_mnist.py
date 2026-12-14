#!/usr/bin/env python3
"""
Treina um MLP (ou uma CNN) no MNIST / Fashion-MNIST usando só o MiniTorch.

Dados: arquivos IDX baixados com urllib e conferidos por SHA-256.
Treino: 100% MiniTorch — sem PyTorch.
Meta (MNIST, MLP padrão): >95% de acurácia no teste (acurácia da ÚLTIMA época).

Exemplos::

    python train_mnist.py                                  # MLP, 5 épocas, Adam
    python train_mnist.py --model cnn --epochs 2           # CNN (conv + max-pool)
    python train_mnist.py --dataset fashion --scheduler cosine --save mlp.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Optional

import numpy as np

from minitorch import data, nn, optim
from minitorch import functional as F
from minitorch.mnist_data import load_fashion_mnist, load_mnist
from minitorch.serialization import save
from minitorch.tensor import Tensor, get_default_dtype, no_grad, set_default_dtype


class MLP(nn.Module):
    """784 → hidden → hidden → 10 com ReLU."""

    def __init__(self, hidden: int = 256, rng: Optional[np.random.Generator] = None) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, hidden, rng=rng),
            nn.ReLU(),
            nn.Linear(hidden, hidden, rng=rng),
            nn.ReLU(),
            nn.Linear(hidden, 10, rng=rng),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class CNN(nn.Module):
    """Conv(1→c1) → ReLU → MaxPool → Conv(c1→c2) → ReLU → MaxPool → MLP(c2·7·7 → hidden → 10)."""

    def __init__(
        self,
        hidden: int = 64,
        channels: tuple = (8, 16),
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        c1, c2 = channels
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1, rng=rng),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28 → 14
            nn.Conv2d(c1, c2, 3, padding=1, rng=rng),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14 → 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * 7 * 7, hidden, rng=rng),
            nn.ReLU(),
            nn.Linear(hidden, 10, rng=rng),
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 2:  # (N, 784) → (N, 1, 28, 28)
            x = x.reshape(x.shape[0], 1, 28, 28)
        return self.classifier(self.features(x))


def build_model(name: str, hidden: int, rng: np.random.Generator) -> nn.Module:
    if name == "mlp":
        return MLP(hidden=hidden, rng=rng)
    if name == "cnn":
        return CNN(hidden=hidden, rng=rng)
    raise ValueError(f"modelo desconhecido: {name!r} (use 'mlp' ou 'cnn')")


def build_optimizer(name: str, model: nn.Module, lr: float, weight_decay: float) -> optim.Optimizer:
    params = model.parameters()
    if name == "adam":
        return optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    if name == "rmsprop":
        return optim.RMSprop(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"otimizador desconhecido: {name!r}")


def build_scheduler(name: str, opt: optim.Optimizer, epochs: int) -> Optional[object]:
    if name == "none":
        return None
    if name == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    if name == "step":
        return optim.lr_scheduler.StepLR(opt, step_size=max(epochs // 3, 1), gamma=0.3)
    raise ValueError(f"scheduler desconhecido: {name!r}")


def accuracy(logits: Tensor, y: Tensor) -> float:
    pred = logits.data.argmax(axis=1)
    return float((pred == y.data.astype(np.int64)).mean())


def evaluate(model: nn.Module, loader: data.DataLoader) -> tuple[float, float]:
    """Perda e acurácia médias; roda sem construir a fita (no_grad)."""
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    with no_grad():
        for xb, yb in loader:
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            bs = xb.shape[0]
            total_loss += loss.item() * bs
            total_acc += accuracy(logits, yb) * bs
            n += bs
    return total_loss / n, total_acc / n


def train(
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 1e-3,
    hidden: int = 256,
    max_train: Optional[int] = None,
    max_test: Optional[int] = None,
    seed: int = 42,
    cache_dir: Optional[str] = None,
    model: str = "mlp",
    optimizer: str = "adam",
    scheduler: str = "none",
    weight_decay: float = 0.0,
    label_smoothing: float = 0.0,
    dataset: str = "mnist",
    dtype: str = "float64",
    save_path: Optional[str] = None,
    verify_data: bool = True,
) -> float:
    """Treina e devolve a acurácia de teste da última época."""
    prev_dtype = get_default_dtype()
    set_default_dtype(dtype)
    try:
        rng = np.random.default_rng(seed)
        loader_fn = {"mnist": load_mnist, "fashion": load_fashion_mnist}.get(dataset)
        if loader_fn is None:
            raise ValueError(f"dataset desconhecido: {dataset!r} (use 'mnist' ou 'fashion')")
        X_train, y_train, X_test, y_test = loader_fn(cache_dir, max_train, max_test, verify_data)

        train_ds = data.TensorDataset(X_train, y_train)
        test_ds = data.TensorDataset(X_test, y_test)
        train_loader = data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, seed=seed)
        test_loader = data.DataLoader(test_ds, batch_size=512, shuffle=False)

        net = build_model(model, hidden, rng)  # init reprodutível pelo seed
        opt = build_optimizer(optimizer, net, lr, weight_decay)
        sched = build_scheduler(scheduler, opt, epochs)

        print(f"Modelo:\n{net}")
        print(
            f"Parâmetros: {net.num_parameters():,} | train={len(train_ds)} test={len(test_ds)} "
            f"| {opt} | dtype={dtype}"
        )
        print("-" * 60)

        best_acc = 0.0
        final_acc = 0.0
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            net.train()
            running = 0.0
            n_seen = 0
            for xb, yb in train_loader:
                opt.zero_grad()
                logits = net(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=label_smoothing)
                loss.backward()
                opt.step()
                running += loss.item() * xb.shape[0]
                n_seen += xb.shape[0]
            if sched is not None:
                sched.step()  # type: ignore[attr-defined]

            train_loss = running / n_seen
            test_loss, final_acc = evaluate(net, test_loader)
            best_acc = max(best_acc, final_acc)
            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"test_loss={test_loss:.4f} | "
                f"test_acc={final_acc * 100:.2f}% | "
                f"{elapsed:.1f}s"
            )

        print("-" * 60)
        print(
            f"Acurácia final (teste): {final_acc * 100:.2f}% | melhor época: {best_acc * 100:.2f}%"
        )
        if save_path:
            print(f"Pesos salvos em {save(net.state_dict(), save_path)}")
        return final_acc
    finally:
        set_default_dtype(prev_dtype)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="MiniTorch: MLP/CNN no MNIST e Fashion-MNIST")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--model", choices=["mlp", "cnn"], default="mlp")
    p.add_argument("--optimizer", choices=["adam", "adamw", "sgd", "rmsprop"], default="adam")
    p.add_argument("--scheduler", choices=["none", "cosine", "step"], default="none")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--dataset", choices=["mnist", "fashion"], default="mnist")
    p.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    p.add_argument("--max-train", type=int, default=None, help="Subset para smoke test")
    p.add_argument("--max-test", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache-dir", default=None, help="Pasta de cache dos dados")
    p.add_argument("--save", default=None, help="Salva o state_dict final (.npz)")
    p.add_argument("--no-verify", action="store_true", help="Não conferir SHA-256 dos dados")
    args = p.parse_args(argv)

    acc = train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden=args.hidden,
        max_train=args.max_train,
        max_test=args.max_test,
        seed=args.seed,
        cache_dir=args.cache_dir,
        model=args.model,
        optimizer=args.optimizer,
        scheduler=args.scheduler,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        dataset=args.dataset,
        dtype=args.dtype,
        save_path=args.save,
        verify_data=not args.no_verify,
    )
    gate = args.dataset == "mnist" and args.max_train is None and args.max_test is None
    if gate and acc < 0.95:
        print(
            f"AVISO: acurácia {acc * 100:.2f}% < 95%. Tente mais epochs ou hidden maior.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
