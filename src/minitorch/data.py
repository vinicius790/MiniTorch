"""Datasets, samplers e DataLoader (estilo ``torch.utils.data``)."""

from __future__ import annotations

import bisect
import copy
import hashlib
import json
import os
import queue
import tempfile
import threading
from typing import Any, Callable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from minitorch.tensor import Tensor

__all__ = [
    "Dataset",
    "TensorDataset",
    "TransformDataset",
    "Subset",
    "ConcatDataset",
    "random_split",
    "Sampler",
    "SequentialSampler",
    "RandomSampler",
    "SubsetRandomSampler",
    "WeightedRandomSampler",
    "BatchSampler",
    "default_collate",
    "DataLoader",
]


# ================================================================= datasets
class Dataset:
    """Interface: ``__len__`` e ``__getitem__(i)`` (uma amostra)."""

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> Any:
        raise NotImplementedError


class TensorDataset(Dataset):
    """Envolve arrays/tensores alinhados na dimensão 0; cada amostra é uma tupla."""

    def __init__(self, *tensors: Union[Tensor, np.ndarray]) -> None:
        if not tensors:
            raise ValueError("TensorDataset exige ao menos um tensor")
        arrays = [t.data if isinstance(t, Tensor) else np.asarray(t) for t in tensors]
        if any(a.ndim == 0 for a in arrays):
            raise ValueError("TensorDataset não aceita escalares (0-d)")
        n = arrays[0].shape[0]
        if any(a.shape[0] != n for a in arrays):
            raise ValueError(
                "todos os tensores devem ter o mesmo tamanho na dimensão 0: "
                f"{[a.shape[0] for a in arrays]}"
            )
        self.tensors = arrays

    def __len__(self) -> int:
        return self.tensors[0].shape[0]

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, ...]:
        return tuple(t[idx] for t in self.tensors)

    def get_batch(self, indices: np.ndarray) -> Tuple[np.ndarray, ...]:
        """Indexação vetorizada: um lote inteiro de uma vez (sem loop Python)."""
        return tuple(t[indices] for t in self.tensors)


class TransformDataset(Dataset):
    """Aplica ``transform`` à entrada (e ``target_transform`` ao alvo) de cada amostra.

    Use com ``minitorch.transforms`` para *data augmentation* (as transformações
    aleatórias mudam a cada época).
    """

    def __init__(
        self,
        dataset: Dataset,
        transform: Optional[Callable[[Any], Any]] = None,
        target_transform: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self.dataset = dataset
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Any:
        sample = self.dataset[idx]
        if isinstance(sample, tuple):
            x, *rest = sample
            if self.transform is not None:
                x = self.transform(x)
            if rest and self.target_transform is not None:
                rest[0] = self.target_transform(rest[0])
            return (x, *rest)
        return self.transform(sample) if self.transform is not None else sample


class Subset(Dataset):
    """Visão de um dataset restrita a ``indices``."""

    def __init__(self, dataset: Dataset, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        if hasattr(dataset, "get_batch"):
            # mantém o caminho vetorizado do DataLoader
            self.get_batch = lambda idx: dataset.get_batch(self.indices[idx])  # type: ignore

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Any:
        return self.dataset[int(self.indices[idx])]


class ConcatDataset(Dataset):
    """Concatena vários datasets em sequência."""

    def __init__(self, datasets: Sequence[Dataset]) -> None:
        self.datasets = list(datasets)
        if not self.datasets:
            raise ValueError("ConcatDataset exige ao menos um dataset")
        self.cumulative_sizes: List[int] = []
        total = 0
        for d in self.datasets:
            total += len(d)
            self.cumulative_sizes.append(total)

    def __len__(self) -> int:
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx: int) -> Any:
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(f"índice {idx} fora do intervalo para ConcatDataset de {len(self)}")
        d = bisect.bisect_right(self.cumulative_sizes, idx)
        start = self.cumulative_sizes[d - 1] if d else 0
        return self.datasets[d][idx - start]


def random_split(
    dataset: Dataset,
    lengths: Sequence[Union[int, float]],
    seed: Optional[int] = None,
) -> List[Subset]:
    """Divide aleatoriamente em subconjuntos disjuntos.

    ``lengths`` pode conter tamanhos inteiros (somando ``len(dataset)``) ou
    frações (somando 1; o resto do arredondamento é distribuído em rodízio).
    """
    n = len(dataset)
    if all(isinstance(x, float) for x in lengths) and abs(sum(lengths) - 1.0) < 1e-6:
        sizes = [int(np.floor(n * f)) for f in lengths]
        for i in range(n - sum(sizes)):
            sizes[i % len(sizes)] += 1
    else:
        sizes = [int(x) for x in lengths]
    if sum(sizes) != n or any(s < 0 for s in sizes):
        raise ValueError(f"tamanhos {list(lengths)} não somam o tamanho do dataset ({n})")
    perm = np.random.default_rng(seed).permutation(n)
    out, start = [], 0
    for s in sizes:
        out.append(Subset(dataset, perm[start : start + s]))
        start += s
    return out


# ================================================================= samplers
class Sampler:
    """Gera a ordem dos índices de uma época.

    Samplers aleatórios expõem ``state_dict``/``load_state_dict`` para que um
    experimento possa repetir a próxima época. O estado é uma estrutura Python
    composta por escalares/listas/dicionários e nunca requer pickle.
    """

    def __iter__(self) -> Iterator[int]:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def state_dict(self) -> dict:
        raise NotImplementedError(f"{type(self).__name__} não implementa estado serializável")

    def load_state_dict(self, state: dict) -> None:
        raise NotImplementedError(f"{type(self).__name__} não implementa restauração de estado")


class SequentialSampler(Sampler):
    """Índices 0, 1, …, N−1 em ordem."""

    def __init__(self, data_source: Any) -> None:
        self.n = len(data_source)

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.n))

    def __len__(self) -> int:
        return self.n

    def state_dict(self) -> dict:
        return {"type": "SequentialSampler", "n": self.n}

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("estado inválido para SequentialSampler")
        if state.get("type") != "SequentialSampler" or state.get("n") != self.n:
            raise ValueError("estado incompatível com SequentialSampler")


class RandomSampler(Sampler):
    """Permutação aleatória (ou sorteio com reposição) a cada época."""

    def __init__(
        self,
        data_source: Any,
        replacement: bool = False,
        num_samples: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.n = len(data_source)
        self.replacement = replacement
        self.num_samples = self.n if num_samples is None else int(num_samples)
        if self.num_samples < 1:
            raise ValueError("num_samples deve ser >= 1")
        if not replacement and self.num_samples > self.n:
            raise ValueError("sem reposição, num_samples não pode passar do tamanho do dataset")
        self.rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[int]:
        if self.replacement:
            return iter(self.rng.integers(0, self.n, size=self.num_samples).tolist())
        return iter(self.rng.permutation(self.n)[: self.num_samples].tolist())

    def __len__(self) -> int:
        return self.num_samples

    def state_dict(self) -> dict:
        return {
            "type": "RandomSampler",
            "n": self.n,
            "replacement": self.replacement,
            "num_samples": self.num_samples,
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("estado inválido para RandomSampler")
        expected = (self.n, self.replacement, self.num_samples)
        actual = (state.get("n"), state.get("replacement"), state.get("num_samples"))
        if state.get("type") != "RandomSampler" or actual != expected:
            raise ValueError("estado incompatível com RandomSampler")
        _validate_rng_state(self.rng, state.get("rng_state"))
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])


class SubsetRandomSampler(Sampler):
    """Permuta só os ``indices`` dados (ex.: separar validação sem copiar dados)."""

    def __init__(self, indices: Sequence[int], seed: Optional[int] = None) -> None:
        self.indices = np.asarray(indices, dtype=np.int64)
        self.rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices[self.rng.permutation(len(self.indices))].tolist())

    def __len__(self) -> int:
        return len(self.indices)

    def state_dict(self) -> dict:
        return {
            "type": "SubsetRandomSampler",
            "indices": self.indices.tolist(),
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("estado inválido para SubsetRandomSampler")
        if state.get("type") != "SubsetRandomSampler" or not np.array_equal(
            np.asarray(state.get("indices")), self.indices
        ):
            raise ValueError("estado incompatível com SubsetRandomSampler")
        _validate_rng_state(self.rng, state.get("rng_state"))
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])


class WeightedRandomSampler(Sampler):
    """Sorteia índices com probabilidade proporcional a ``weights`` (classes desbalanceadas)."""

    def __init__(
        self,
        weights: Sequence[float],
        num_samples: int,
        replacement: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim != 1 or (w < 0).any() or w.sum() <= 0:
            raise ValueError("weights deve ser um vetor não negativo com soma positiva")
        if not replacement and num_samples > int((w > 0).sum()):
            raise ValueError("sem reposição, num_samples excede os índices com peso > 0")
        self.p = w / w.sum()
        self.num_samples = int(num_samples)
        self.replacement = replacement
        self.rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[int]:
        idx = self.rng.choice(
            len(self.p), size=self.num_samples, replace=self.replacement, p=self.p
        )
        return iter(idx.tolist())

    def __len__(self) -> int:
        return self.num_samples

    def state_dict(self) -> dict:
        return {
            "type": "WeightedRandomSampler",
            "probabilities": self.p.tolist(),
            "num_samples": self.num_samples,
            "replacement": self.replacement,
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("estado inválido para WeightedRandomSampler")
        if (
            state.get("type") != "WeightedRandomSampler"
            or not np.array_equal(np.asarray(state.get("probabilities")), self.p)
            or state.get("num_samples") != self.num_samples
            or state.get("replacement") != self.replacement
        ):
            raise ValueError("estado incompatível com WeightedRandomSampler")
        _validate_rng_state(self.rng, state.get("rng_state"))
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])


class BatchSampler(Sampler):
    """Agrupa os índices de outro sampler em listas de ``batch_size``."""

    def __init__(
        self, sampler: Union[Sampler, Sequence[int]], batch_size: int, drop_last: bool
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size deve ser >= 1; recebeu {batch_size}")
        self.sampler = sampler
        self.batch_size = batch_size
        self.drop_last = drop_last

    def __iter__(self) -> Iterator[List[int]]:
        batch: List[int] = []
        for idx in self.sampler:
            batch.append(int(idx))
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch

    def __len__(self) -> int:
        n = len(self.sampler)  # type: ignore[arg-type]
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def state_dict(self) -> dict:
        if isinstance(self.sampler, Sampler):
            sampler_state = self.sampler.state_dict()
        else:
            try:
                sampler_state = {"type": "Sequence", "values": list(self.sampler)}
            except TypeError as exc:
                raise TypeError("sampler dentro de BatchSampler precisa ser serializável") from exc
        return {
            "type": "BatchSampler",
            "batch_size": self.batch_size,
            "drop_last": self.drop_last,
            "sampler": sampler_state,
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("estado inválido para BatchSampler")
        if (
            state.get("type") != "BatchSampler"
            or state.get("batch_size") != self.batch_size
            or state.get("drop_last") != self.drop_last
        ):
            raise ValueError("estado incompatível com BatchSampler")
        saved = state.get("sampler", {})
        if isinstance(self.sampler, Sampler):
            self.sampler.load_state_dict(saved)
        elif saved.get("type") != "Sequence" or list(self.sampler) != saved.get("values"):
            raise ValueError("sequência do BatchSampler incompatível")


# =============================================================== DataLoader
def _stack_keep_int(samples: List[Any], i: Optional[int]) -> Tensor:
    arr = np.stack([np.asarray(s if i is None else s[i]) for s in samples], axis=0)
    return Tensor(arr, dtype=arr.dtype if arr.dtype.kind in "iu" else None)


def default_collate(samples: List[Any]) -> Union[Tensor, Tuple[Tensor, ...]]:
    """Empilha amostras: tuplas viram tupla de Tensors; amostras simples, um Tensor."""
    first = samples[0]
    if isinstance(first, (tuple, list)):
        return tuple(_stack_keep_int(samples, i) for i in range(len(first)))
    return _stack_keep_int(samples, None)


def _prefetched(gen: Iterator[Any], depth: int) -> Iterator[Any]:
    """Produz os itens de ``gen`` numa thread de fundo, até ``depth`` itens à frente.

    Há um único produtor e a ordem é preservada: a sequência de chamadas aos transforms
    e ao RNG é a mesma do modo sem prefetch, então os resultados são idênticos.
    Se o consumidor parar antes do fim, a thread é encerrada; erros do produtor são
    re-lançados no consumidor.
    """
    channel: queue.Queue[Tuple[str, Any]] = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def put(msg: Tuple[str, Any]) -> None:
        while not stop.is_set():
            try:
                channel.put(msg, timeout=0.05)
                return
            except queue.Full:
                continue

    def produce() -> None:
        try:
            for item in gen:
                put(("item", item))
                if stop.is_set():
                    return
            put(("end", None))
        except BaseException as exc:  # repassado ao consumidor
            put(("error", exc))

    worker = threading.Thread(target=produce, name="minitorch-prefetch", daemon=True)
    worker.start()
    try:
        while True:
            kind, payload = channel.get()
            if kind == "item":
                yield payload
            elif kind == "error":
                raise payload
            else:
                return
    finally:
        stop.set()
        while True:  # libera um produtor bloqueado em put()
            try:
                channel.get_nowait()
            except queue.Empty:
                break
        worker.join()


def _validate_rng_state(rng: np.random.Generator, state: Any) -> None:
    """Valida um estado NumPy sem modificar o gerador de destino."""
    try:
        probe = type(rng.bit_generator)()
        probe.state = copy.deepcopy(state)
    except Exception as exc:
        raise ValueError("estado do gerador aleatório inválido ou incompatível") from exc


def _rng_objects(root: Any) -> dict[str, np.random.Generator]:
    """Localiza geradores em datasets/transforms sem percorrer arrays de dados."""
    found: dict[str, np.random.Generator] = {}
    seen: set[int] = set()

    def visit(obj: Any, path: str) -> None:
        if isinstance(obj, np.random.Generator):
            found[path] = obj
            return
        if obj is None or isinstance(obj, (str, bytes, int, float, bool, np.ndarray)):
            return
        ident = id(obj)
        if ident in seen:
            return
        seen.add(ident)
        if isinstance(obj, dict):
            for key in sorted(obj, key=str):
                visit(obj[key], f"{path}.{key}")
        elif isinstance(obj, (list, tuple)):
            for i, value in enumerate(obj):
                visit(value, f"{path}[{i}]")
        elif hasattr(obj, "__dict__"):
            for key, value in sorted(vars(obj).items()):
                if key.startswith("_"):
                    continue
                visit(value, f"{path}.{key}")

    visit(root, "root")
    return found


def _object_signature(obj: Any, seen: set[int] | None = None) -> Any:
    """Assinatura determinística para os datasets integrados e wrappers comuns."""
    if seen is None:
        seen = set()
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        return {
            "array_shape": list(arr.shape),
            "array_dtype": arr.dtype.str,
            "array_sha256": hashlib.sha256(arr.view(np.uint8)).hexdigest(),
        }
    ident = id(obj)
    if ident in seen:
        return {"cycle": type(obj).__qualname__}
    seen.add(ident)
    base = {"type": f"{type(obj).__module__}.{type(obj).__qualname__}"}
    try:
        base["length"] = len(obj)
    except (TypeError, AttributeError):
        pass
    if isinstance(obj, TensorDataset):
        base["tensors"] = [_object_signature(a, seen) for a in obj.tensors]
    elif isinstance(obj, Subset):
        base["indices"] = _object_signature(obj.indices, seen)
        base["dataset"] = _object_signature(obj.dataset, seen)
    elif isinstance(obj, TransformDataset):
        base["dataset"] = _object_signature(obj.dataset, seen)
        base["transform"] = repr(obj.transform)
        base["target_transform"] = repr(obj.target_transform)
    elif isinstance(obj, ConcatDataset):
        base["datasets"] = [_object_signature(d, seen) for d in obj.datasets]
    return base


class DataLoader:
    """Iterador de mini-batches.

    ``prefetch=k`` (k > 0) constrói até k lotes em uma thread de fundo, sobrepondo a
    preparação dos dados com o treino, sem alterar a ordem nem os resultados.
    Não há múltiplos workers de propósito: transformações aleatórias compartilham
    geradores com estado, e paralelizá-las tornaria a saída dependente do escalonamento.

    Ordem dos índices: ``batch_sampler`` > ``sampler`` > ``shuffle`` (permutação a
    cada época, reprodutível com ``seed``) > ordem natural. Datasets com
    ``get_batch`` (TensorDataset/Subset) são indexados de uma vez com NumPy; os
    demais passam por ``collate_fn`` (``default_collate``).
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 32,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: Optional[int] = None,
        collate_fn: Optional[Callable[[List[Any]], Any]] = None,
        sampler: Optional[Sampler] = None,
        batch_sampler: Optional[BatchSampler] = None,
        prefetch: int = 0,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size deve ser >= 1; recebeu {batch_size}")
        if shuffle and (sampler is not None or batch_sampler is not None):
            raise ValueError("shuffle=True não combina com sampler/batch_sampler")
        if sampler is not None and batch_sampler is not None:
            raise ValueError("use sampler ou batch_sampler, não os dois")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.sampler = sampler
        self.batch_sampler = batch_sampler
        if prefetch < 0:
            raise ValueError(f"prefetch deve ser >= 0; recebeu {prefetch}")
        self.prefetch = prefetch
        self.rng = np.random.default_rng(seed)
        self._active_iterations = 0

    def _index_batches(self) -> Iterator[np.ndarray]:
        if self.batch_sampler is not None:
            for batch in self.batch_sampler:
                yield np.asarray(batch, dtype=np.int64)
            return
        if self.sampler is not None:
            indices = np.fromiter(iter(self.sampler), dtype=np.int64)
        else:
            indices = np.arange(len(self.dataset))
            if self.shuffle:
                self.rng.shuffle(indices)
        bs = self.batch_size
        for start in range(0, len(indices), bs):
            batch_idx = indices[start : start + bs]
            if self.drop_last and len(batch_idx) < bs:
                break
            yield batch_idx

    def _batches(self) -> Iterator[Any]:
        batched = self.collate_fn is None and hasattr(self.dataset, "get_batch")
        collate = self.collate_fn or default_collate
        for batch_idx in self._index_batches():
            if batched:
                cols = self.dataset.get_batch(batch_idx)  # type: ignore[attr-defined]
                # inteiros (rótulos, índices) mantêm o dtype; o resto segue o padrão float
                yield tuple(
                    Tensor(c, dtype=c.dtype if c.dtype.kind in "iu" else None) for c in cols
                )
            else:
                yield collate([self.dataset[int(i)] for i in batch_idx])

    def __iter__(self) -> Iterator[Any]:
        def iterator() -> Iterator[Any]:
            if self._active_iterations:
                raise RuntimeError("DataLoader não permite iterações simultâneas")
            self._active_iterations += 1
            try:
                if self.prefetch <= 0:
                    yield from self._batches()
                else:
                    yield from _prefetched(self._batches(), self.prefetch)
            finally:
                self._active_iterations -= 1

        return iterator()

    def state_dict(self) -> dict:
        """Retorna o estado para retomar **entre épocas**, sem pickle.

        O loader precisa estar sem um iterador ativo. Datasets integrados recebem
        fingerprint de conteúdo; datasets customizados são identificados por tipo
        e tamanho. Seus autores devem manter os mesmos dados/configuração ao retomar.
        RNGs de transforms com atributo público ``rng`` são incluídos.
        """
        if self._active_iterations:
            raise RuntimeError("salve o estado do DataLoader somente entre épocas")
        sampler_state = None
        if self.batch_sampler is not None:
            sampler_state = self.batch_sampler.state_dict()
        elif self.sampler is not None:
            sampler_state = self.sampler.state_dict()
        rngs = _rng_objects(self.dataset)
        return {
            "format": 1,
            "dataset": _object_signature(self.dataset),
            "batch_size": self.batch_size,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
            "prefetch": self.prefetch,
            "sampler_type": type(self.sampler).__qualname__ if self.sampler else None,
            "batch_sampler_type": type(
                self.batch_sampler
            ).__qualname__ if self.batch_sampler else None,
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
            "sampler_state": sampler_state,
            "transform_rng_states": {
                name: copy.deepcopy(rng.bit_generator.state) for name, rng in rngs.items()
            },
        }

    def load_state_dict(self, state: dict) -> None:
        """Restaura estado compatível; valida tudo antes de alterar os geradores."""
        if not isinstance(state, dict):
            raise ValueError("estado do DataLoader deve ser um dicionário")
        if self._active_iterations:
            raise RuntimeError("restaure o DataLoader somente entre épocas")
        expected = (
            self.batch_size,
            self.shuffle,
            self.drop_last,
            type(self.sampler).__qualname__ if self.sampler else None,
            type(self.batch_sampler).__qualname__ if self.batch_sampler else None,
        )
        actual = (
            state.get("batch_size"),
            state.get("shuffle"),
            state.get("drop_last"),
            state.get("sampler_type"),
            state.get("batch_sampler_type"),
        )
        if state.get("format") != 1 or actual != expected:
            raise ValueError("estado incompatível com a configuração deste DataLoader")
        if state.get("dataset") != _object_signature(self.dataset):
            raise ValueError("estado pertence a outro dataset ou conteúdo diferente")
        current_rngs = _rng_objects(self.dataset)
        saved_rngs = state.get("transform_rng_states", {})
        if set(current_rngs) != set(saved_rngs):
            raise ValueError("pipeline de transforms/RNGs diferente do estado salvo")
        _validate_rng_state(self.rng, state.get("rng_state"))
        for name, rng in current_rngs.items():
            _validate_rng_state(rng, saved_rngs[name])
        if self.sampler is not None:
            self.sampler.load_state_dict(state.get("sampler_state"))
        if self.batch_sampler is not None:
            self.batch_sampler.load_state_dict(state.get("sampler_state"))
        self.rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        for name, rng in current_rngs.items():
            rng.bit_generator.state = copy.deepcopy(saved_rngs[name])

    def save_state(self, path: str | os.PathLike) -> str:
        """Salva estado JSON dentro de NPZ, com pickle desabilitado e rename atômico."""
        payload = json.dumps(self.state_dict(), sort_keys=True, separators=(",", ":"))
        dest = os.fspath(path)
        parent = os.path.dirname(os.path.abspath(dest))
        os.makedirs(parent, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".minitorch-loader-", suffix=".npz", dir=parent)
        os.close(fd)
        try:
            with open(tmp, "wb") as stream:
                np.savez_compressed(stream, state=np.asarray(payload))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return dest

    def load_state(self, path: str | os.PathLike) -> None:
        """Carrega estado de :meth:`save_state` sem desserialização executável."""
        try:
            with np.load(path, allow_pickle=False) as archive:
                if set(archive.files) != {"state"}:
                    raise ValueError("arquivo de estado contém campos inesperados")
                raw = archive["state"]
                if raw.ndim != 0 or raw.dtype.kind not in "US":
                    raise ValueError("payload de estado inválido")
                state = json.loads(str(raw.item()))
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise ValueError(f"arquivo de estado do DataLoader inválido: {exc}") from exc
        self.load_state_dict(state)

    def __len__(self) -> int:
        if self.batch_sampler is not None:
            return len(self.batch_sampler)
        n = len(self.sampler) if self.sampler is not None else len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size
