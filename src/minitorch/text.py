"""Texto: tokenizadores (caracteres e BPE), janelas de treino e amostragem de tokens."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from minitorch.data import TensorDataset

__all__ = ["CharTokenizer", "BPETokenizer", "make_lm_dataset", "sample_next"]


class CharTokenizer:
    """Um token por caractere. ``unk`` (opcional) substitui caracteres desconhecidos."""

    def __init__(self, chars: Sequence[str], unk: Optional[str] = None) -> None:
        vocab = list(dict.fromkeys(chars))
        if unk is not None and unk not in vocab:
            vocab.append(unk)
        if not vocab:
            raise ValueError("vocabulário vazio")
        self.itos: List[str] = vocab
        self.stoi: Dict[str, int] = {c: i for i, c in enumerate(vocab)}
        self.unk = unk

    @classmethod
    def fit(cls, text: str, unk: Optional[str] = None) -> CharTokenizer:
        """Vocabulário = caracteres distintos de ``text``, em ordem."""
        return cls(sorted(set(text)), unk)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> np.ndarray:
        try:
            return np.array([self.stoi[c] for c in text], dtype=np.int64)
        except KeyError as exc:
            if self.unk is None:
                raise KeyError(f"caractere fora do vocabulário: {exc.args[0]!r}") from None
            u = self.stoi[self.unk]
            return np.array([self.stoi.get(c, u) for c in text], dtype=np.int64)

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.itos[int(i)] for i in np.asarray(ids).reshape(-1))

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "char", "itos": list(self.itos), "unk": self.unk}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> CharTokenizer:
        return cls(d["itos"], d.get("unk"))


def _merge(tokens: List[str], a: str, b: str) -> List[str]:
    out: List[str] = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and tokens[i] == a and tokens[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


class BPETokenizer:
    """Byte-Pair Encoding em nível de caracteres (Sennrich et al., 2016).

    O treino parte dos caracteres e funde repetidamente o par adjacente mais
    frequente até atingir ``vocab_size``; ``encode`` reaplica as fusões em ordem.
    """

    def __init__(self, base_chars: Sequence[str], merges: Sequence[Tuple[str, str]]) -> None:
        self.base = list(dict.fromkeys(base_chars))
        self.merges = [tuple(m) for m in merges]
        self.itos: List[str] = self.base + [a + b for a, b in self.merges]
        if len(set(self.itos)) != len(self.itos):
            # tokens repetidos fariam um ID nunca produzido e um vocabulário inflado
            raise ValueError("vocabulário BPE contém tokens repetidos (merges inconsistentes)")
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def train(cls, text: str, vocab_size: int) -> BPETokenizer:
        if not text:
            raise ValueError("texto de treino vazio")
        base = sorted(set(text))
        if vocab_size < len(base):
            raise ValueError(
                f"vocab_size ({vocab_size}) menor que o nº de caracteres ({len(base)})"
            )
        tokens = list(text)
        merges: List[Tuple[str, str]] = []
        while len(base) + len(merges) < vocab_size:
            pairs = Counter(zip(tokens, tokens[1:]))
            if not pairs:
                break
            (a, b), count = pairs.most_common(1)[0]
            if count < 2:
                break
            merges.append((a, b))
            tokens = _merge(tokens, a, b)
        return cls(base, merges)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def tokenize(self, text: str) -> List[str]:
        unknown = set(text) - set(self.base)
        if unknown:
            raise KeyError(f"caracteres fora do vocabulário: {sorted(unknown)}")
        tokens = list(text)
        for a, b in self.merges:
            tokens = _merge(tokens, a, b)
        return tokens

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.stoi[t] for t in self.tokenize(text)], dtype=np.int64)

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.itos[int(i)] for i in np.asarray(ids).reshape(-1))

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "bpe", "base": list(self.base), "merges": [list(m) for m in self.merges]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> BPETokenizer:
        return cls(d["base"], [tuple(m) for m in d["merges"]])


def make_lm_dataset(ids: Sequence[int], block_size: int, stride: int = 1) -> TensorDataset:
    """Janelas (X, Y) para modelagem de linguagem: Y é X deslocado um token à frente."""
    arr = np.asarray(ids, dtype=np.int64)
    if block_size < 1 or stride < 1:
        raise ValueError("block_size e stride devem ser >= 1")
    if arr.size < block_size + 1:
        raise ValueError(f"precisa de pelo menos {block_size + 1} tokens; recebeu {arr.size}")
    windows = np.lib.stride_tricks.sliding_window_view(arr, block_size + 1)[::stride]
    return TensorDataset(windows[:, :-1].copy(), windows[:, 1:].copy())


def sample_next(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Sorteia um token por linha de ``logits`` (N, V).

    ``temperature`` <= 0 é greedy (argmax); ``top_k`` mantém só os k mais
    prováveis; ``top_p`` (nucleus) mantém o menor conjunto com probabilidade >= p.
    """
    z = np.atleast_2d(np.asarray(logits, dtype=np.float64))
    if temperature <= 0:
        return z.argmax(axis=-1).astype(np.int64)
    z = z / temperature
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k deve ser >= 1")
        k = min(top_k, z.shape[-1])
        kth = np.sort(z, axis=-1)[:, -k][:, None]
        z = np.where(z < kth, -np.inf, z)
    z = z - z.max(axis=-1, keepdims=True)
    probs = np.exp(z)
    probs /= probs.sum(axis=-1, keepdims=True)
    if top_p is not None:
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p deve estar em (0, 1]")
        order = np.argsort(-probs, axis=-1)
        sorted_p = np.take_along_axis(probs, order, axis=-1)
        cum = np.cumsum(sorted_p, axis=-1)
        drop_sorted = (cum - sorted_p) >= top_p  # mantém o token que cruza o limiar
        drop = np.zeros_like(drop_sorted)
        np.put_along_axis(drop, order, drop_sorted, axis=-1)
        probs = np.where(drop, 0.0, probs)
        probs /= probs.sum(axis=-1, keepdims=True)
    g = rng if rng is not None else np.random.default_rng()
    return np.array([g.choice(probs.shape[-1], p=row) for row in probs], dtype=np.int64)
