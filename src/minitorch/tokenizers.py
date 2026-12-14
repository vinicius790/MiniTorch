"""Adaptador opcional para tokenizers JSON do ecossistema Hugging Face.

O núcleo não importa a biblioteca ``tokenizers``. A dependência é carregada apenas
quando ``from_file`` é chamado, mantendo NumPy como única dependência obrigatória.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional, Protocol, runtime_checkable

import numpy as np

__all__ = ["HuggingFaceTokenizer"]


@runtime_checkable
class _TokenizerBackend(Protocol):
    def encode(self, sequence: str, pair: Optional[str] = None, **kwargs: Any) -> Any:
        ...

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        ...

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        ...

    def get_vocab(self, with_added_tokens: bool = True) -> dict[str, int]:
        ...

    def save(self, path: str, pretty: bool = True) -> Any:
        ...


class HuggingFaceTokenizer:
    """Adaptador semântico de tokenizers JSON com IDs preservados.

    Use ``HuggingFaceTokenizer.from_file("tokenizer.json")`` para carregar um
    tokenizer previamente obtido de fonte confiável. Nenhuma rede é acessada e
    nenhum modelo/peso é baixado automaticamente.

    ``encode`` devolve ``numpy.ndarray[int64]``; ``decode`` aceita sequência de
    IDs. A classe não treina vocabulários e não presume que IDs de tokenizers
    diferentes sejam intercambiáveis.
    """

    def __init__(self, backend: _TokenizerBackend) -> None:
        required = ("encode", "decode", "get_vocab_size", "get_vocab", "save")
        missing = [name for name in required if not callable(getattr(backend, name, None))]
        if missing:
            raise TypeError(f"backend de tokenizer incompleto; métodos ausentes: {missing}")
        self._backend = backend

    @classmethod
    def from_file(cls, path: str | Path) -> "HuggingFaceTokenizer":
        file_path = Path(path).expanduser()
        if not file_path.is_file():
            raise FileNotFoundError(file_path)
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError(
                "HuggingFaceTokenizer.from_file requer o extra opcional "
                "`pip install minitorch[tokenizers]`"
            ) from exc
        return cls(Tokenizer.from_file(str(file_path)))

    @property
    def vocab_size(self) -> int:
        return int(self._backend.get_vocab_size(with_added_tokens=True))

    def get_vocab(self) -> dict[str, int]:
        """Devolve uma cópia do vocabulário token→ID."""
        return dict(self._backend.get_vocab(with_added_tokens=True))

    def encode(self, text: str, *, add_special_tokens: bool = True) -> np.ndarray:
        if not isinstance(text, str):
            raise TypeError("text deve ser str")
        encoded = self._backend.encode(text, add_special_tokens=add_special_tokens)
        ids = np.asarray(encoded.ids)
        if ids.ndim != 1:
            raise ValueError("backend retornou IDs com shape inesperado")
        if ids.size and (
            not np.issubdtype(ids.dtype, np.integer)
            or np.issubdtype(ids.dtype, np.bool_)
        ):
            raise TypeError("backend retornou IDs que não são inteiros")
        if ids.size and np.issubdtype(ids.dtype, np.unsignedinteger):
            if np.any(ids > np.iinfo(np.int64).max):
                raise OverflowError("ID de token excede int64")
        return ids.astype(np.int64, copy=True)

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        values = list(ids)
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            for value in values
        ):
            raise TypeError("ids deve ser uma sequência unidimensional de inteiros")
        normalized = [int(value) for value in values]
        if any(value < 0 for value in normalized):
            raise ValueError("IDs de token devem ser não negativos")
        if any(value > np.iinfo(np.int64).max for value in normalized):
            raise OverflowError("ID de token excede int64")
        return str(self._backend.decode(normalized, skip_special_tokens=skip_special_tokens))

    def save(self, path: str | Path, *, pretty: bool = True) -> None:
        """Salva a configuração JSON do tokenizer em um caminho local."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        self._backend.save(str(target), pretty=pretty)

    def __repr__(self) -> str:
        return f"HuggingFaceTokenizer(vocab_size={self.vocab_size})"
