"""Salvar/carregar estados (``state_dict`` de modelos e otimizadores) em ``.npz``.

O formato é um ZIP de arrays ``.npy`` — legível por ``np.load`` — e **nunca**
usa pickle (carregar arquivos de terceiros não executa código).
"""

from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, Mapping, Union

import numpy as np

from minitorch.tensor import Tensor

__all__ = ["save", "load"]

PathLike = Union[str, os.PathLike]


def _normalize_path(path: PathLike) -> Path:
    p = Path(path)
    return p if p.suffix == ".npz" else p.with_name(p.name + ".npz")


def save(state: Mapping[str, Any], path: PathLike) -> Path:
    """Grava um mapeamento ``nome → array/Tensor/número`` em ``path`` (.npz).

    A escrita é atômica (arquivo temporário + rename). Devolve o caminho final.
    """
    arrays: Dict[str, np.ndarray] = {}
    for key, value in state.items():
        if not isinstance(key, str) or not key:
            raise TypeError(f"chaves devem ser strings não vazias; recebeu {key!r}")
        arr = np.asarray(value.data if isinstance(value, Tensor) else value)
        if arr.dtype == object:
            raise TypeError(f"valor de {key!r} não é numérico (dtype=object)")
        arrays[key] = arr
    dest = _normalize_path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for key, arr in arrays.items():
                with zf.open(key + ".npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, arr, allow_pickle=False)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return dest


def load(path: PathLike) -> Dict[str, np.ndarray]:
    """Lê um arquivo gravado por :func:`save` e devolve ``nome → np.ndarray``."""
    p = Path(path)
    if not p.exists():
        p = _normalize_path(path)
    with np.load(p, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
