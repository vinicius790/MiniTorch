"""Controle explícito de sementes e estados aleatórios do MiniTorch.

O módulo centraliza as fontes de aleatoriedade usadas com frequência em
experimentos Python/NumPy: ``random`` da biblioteca padrão, o RNG legado
``numpy.random``, o gerador global do MiniTorch e geradores ``Generator``
armazenados em módulos. Não controla bibliotecas externas, processos filhos,
threads BLAS nem dispositivos que o MiniTorch não suporta.
"""

from __future__ import annotations

import copy
import random
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

import numpy as np

from minitorch.tensor import get_rng, manual_seed

__all__ = [
    "seed_everything",
    "capture_rng_state",
    "restore_rng_state",
    "reproducibility_context",
    "environment_report",
]

_SCHEMA_VERSION = 1


def _module_generators(model: Any) -> Dict[str, np.random.Generator]:
    if model is None:
        return {}
    if not callable(getattr(model, "named_modules", None)):
        raise TypeError("model deve expor named_modules() ou ser None")
    out: Dict[str, np.random.Generator] = {}
    for module_name, module in model.named_modules():
        for attribute, value in vars(module).items():
            if isinstance(value, np.random.Generator):
                out[f"{module_name}:{attribute}"] = value
    return out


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
    raise TypeError(f"estado RNG não serializável: {type(value).__name__}")


def capture_rng_state(model: Any = None) -> Dict[str, Any]:
    """Captura os RNGs globais e os ``Generator`` encontrados em ``model``.

    O retorno contém apenas tipos serializáveis por JSON e pode ser incluído em
    metadados de checkpoint sem pickle.
    """
    legacy_name, legacy_keys, legacy_pos, legacy_has_gauss, legacy_cached = np.random.get_state()
    modules = {
        name: {
            "bit_generator": type(generator.bit_generator).__name__,
            "state": _json_safe(copy.deepcopy(generator.bit_generator.state)),
        }
        for name, generator in _module_generators(model).items()
    }
    return {
        "schema_version": _SCHEMA_VERSION,
        "python_random": _json_safe(random.getstate()),
        "numpy_legacy": {
            "algorithm": str(legacy_name),
            "keys": np.asarray(legacy_keys, dtype=np.uint32).tolist(),
            "position": int(legacy_pos),
            "has_gauss": int(legacy_has_gauss),
            "cached_gaussian": float(legacy_cached),
        },
        "minitorch": {
            "bit_generator": type(get_rng().bit_generator).__name__,
            "state": _json_safe(copy.deepcopy(get_rng().bit_generator.state)),
        },
        "module_generators": modules,
    }


def _tuple_tree(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_tuple_tree(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_tuple_tree(item) for item in value)
    return value


def _validate_rng_state(
    state: Dict[str, Any], model: Any, strict: bool
) -> Dict[str, np.random.Generator]:
    if not isinstance(state, dict) or state.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError("schema de estado RNG ausente ou não suportado")
    for key in ("python_random", "numpy_legacy", "minitorch", "module_generators"):
        if key not in state:
            raise ValueError(f"estado RNG sem o campo {key!r}")
    py_state = _tuple_tree(state["python_random"])
    if not isinstance(py_state, tuple) or len(py_state) != 3:
        raise ValueError("estado do random da biblioteca padrão inválido")
    legacy = state["numpy_legacy"]
    if not isinstance(legacy, dict):
        raise ValueError("estado do NumPy legado inválido")
    try:
        keys = np.asarray(legacy["keys"], dtype=np.uint32)
        np.random.RandomState().set_state(
            (
                str(legacy["algorithm"]),
                keys,
                int(legacy["position"]),
                int(legacy["has_gauss"]),
                float(legacy["cached_gaussian"]),
            )
        )
    except (KeyError, TypeError, ValueError, OverflowError, IndexError) as exc:
        raise ValueError("estado do NumPy legado inválido") from exc
    mini = state["minitorch"]
    if (
        not isinstance(mini, dict)
        or mini.get("bit_generator") != type(get_rng().bit_generator).__name__
    ):
        raise ValueError("gerador global do MiniTorch incompatível")
    try:
        probe = type(get_rng().bit_generator)()
        probe.state = copy.deepcopy(mini["state"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("estado do gerador global do MiniTorch inválido") from exc

    targets = _module_generators(model)
    saved_modules = state["module_generators"]
    if not isinstance(saved_modules, dict):
        raise ValueError("mapa de geradores dos módulos inválido")
    if strict and set(targets) != set(saved_modules):
        raise ValueError("estrutura de geradores dos módulos difere do estado salvo")
    for name in set(targets).intersection(saved_modules):
        item = saved_modules[name]
        if not isinstance(item, dict):
            raise ValueError(f"estado RNG inválido para {name}")
        generator = targets[name]
        if item.get("bit_generator") != type(generator.bit_generator).__name__:
            raise ValueError(f"tipo de gerador incompatível para {name}")
        try:
            probe = type(generator.bit_generator)()
            probe.state = copy.deepcopy(item["state"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"estado RNG inválido para {name}") from exc
    return targets


def _apply_rng_state(state: Dict[str, Any], model: Any, strict: bool) -> None:
    targets = _validate_rng_state(state, model, strict)
    py_state = _tuple_tree(state["python_random"])
    legacy = state["numpy_legacy"]
    mini = state["minitorch"]

    random.setstate(py_state)
    np.random.set_state(
        (
            str(legacy["algorithm"]),
            np.asarray(legacy["keys"], dtype=np.uint32),
            int(legacy["position"]),
            int(legacy["has_gauss"]),
            float(legacy["cached_gaussian"]),
        )
    )
    get_rng().bit_generator.state = copy.deepcopy(mini["state"])
    for name, generator in targets.items():
        if name in state["module_generators"]:
            generator.bit_generator.state = copy.deepcopy(state["module_generators"][name]["state"])


def restore_rng_state(state: Dict[str, Any], model: Any = None, *, strict: bool = True) -> None:
    """Restaura atomicamente um estado retornado por :func:`capture_rng_state`.

    Se qualquer componente for inválido, os estados anteriores são restaurados
    antes de propagar a exceção. Com ``strict=True``, a árvore de RNGs do modelo
    precisa corresponder exatamente à árvore salva.
    """
    previous = capture_rng_state(model)
    try:
        _apply_rng_state(state, model, strict)
    except Exception:
        _apply_rng_state(previous, model, strict=False)
        raise


def seed_everything(seed: int, model: Any = None) -> Dict[str, Any]:
    """Define uma semente para Python, NumPy, MiniTorch e RNGs do modelo.

    Cada ``Generator`` distinto encontrado em ``model`` recebe um filho
    determinístico de ``SeedSequence``; geradores compartilhados são semeados
    uma única vez. O valor precisa ser inteiro não negativo e não pode ser bool.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError("seed deve ser um inteiro não negativo")
    seed = int(seed)
    targets = _module_generators(model)
    unique: Dict[int, np.random.Generator] = {}
    for generator in targets.values():
        unique.setdefault(id(generator), generator)

    previous = capture_rng_state(model)
    try:
        random.seed(seed)
        np.random.seed(seed % (2**32))
        manual_seed(seed)
        children = np.random.SeedSequence(seed).spawn(len(unique))
        for generator, child in zip(unique.values(), children, strict=True):
            seeded = type(generator.bit_generator)(child)
            generator.bit_generator.state = copy.deepcopy(seeded.state)
    except Exception:
        _apply_rng_state(previous, model, strict=False)
        raise
    return {
        "seed": seed,
        "python": True,
        "numpy_legacy": True,
        "minitorch_global": True,
        "module_generators": len(unique),
    }


@contextmanager
def reproducibility_context(seed: int, model: Any = None) -> Iterator[Dict[str, Any]]:
    """Aplica uma semente temporária e restaura todos os RNGs ao sair do bloco."""
    previous = capture_rng_state(model)
    report = seed_everything(seed, model)
    try:
        yield report
    finally:
        restore_rng_state(previous, model, strict=False)


def environment_report() -> Dict[str, Any]:
    """Retorna um retrato JSON-safe do ambiente relevante para experimentos."""
    import os
    import platform
    import sys

    import minitorch

    thread_vars = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    return {
        "minitorch": minitorch.__version__,
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "thread_environment": {key: os.environ.get(key) for key in thread_vars},
    }
