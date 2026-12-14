"""Diretórios de experimento offline, com configuração e proveniência auditáveis.

``ExperimentRun`` não depende de MLflow, W&B, banco de dados ou serviço externo.
Cria uma pasta por execução com ``config.json``, ``environment.json`` e
``manifest.json``; artefatos podem ser registrados com tamanho e SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from minitorch.reproducibility import environment_report

__all__ = ["ExperimentRun"]


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"config contém valor não serializável em JSON: {type(value).__name__}")


def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


class ExperimentRun:
    """Uma execução isolada com configuração, ambiente e manifesto de artefatos.

    Exemplo::

        from minitorch.experiment import ExperimentRun
        from minitorch.reproducibility import seed_everything
        from minitorch.training import JSONLLogger

        with ExperimentRun("runs", "moons", {"lr": 0.01}, seed=42) as run:
            seed_everything(42, model)
            logger = JSONLLogger(run.path_for("metrics.jsonl"))
            trainer.callbacks.append(logger)
            trainer.fit(loader, epochs=20)
            run.record_artifact("metrics.jsonl")

    O contexto marca a execução como ``completed`` ou ``failed``. Ele não captura
    stdout nem substitui o logger/checkpoint: esses artefatos são conectados pelo
    usuário através de :meth:`path_for`.
    """

    schema_version = 1

    def __init__(
        self,
        root: Union[str, os.PathLike],
        name: str,
        config: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        *,
        run_id: Optional[str] = None,
        exist_ok: bool = False,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name deve ser uma string não vazia")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
            raise ValueError("seed deve ser um inteiro não negativo ou None")
        if config is not None and not isinstance(config, dict):
            raise TypeError("config deve ser um dict ou None")
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip(".-_")[:64]
        if not slug:
            raise ValueError("name não contém caracteres utilizáveis")
        timestamp = datetime.now(timezone.utc)
        suffix = run_id or uuid.uuid4().hex[:8]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", suffix):
            raise ValueError("run_id deve conter apenas letras, números, '_' e '-' (1–48 chars)")
        folder = f"{timestamp:%Y%m%dT%H%M%SZ}_{slug}_{suffix}"
        self.root = Path(root).expanduser().resolve()
        self.path = self.root / folder
        if self.path.exists() and not exist_ok:
            raise FileExistsError(self.path)
        self.path.mkdir(parents=True, exist_ok=exist_ok)
        self.name = name.strip()
        self.seed = seed
        self.run_id = folder
        self._finished = False
        self._manifest: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "name": self.name,
            "status": "running",
            "created_at": timestamp.isoformat(),
            "finished_at": None,
            "seed": seed,
            "config": "config.json",
            "environment": "environment.json",
            "artifacts": [],
        }
        _atomic_json(self.path / "config.json", _jsonable(config or {}))
        _atomic_json(self.path / "environment.json", environment_report())
        self._write_manifest()

    def path_for(self, relative_path: Union[str, os.PathLike]) -> Path:
        """Retorna um caminho de artefato dentro da execução, criando os pais.

        Caminhos absolutos, vazios, com ``..`` ou que escapem via symlink são
        recusados para impedir que um artefato sobrescreva arquivos externos.
        """
        rel = Path(relative_path)
        if not str(relative_path) or rel.is_absolute() or any(part == ".." for part in rel.parts):
            raise ValueError("caminho de artefato deve ser relativo e não pode conter '..'")
        target = self.path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        root_resolved = self.path.resolve()
        target_resolved = target.resolve(strict=False)
        if not target_resolved.is_relative_to(root_resolved):
            raise ValueError("caminho de artefato escaparia do diretório da execução")
        return target_resolved

    def write_json(self, relative_path: Union[str, os.PathLike], payload: Dict[str, Any]) -> Path:
        """Grava JSON de forma atômica dentro da pasta da execução."""
        if not isinstance(payload, dict):
            raise TypeError("payload deve ser um dict")
        target = self.path_for(relative_path)
        _atomic_json(target, _jsonable(payload))
        return target

    def record_artifact(self, relative_path: Union[str, os.PathLike]) -> Dict[str, Any]:
        """Registra SHA-256 e tamanho de um arquivo já produzido pela execução."""
        target = self.path_for(relative_path)
        if not target.is_file():
            raise FileNotFoundError(f"artefato não encontrado: {target}")
        digest = hashlib.sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        relative = target.relative_to(self.path.resolve()).as_posix()
        item = {
            "path": relative,
            "size_bytes": target.stat().st_size,
            "sha256": digest.hexdigest(),
        }
        self._manifest["artifacts"] = [
            existing for existing in self._manifest["artifacts"] if existing["path"] != relative
        ] + [item]
        self._write_manifest()
        return dict(item)

    def finish(self, status: str = "completed", details: Optional[Dict[str, Any]] = None) -> Path:
        """Finaliza o manifesto. Estados permitidos: completed, failed, interrupted."""
        if self._finished:
            raise RuntimeError("esta execução já foi finalizada")
        if status not in {"completed", "failed", "interrupted"}:
            raise ValueError("status deve ser completed, failed ou interrupted")
        self._manifest["status"] = status
        self._manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        if details:
            self._manifest["details"] = _jsonable(details)
        self._write_manifest()
        self._finished = True
        return self.path / "manifest.json"

    def _write_manifest(self) -> None:
        _atomic_json(self.path / "manifest.json", self._manifest)

    def __enter__(self) -> "ExperimentRun":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        if not self._finished:
            if exc is None:
                self.finish("completed")
            else:
                self.finish("failed", {"error_type": exc_type.__name__, "error": str(exc)[:2000]})
        return False
