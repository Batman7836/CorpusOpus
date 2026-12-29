import hashlib
import json
import os
from pathlib import Path
from typing import Any, TypeVar
import numpy as np
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class DiskCache:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(chunk_size):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def make_key(*parts: str) -> str:
        joined = "|".join(parts).encode("utf-8")
        return hashlib.sha256(joined).hexdigest()[:32]

    def _path(self, namespace: str, key: str, ext: str) -> Path:
        ns_dir = self.root / namespace
        ns_dir.mkdir(parents=True, exist_ok=True)
        return ns_dir / f"{key}.{ext}"

    def get_json(self, namespace: str, key: str) -> Any | None:
        target = self._path(namespace, key, "json")
        if not target.exists():
            return None
        return json.loads(target.read_text(encoding="utf-8"))

    def set_json(self, namespace: str, key: str, data: Any) -> Path:
        target = self._path(namespace, key, "json")
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)
        return target

    def get_model(self, namespace: str, key: str, model_cls: type[T]) -> T | None:
        target = self._path(namespace, key, "json")
        if not target.exists():
            return None
        return model_cls.model_validate_json(target.read_text(encoding="utf-8"))

    def set_model(self, namespace: str, key: str, model: BaseModel) -> Path:
        target = self._path(namespace, key, "json")
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(model.model_dump_json(), encoding="utf-8")
        os.replace(tmp, target)
        return target

    def get_array(self, namespace: str, key: str) -> np.ndarray | None:
        target = self._path(namespace, key, "npy")
        if not target.exists():
            return None
        return np.load(target, allow_pickle=False)

    def set_array(self, namespace: str, key: str, array: np.ndarray) -> Path:
        target = self._path(namespace, key, "npy")
        tmp = target.with_suffix(".npy.tmp")
        with tmp.open("wb") as f:
            np.save(f, array)
        os.replace(tmp, target)
        return target