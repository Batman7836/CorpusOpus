from __future__ import annotations

import fnmatch
import logging
import threading
from pathlib import Path
from typing import Any

from tqdm import tqdm

from app.config import settings

logger = logging.getLogger(__name__)

# Patterns skipped when safetensors weights are available (avoids downloading duplicate 1.8 GB .bin files)
_REDUNDANT_WEIGHT_PATTERNS = (
    "*.bin",
    "*.h5",
    "*.ot",
    "*.msgpack",
    "*.onnx",
    "*.onnx_data",
    "*.tflite",
    "onnx/*",
    "openvino/*",
)


def detect_compute_device() -> tuple[str, str]:
    """Return (device_id, human_readable_label) for PyTorch execution."""
    try:
        import torch

        if torch.cuda.is_available():
            try:
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                gpu_name = "NVIDIA CUDA GPU"
            return "cuda", f"GPU ({gpu_name})"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", "Apple Silicon (MPS)"
    except Exception as exc:
        logger.warning("PyTorch compute device detection fell back to CPU: %s", exc)
    return "cpu", "CPU"


def _should_skip_file(filename: str, has_safetensors: bool) -> bool:
    if not has_safetensors:
        return False
    for pat in _REDUNDANT_WEIGHT_PATTERNS:
        if fnmatch.fnmatch(filename, pat):
            return True
    return False


def is_model_cached(model_name: str = settings.embedding_model) -> bool:
    """Fast local-only check to see if the HuggingFace model is already cached."""
    p = Path(model_name)
    if p.exists() and p.is_dir():
        return True
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=model_name,
            local_files_only=True,
            allow_patterns=["config.json", "modules.json", "model.safetensors", "pytorch_model.bin"],
        )
        # Verify at least one weight file actually exists in the cached snapshot
        snap_dir = Path(
            snapshot_download(
                repo_id=model_name,
                local_files_only=True,
            )
        )
        has_weights = (snap_dir / "model.safetensors").exists() or (
            snap_dir / "pytorch_model.bin"
        ).exists()
        return has_weights
    except Exception:
        return False


class ModelDownloadManager:
    """Tracks and executes first-run download of the LaBSE embedding model with byte-level progress."""

    def __init__(self, model_name: str = settings.embedding_model) -> None:
        self.model_name = model_name
        self._lock = threading.RLock()
        self._done_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._device_id: str | None = None
        self._device_label: str | None = None

        cached = is_model_cached(model_name)
        self._state: str = "ready" if cached else "not_downloaded"
        self._percent: float = 100.0 if cached else 0.0
        self._downloaded_bytes: int = 0
        self._total_bytes: int = 0
        self._current_file: str = ""
        self._message: str = (
            "LaBSE model is cached and ready."
            if cached
            else "LaBSE model (~1.8 GB) needs to be downloaded once before alignment."
        )
        self._error: str | None = None
        if cached:
            self._done_event.set()

    def _get_device_info(self) -> tuple[str, str]:
        if self._device_id is None:
            self._device_id, self._device_label = detect_compute_device()
        return self._device_id, self._device_label or "CPU"

    def get_status(self) -> dict[str, Any]:
        # Re-check cache if not yet ready and not actively downloading
        with self._lock:
            if self._state == "not_downloaded" and is_model_cached(self.model_name):
                self._state = "ready"
                self._percent = 100.0
                self._message = "LaBSE model is cached and ready."
                self._error = None
                self._done_event.set()

            device_id, device_label = self._get_device_info()
            return {
                "model_name": self.model_name,
                "state": self._state,
                "percent": round(self._percent, 1),
                "downloaded_bytes": self._downloaded_bytes,
                "total_bytes": self._total_bytes,
                "current_file": self._current_file,
                "message": self._message,
                "error": self._error,
                "device": device_id,
                "device_label": device_label,
            }

    def start_download(self) -> dict[str, Any]:
        with self._lock:
            if self._state == "ready":
                return self.get_status()
            if self._state == "downloading" and self._thread and self._thread.is_alive():
                return self.get_status()

            if is_model_cached(self.model_name):
                self._state = "ready"
                self._percent = 100.0
                self._message = "LaBSE model is cached and ready."
                self._error = None
                self._done_event.set()
                return self.get_status()

            self._state = "downloading"
            self._percent = 0.0
            self._downloaded_bytes = 0
            self._total_bytes = 0
            self._current_file = ""
            self._message = "Connecting to Hugging Face to check model files..."
            self._error = None
            self._done_event.clear()

            self._thread = threading.Thread(
                target=self._run_download,
                name="labse-model-downloader",
                daemon=True,
            )
            self._thread.start()

        return self.get_status()

    def ensure_ready(self) -> None:
        """Block until the model is downloaded and ready (called by alignment pipeline if needed)."""
        if is_model_cached(self.model_name):
            with self._lock:
                self._state = "ready"
                self._percent = 100.0
                self._message = "LaBSE model is cached and ready."
                self._done_event.set()
            return

        self.start_download()
        self._done_event.wait()
        with self._lock:
            if self._state == "error":
                raise RuntimeError(self._error or "Failed to download LaBSE model.")

    def _run_download(self) -> None:
        try:
            from huggingface_hub import HfApi, hf_hub_download

            api = HfApi()
            info = api.model_info(self.model_name, files_metadata=True)
            siblings = info.siblings or []

            has_safetensors = any(
                s.rfilename == "model.safetensors" for s in siblings
            )
            target_files = [
                s
                for s in siblings
                if s.rfilename
                and not s.rfilename.startswith(".")
                and not _should_skip_file(s.rfilename, has_safetensors)
            ]

            total_bytes = sum(int(s.size or 0) for s in target_files)
            with self._lock:
                self._total_bytes = total_bytes
                self._message = f"Downloading {self.model_name} ({len(target_files)} files)..."

            completed_bytes = 0
            manager = self

            for sibling in target_files:
                filename = sibling.rfilename
                file_size = int(sibling.size or 0)

                with self._lock:
                    self._current_file = filename
                    self._message = f"Downloading {filename}..."

                base_bytes = completed_bytes

                class _ProgressTqdm(tqdm):
                    def __init__(self, *args: Any, **kwargs: Any) -> None:
                        kwargs["disable"] = False
                        super().__init__(*args, **kwargs)
                        self._file_seen = 0

                    def update(self, n: float | None = 1) -> bool | None:
                        inc = int(n or 0)
                        if inc > 0:
                            self._file_seen += inc
                            cur_total = base_bytes + min(self._file_seen, file_size or self._file_seen)
                            with manager._lock:
                                manager._downloaded_bytes = cur_total
                                if manager._total_bytes > 0:
                                    manager._percent = min(
                                        99.5,
                                        (cur_total / manager._total_bytes) * 100.0,
                                    )
                        return super().update(n)

                hf_hub_download(
                    repo_id=self.model_name,
                    filename=filename,
                    tqdm_class=_ProgressTqdm,
                )

                completed_bytes += file_size
                with self._lock:
                    self._downloaded_bytes = completed_bytes
                    if self._total_bytes > 0:
                        self._percent = min(
                            99.5,
                            (completed_bytes / self._total_bytes) * 100.0,
                        )

            with self._lock:
                self._state = "ready"
                self._percent = 100.0
                self._downloaded_bytes = self._total_bytes
                self._current_file = ""
                self._message = "LaBSE model downloaded and ready."
                self._error = None
        except Exception as exc:
            logger.exception("Failed to download model %s", self.model_name)
            with self._lock:
                self._state = "error"
                self._error = str(exc)
                self._message = f"Download failed: {exc}"
        finally:
            self._done_event.set()


model_manager = ModelDownloadManager()
