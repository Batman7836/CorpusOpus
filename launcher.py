"""Desktop launcher entrypoint for packaged CorpusBuilder Windows application."""
from __future__ import annotations

import multiprocessing
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser


def _find_available_port(host: str = "127.0.0.1", preferred: int = 8000) -> int:
    for port in range(preferred, preferred + 25):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _open_browser_when_ready(url: str, health_url: str) -> None:
    for _ in range(120):
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.25)


def main() -> None:
    multiprocessing.freeze_support()

    # Ensure UTF-8 console output on Windows
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    host = os.environ.get("CORPUS_HOST", "127.0.0.1")
    preferred_port = int(os.environ.get("CORPUS_PORT", "8000"))
    port = _find_available_port(host, preferred_port)
    url = f"http://{host}:{port}"
    health_url = f"{url}/api/health"

    print("=" * 62)
    print("  CorpusBuilder v2.0.0 — Local Parallel Corpus Aligner")
    print("=" * 62)
    print(f"  Web UI:      {url}")

    from app.config import settings
    from app.main import app
    from app.model_manager import detect_compute_device, is_model_cached

    _, device_label = detect_compute_device()
    cached = is_model_cached(settings.embedding_model)
    print(f"  Compute:     {device_label}")
    print(f"  Data Folder: {settings.data_dir}")
    print(f"  LaBSE Model: {'Cached & Ready' if cached else 'Will download on first launch (~1.8 GB)'}")
    print("-" * 62)
    print("  Opening your browser automatically...")
    print("  Keep this window open while using CorpusBuilder.")
    print("  Press Ctrl+C or close this window to stop the server.")
    print("=" * 62)

    if os.environ.get("CORPUS_NO_BROWSER", "").lower() not in ("1", "true", "yes"):
        threading.Thread(
            target=_open_browser_when_ready,
            args=(url, health_url),
            daemon=True,
        ).start()

    import uvicorn

    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
    )


if __name__ == "__main__":
    main()
