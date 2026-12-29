# CorpusBuilder (CorpusOpus)

**Local, deterministic parallel corpus aligner and book-to-chapter PDF splitter** built for creating high-precision bilingual datasets (calibrated for literary **English ↔ Persian** and supporting **8+ languages**: `en`, `fa`, `ar`, `de`, `fr`, `es`, `tr`, `ru`).

CorpusBuilder runs 100% locally on your machine with **NVIDIA CUDA GPU acceleration** (automatic FP16 inference with seamless CPU fallback), ships with a fully offline web UI, and packages into a self-contained **Windows Installer (`.exe`)**.

---

## Key Features

- **Integrated PDF Splitter & Footnote Stripper (FolioSplit Studio V2):**
  - Open full book PDFs directly in the browser, detect/insert chapters, strip footnotes/headers/footers, and send clean `.txt` chapters straight into the Aligner's Source or Target queue.
- **Automatic Chapter Pairing:**
  - Drag-and-drop files or folders (`.txt`, `.md`, `.docx`) and preview automatic chapter matching before starting a job.
- **Deterministic Sentence Segmentation:**
  - Default punctuation-first book rules engine tailored for edited English and Persian prose (handles abbreviations, dialogue attribution, parentheticals, footnotes, and ellipses deterministically), with optional neural segmentation via `wtpsplit` (`SaT`).
- **Neural Cross-Lingual Alignment (`LaBSE` + Margin-Aware Banded DP):**
  - Uses `sentence-transformers/LaBSE` embeddings over 1-, 2-, and 3-sentence windows (exact transformer encoding on GPU; fast log-length pooling on large CPU runs).
  - Margin-aware banded dynamic programming aligns `1:1`, `1:2`, `2:1`, `1:3`, `3:1`, `2:2`, `1:0`, and `0:1` beads while discounting same-chapter background similarity.
  - SHA-256 disk caching for ingested chapters, segments, and embeddings makes re-runs near-instant.
- **Interactive Review & Human-in-the-Loop Triage:**
  - Pairs are automatically triaged into **Accepted**, **Needs Review**, and **Dropped** using configurable similarity and length-ratio thresholds.
  - Edit source/target text inline (with live LaBSE similarity rescoring), accept/drop pairs, or merge adjacent pairs directly in the UI with keyboard shortcuts.
- **Single-Job & Multi-Book Corpus Exports:**
  - **Single Job:** `TMX`, `JSONL`, `TSV`, `Parquet` (optionally including `review` pairs).
  - **General Corpus Builder (Multi-Job):** Combine multiple completed books into a unified corpus in **Mizan Bundle**, **Moses ZIP**, `TMX`, `Parquet`, `JSONL`, or `TSV` format with optional deduplication, minimum similarity filter, and deterministic train/val/test splits.
- **First-Run Model Downloader & Offline UI:**
  - All frontend libraries (Tailwind CSS, Alpine.js, PDF.js, pdf-lib, JSZip, Lucide) are bundled locally in `static/vendor/`.
  - On first launch, the app automatically downloads `sentence-transformers/LaBSE` (~1.8 GB) once with a live byte-level progress bar and caches it locally.

---

## Pipeline Architecture

```text
PDF Book (optional)
  └─▶ FolioSplit Studio V2 (chapter split + footnote strip)
        └─▶ .txt / .md / .docx Chapters
              ├─▶ 1. Load & Normalize (Unicode NFC, paragraph cleanup, SHA-256 cache)
              ├─▶ 2. Segment (Book Rules engine or optional wtpsplit SaT)
              ├─▶ 3. Align (LaBSE 1–3 sentence windows + margin-aware banded DP)
              ├─▶ 4. Score & Triage (Accepted / Needs Review / Dropped)
              └─▶ 5. Interactive Review & Export (TMX / JSONL / TSV / Parquet / Moses / Mizan)
```

---

## Quick Start — Windows Installer (`.exe`)

If you have the built installer `CorpusBuilder-Setup-2.0.0.exe`:

1. Run **`CorpusBuilder-Setup-2.0.0.exe`** (installs per-user by default—no administrator privileges required—with Start Menu and optional Desktop shortcuts).
2. Launch **CorpusBuilder**. A console window starts the local server and automatically opens the web UI in your browser (`http://127.0.0.1:8000`).
3. **First launch only:** If `sentence-transformers/LaBSE` is not already in your local Hugging Face cache, a progress bar at the top of the page automatically downloads the ~1.8 GB model once. Subsequent launches start immediately and work completely offline.
4. Keep the console window open while using the app; close it or press `Ctrl+C` to stop the server.

**Data & Cache Locations (Installed App):**
- Jobs, uploads, exports, and alignment cache: `%LOCALAPPDATA%\CorpusBuilder\data`
- Cached LaBSE model weights: `%USERPROFILE%\.cache\huggingface\hub`

---

## Running from Source

### Prerequisites
- **Python 3.10+** (tested up to Python 3.14)
- Optional: NVIDIA GPU + up-to-date NVIDIA driver for CUDA acceleration

### Setup & Run

```powershell
# 1. Clone the repository
git clone https://github.com/Batman7836/CorpusOpus.git
cd CorpusOpus

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies (and optional dev tools)
pip install -e ".[dev]"

# (Optional) Install CUDA-enabled PyTorch for GPU acceleration
# See https://pytorch.org/get-started/locally/ for your CUDA version.

# 4. Launch the app
python launcher.py
# Or run uvicorn directly:
# uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000` in your browser.

### Running Tests

```powershell
pytest -q
```

---

## Building the Self-Contained Windows Installer (`.exe`)

The repository includes a full PyInstaller + Inno Setup 6 build pipeline that packages Python, CUDA PyTorch, all NLP dependencies, and the offline frontend into a single Windows Installer `.exe`.

### Build Prerequisites
- Project virtual environment (`.venv`) with `pyinstaller` installed:
  ```powershell
  .\.venv\Scripts\python.exe -m pip install pyinstaller
  ```
- **Inno Setup 6** (installable via winget):
  ```powershell
  winget install --id JRSoftware.InnoSetup
  ```

### Build Command

```powershell
.\build_installer.ps1
```

This script:
1. Runs PyInstaller using [`build_config/corpusbuilder.spec`](build_config/corpusbuilder.spec) to produce the standalone folder `dist\CorpusBuilder\CorpusBuilder.exe`.
2. Compiles [`build_config/corpusbuilder.iss`](build_config/corpusbuilder.iss) with Inno Setup 6 (`ISCC.exe`) to produce `installer_out\CorpusBuilder-Setup-2.0.0.exe`.

> **Note:** Build artifacts (`build/`, `dist/`, `installer_out/`) are excluded from Git via `.gitignore` because the bundled CUDA runtime exceeds GitHub's file size limits. Distribute the compiled installer via GitHub Releases.

---

## Configuration

Settings can be customized via environment variables (prefixed with `CORPUS_`) or a `.env` file in the working directory:

| Variable | Default | Description |
| --- | --- | --- |
| `CORPUS_HOST` | `127.0.0.1` | Bind address used by `launcher.py` |
| `CORPUS_PORT` | `8000` | Preferred port (auto-increments if busy) |
| `CORPUS_NO_BROWSER` | `false` | Set to `1` / `true` to disable auto-opening the browser |
| `CORPUS_DATA_DIR` | `./data` (source) / `%LOCALAPPDATA%\CorpusBuilder\data` (frozen) | Directory for jobs, uploads, outputs, and disk cache |
| `CORPUS_DEFAULT_SAT_MODEL` | `rules` | Default segmenter (`rules` or a `wtpsplit` SaT model name) |
| `CORPUS_EMBEDDING_MODEL` | `sentence-transformers/LaBSE` | Hugging Face SentenceTransformer model ID or local path |
| `CORPUS_EMBED_BATCH_SIZE` | `32` | Batch size for sentence encoding |
| `CORPUS_ACCEPT_THRESHOLD` | `0.62` | Cosine similarity threshold for automatic acceptance |
| `CORPUS_REVIEW_THRESHOLD` | `0.42` | Cosine similarity threshold for flagging review vs. drop |
| `CORPUS_MIN_LENGTH_RATIO` | `0.28` | Minimum target/source character length ratio |
| `CORPUS_MAX_LENGTH_RATIO` | `3.20` | Maximum target/source character length ratio |

---

## REST API Overview

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs` while running.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service health check |
| `GET` | `/api/model/status` | Check LaBSE cache/download progress and compute device (`cuda` / `cpu`) |
| `POST` | `/api/model/download` | Start first-run LaBSE download in the background |
| `POST` | `/api/preview-pairing` | Preview automatic chapter pairing for filenames |
| `POST` | `/api/jobs` | Create & start an alignment job from uploaded files |
| `POST` | `/api/jobs/from-paths` | Create & start an alignment job from local folder/file paths |
| `GET` | `/api/jobs` | List all jobs |
| `GET` | `/api/jobs/{job_id}` | Get job metadata, progress, and summary |
| `PATCH` | `/api/jobs/{job_id}` | Rename a job |
| `DELETE` | `/api/jobs/{job_id}` | Delete a completed/failed/cancelled job and its files |
| `POST` | `/api/jobs/{job_id}/cancel` | Cancel an active job |
| `GET` | `/api/jobs/{job_id}/events` | Server-Sent Events (SSE) stream of live job progress |
| `GET` | `/api/jobs/{job_id}/pairs` | Query aligned pairs with status, chapter, and text filters |
| `PATCH` | `/api/jobs/{job_id}/pairs/{pair_id}` | Edit text or update status (with live LaBSE rescoring) |
| `POST` | `/api/jobs/{job_id}/pairs/{pair_id}/merge-next` | Merge a pair with the following pair in the same chapter |
| `GET` | `/api/jobs/{job_id}/export` | Export single job (`tmx`, `jsonl`, `tsv`, `parquet`) |
| `POST` | `/api/corpus/export` | Merge & export multiple completed jobs (`mizan_bundle`, `moses_zip`, `tmx`, `parquet`, `jsonl`, `tsv`) |

---

## Project Structure

```text
CorpusOpus/
├── app/
│   ├── main.py              # FastAPI routes, SSE streaming, static UI mounting
│   ├── config.py            # Pydantic settings & frozen-safe path resolution
│   ├── models.py            # Pydantic data models (JobRecord, AlignedPair, etc.)
│   ├── model_manager.py     # First-run LaBSE downloader with byte-level progress
│   ├── pipeline.py          # Background JobManager and stage orchestration
│   ├── cache.py             # SHA-256 disk cache for ingest, segments, and embeddings
│   ├── corpus_export.py     # Multi-job general corpus merger & packager
│   └── stages/
│       ├── load.py          # .txt / .md / .docx reader & chapter pairing
│       ├── segment.py       # Deterministic book rules & optional wtpsplit SaT
│       ├── align.py         # LaBSE window embeddings & margin-aware banded DP
│       ├── score.py         # Triage scoring, length-ratio filtering & summary stats
│       └── export.py        # Single-job TMX / JSONL / TSV / Parquet exporters
├── static/
│   ├── index.html           # Main Aligner & FolioSplit host UI
│   ├── app.js               # Alpine.js frontend logic & model download polling
│   ├── splitter.html        # Embedded FolioSplit Studio V2 PDF splitter
│   └── vendor/              # Offline vendored JS (Tailwind, Alpine, PDF.js, pdf-lib, JSZip, Lucide)
├── build_config/
│   ├── corpusbuilder.spec   # PyInstaller spec (CUDA PyTorch + offline UI)
│   └── corpusbuilder.iss    # Inno Setup 6 Windows Installer script
├── tests/                   # Pytest unit & FastAPI integration test suite
├── launcher.py              # Frozen-safe Windows desktop launcher
├── build_installer.ps1      # One-command PyInstaller + Inno Setup build script
└── pyproject.toml           # Project metadata and Python dependencies
```
