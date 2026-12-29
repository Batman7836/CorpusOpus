# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for CorpusBuilder (CUDA GPU PyTorch + offline static UI)."""

from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

PROJECT_ROOT = Path(SPECPATH).resolve().parent

# --- Metadata required at runtime by transformers / sentence-transformers / huggingface_hub ---
_META_PKGS = [
    "transformers",
    "sentence-transformers",
    "huggingface-hub",
    "tokenizers",
    "safetensors",
    "torch",
    "tqdm",
    "regex",
    "requests",
    "packaging",
    "filelock",
    "numpy",
    "scipy",
    "scikit-learn",
    "wtpsplit",
    "onnxruntime",
    "pyarrow",
    "pandas",
    "fastapi",
    "uvicorn",
    "pydantic",
    "pydantic-settings",
    "python-docx",
    "lxml",
    "kernels",
]

datas = [
    (str(PROJECT_ROOT / "static"), "static"),
]
for pkg in _META_PKGS:
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass

for pkg in ("wtpsplit", "sentence_transformers", "docx", "certifi", "kernels"):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass

binaries = []
for pkg in ("onnxruntime", "pyarrow", "tokenizers", "hf_xet", "scipy", "sklearn"):
    try:
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass

hiddenimports = [
    "app",
    "app.main",
    "app.config",
    "app.models",
    "app.cache",
    "app.pipeline",
    "app.corpus_export",
    "app.model_manager",
    "app.stages.load",
    "app.stages.segment",
    "app.stages.align",
    "app.stages.score",
    "app.stages.export",
    "multipart",
    "python_multipart",
    "lxml._elementpath",
    "scipy._lib.messagestream",
    "sklearn.utils._typedefs",
    "sklearn.utils._heap",
    "sklearn.utils._sorting",
    "sklearn.utils._vector_sentinel",
    "sklearn.neighbors._partition_nodes",
    "transformers.models.bert",
    "transformers.models.bert.modeling_bert",
    "transformers.models.bert.tokenization_bert",
    "transformers.models.bert.tokenization_bert_fast",
    "transformers.models.xlm_roberta",
    "transformers.models.xlm_roberta.modeling_xlm_roberta",
    "transformers.models.xlm_roberta.tokenization_xlm_roberta",
    "transformers.models.xlm_roberta.tokenization_xlm_roberta_fast",
]

def _walk_submodules(pkg_name: str, *, skip_prefixes: tuple[str, ...] = ()) -> list[str]:
    """Statically discover submodules on disk without importing parent packages."""
    import sys

    rel_dir = Path(*pkg_name.split("."))
    root = None
    for base in (Path(sys.prefix) / "Lib" / "site-packages", PROJECT_ROOT):
        cand = base / rel_dir
        if cand.is_dir():
            root = cand
            break
    if root is None:
        return [pkg_name]
    found = [pkg_name]
    for py_file in root.rglob("*.py"):
        rel = py_file.relative_to(root).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if parts and not any(p.startswith("__") for p in parts):
            mod = ".".join([pkg_name, *parts])
            if skip_prefixes and any(mod == sp or mod.startswith(sp + ".") for sp in skip_prefixes):
                continue
            found.append(mod)
    return sorted(set(found))


for pkg in (
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.protocols",
    "uvicorn.lifespan",
    "sentence_transformers",
    "wtpsplit",
    "kernels",
    "huggingface_hub",
    "accelerate",
    "torch._dynamo.polyfills",
    "transformers.models.auto",
    "transformers.models.bert",
    "transformers.models.xlm_roberta",
):
    try:
        hiddenimports += _walk_submodules(pkg)
    except Exception:
        pass

# Collect all core transformers modules while skipping 200+ unused model architectures
try:
    hiddenimports += _walk_submodules(
        "transformers",
        skip_prefixes=(
            "transformers.models",
            "transformers.cli",
            "transformers.commands",
            "transformers.exporters",
            "transformers.sagemaker",
        ),
    )
except Exception:
    pass

excludes = [
    # Unused heavy packages present in dev venv
    "fitz",
    "pymupdf",
    "pymupdf4llm",
    "pymupdf_layout",
    "pypdfium2",
    "cv2",
    "opencv_python_headless",
    "rapidocr",
    "doclang",
    "tree_sitter",
    "tree_sitter_c",
    "tree_sitter_javascript",
    "tree_sitter_python",
    "tree_sitter_typescript",
    "pytest",
    "_pytest",
    "faker",
    "polyfactory",
    "openpyxl",
    "xlsxwriter",
    "pptx",
    "ebooklib",
    "mailparser",
    "pylatexenc",
    "latex2mathml",
    "tkinter",
    "matplotlib",
    "IPython",
    "jupyter",
    "notebook",
]

a = Analysis(
    [str(PROJECT_ROOT / "launcher.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# Filter out duplicate ' (2).' files, non-runtime dev files, and unused cuDNN-CNN/multi-GPU/profiler DLLs
# (verified unused by LaBSE transformer inference; keeps installer < 2 GB for GitHub Releases)
_DROP_EXTS = (".lib", ".pdb", ".h", ".hpp", ".cuh", ".a")
_DROP_DLLS = {
    "cudnn_engines_precompiled64_9.dll",
    "cusolvermg64_12.dll",
    "cudnn_heuristic64_9.dll",
    "nvperf_host.dll",
}


def _keep_entry(entry):
    dest, src = entry[0], entry[1]
    if " (2)." in dest or " (2)." in src:
        return False
    low = dest.lower()
    if low.endswith(_DROP_EXTS):
        return False
    if Path(low).name in _DROP_DLLS:
        return False
    if "\\torch\\include\\" in low or "/torch/include/" in low:
        return False
    return True


a.binaries = [b for b in a.binaries if _keep_entry(b)]
a.datas = [d for d in a.datas if _keep_entry(d)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="CorpusBuilder",
    icon=str(PROJECT_ROOT / "build_config" / "app_icon.ico"),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="CorpusBuilder",
)
