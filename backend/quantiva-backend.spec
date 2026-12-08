# -*- mode: python ; coding: utf-8 -*-
"""
backend/quantiva-backend.spec
────────────────────────────────────────────────────────────────────────────────
PyInstaller spec for the Quantiva Desktop Backend (--onedir, cross-platform).

Usage:
    pyinstaller quantiva-backend.spec

Output:
    dist/quantiva-backend/quantiva-backend.exe   (Windows Tauri sidecar)
    dist/quantiva-backend/quantiva-backend       (Linux/macOS Tauri sidecar)

Design Notes:
    • --onedir  → instant startup (< 1.5 s) instead of unpacking hundreds of
      megabytes of Torch/ONNX DLLs from %TEMP% on every launch.
    • console=False for release so no black terminal flashes behind Tauri UI.
      Override via  `QUANTIVA_BUILD_CONSOLE=1` env var for debugging.
    • CPU-only PyTorch is expected in the build venv; CUDA DLLs (> 2 GB)
      are explicitly excluded below as a safety net.
"""

import os
import re
import sys
from pathlib import Path

from PyInstaller.building.datastruct import Tree
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

# ── Build configuration knobs ─────────────────────────────────────────────────

CONSOLE = bool(os.environ.get("QUANTIVA_BUILD_CONSOLE", ""))
DEBUG = bool(os.environ.get("QUANTIVA_BUILD_DEBUG", ""))

BACKEND_DIR = Path(SPECPATH)   # directory containing this .spec file
APP_DIR = BACKEND_DIR / "app"

# ── Hidden imports ────────────────────────────────────────────────────────────
# Packages that PyInstaller's static analysis cannot trace because they are
# imported lazily, behind try/except, or via entry-points / plugins.

hidden_imports = [
    # ── Uvicorn internals (plugin-style imports) ──────────────────────────
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.http.httptools_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.wsproto_impl",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",

    # ── SQLAlchemy / SQLite ───────────────────────────────────────────────
    "sqlalchemy.sql.default_comparator",
    "sqlalchemy.dialects.sqlite",
    "sqlite3",
    "aiosqlite",

    # ── Local Vector DB & ONNX Runtime ────────────────────────────────────
    "qdrant_client",
    "onnxruntime",

    # ── Tokeniser extension registry (tiktoken) ──────────────────────────
    "tiktoken_ext.openai_public",
    "tiktoken_ext",

    # ── ML / Embedding models ────────────────────────────────────────────
    "sentence_transformers",
    "transformers",
    "scipy.special._cdflib",
    "torch",
    "torch.utils",

    # ── Document parsers & security ───────────────────────────────────────
    "pypdfium2",
    "pypdfium2._helpers",
    "docx",
    "openpyxl",
    "defusedxml",
    "defusedxml.ElementTree",
    "pymupdf",
    "fitz",                     # PyMuPDF

    # ── Web / API ────────────────────────────────────────────────────────
    "multipart",
    "python_multipart",
    "email.mime.multipart",

    # ── Credential store backends ────────────────────────────────────────
    "keyring.backends",

    # ── Pydantic / settings ──────────────────────────────────────────────
    "pydantic",
    "pydantic_settings",
    "platformdirs",

    # ── SSE streaming ────────────────────────────────────────────────────
    "sse_starlette",

    # ── Misc runtime deps ────────────────────────────────────────────────
    "psutil",
    "cryptography",
    "PIL",
    "pandas",
    "rank_bm25",
    "tabulate",

    # ── Restricted sandbox ───────────────────────────────────────────────
    "RestrictedPython",

    # ── Observability ────────────────────────────────────────────────────
    "prometheus_client",

    # ── Provider SDKs (OpenAI-compatible / Anthropic use httpx directly) ──
    "google.genai",
    "httpx",
    "httpcore",
    "h11",
    "anyio",
    "sniffio",

    # ── Langchain text splitters ─────────────────────────────────────────
    "langchain_text_splitters",

    # ── Alembic (may be needed for auto-migration at startup) ────────────
    "alembic",

    # ── Standard library modules sometimes missed ────────────────────────
    "multiprocessing",
    "multiprocessing.freeze_support",
]

if sys.platform == "win32":
    hidden_imports.append("keyring.backends.Windows")

# Collect all submodules of packages that rely heavily on lazy/plugin loading.
for pkg in [
    "uvicorn",
    "starlette",
    "fastapi",
    "sqlalchemy",
    "pydantic",
    "keyring",
    "transformers",
    "sentence_transformers",
    "qdrant_client",
]:
    hidden_imports += collect_submodules(pkg)


# ── Data files & extra native binaries ────────────────────────────────────────
# Non-Python files that must be bundled (model configs, tokeniser vocabs, etc.)

datas = []
extra_binaries = []

# Collect package metadata needed at runtime by importlib.metadata / pkg_resources.
for pkg_name in [
    "uvicorn",
    "fastapi",
    "starlette",
    "pydantic",
    "pydantic_settings",
    "sqlalchemy",
    "sentence_transformers",
    "transformers",
    "keyring",
    "pypdfium2",
    "qdrant-client",
    "onnxruntime",
    "aiosqlite",
    "defusedxml",
    "tiktoken",
    "sse_starlette",
    "platformdirs",
    "prometheus_client",
    "tabulate",
    "h11",
    "httpx",
    "httpcore",
    "anyio",
    "sniffio",
]:
    try:
        datas += copy_metadata(pkg_name)
    except Exception:
        pass  # Package not installed in build venv — skip.

# Collect data files for packages with embedded resources.
for pkg_name in [
    "sentence_transformers",
    "transformers",
    "pypdfium2",
    "onnxruntime",
    "tiktoken",
    "tiktoken_ext",
]:
    try:
        datas += collect_data_files(pkg_name)
    except Exception:
        pass

for pkg_name in ["onnxruntime"]:
    try:
        extra_binaries += collect_dynamic_libs(pkg_name)
    except Exception:
        pass

# Include the app package tree without stale __pycache__/.pyc files for worker/dynamic loading.
app_tree = Tree(str(APP_DIR), prefix="app", excludes=["*.pyc", "__pycache__"])

# Bundle portable Tesseract OCR directory if provisioned at build time.
_TESSERACT_BIN = "tesseract.exe" if sys.platform == "win32" else "tesseract"
for tesseract_candidate in (
    BACKEND_DIR / "vendor" / "tesseract",
    APP_DIR / "ingestion" / "vendor" / "tesseract",
):
    if tesseract_candidate.is_dir() and (tesseract_candidate / _TESSERACT_BIN).is_file():
        datas += [(str(tesseract_candidate), "tesseract")]
        break


# ── Excludes ──────────────────────────────────────────────────────────────────
# Strip bloat and legacy SaaS/cloud packages not used in the desktop app.

excludes = [
    # Interactive / GUI toolkits (matplotlib headless Figure stays available for chart_generator)
    "tkinter",
    "_tkinter",
    "Tkinter",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "matplotlib.tests",
    "mpl_toolkits",
    "pylab",

    # PyMuPDF optional heavy layout/ONNX subtree (Quantiva uses core fitz text/table extraction)
    "pymupdf.layout",
    "pymupdf_layout",

    # Interactive / notebook
    "IPython",
    "ipykernel",
    "ipywidgets",
    "jupyter",
    "jupyter_client",
    "jupyter_core",
    "notebook",
    "nbconvert",
    "nbformat",

    # Testing frameworks
    "pytest",
    "pytest_asyncio",
    "pytest_cov",
    "coverage",
    "doctest",

    # Development tools
    "setuptools",
    "pip",
    "wheel",
    "distutils",

    # CUDA compilers/extensions not installed in CPU-only wheel (CUDA DLLs filtered below)
    "triton",
    "apex",

    # Migration-era cloud/SaaS packages not used in desktop mode
    "celery",
    "redis",
    "asyncpg",
    "boto3",
    "botocore",
    "aiobotocore",
    "s3transfer",
    "spacy",
    "thinc",
    "blis",
    "presidio_analyzer",
    "presidio_anonymizer",
]


# ── Analysis ──────────────────────────────────────────────────────────────────

a = Analysis(
    [str(BACKEND_DIR / "run_desktop_backend.py")],
    pathex=[str(BACKEND_DIR)],
    binaries=extra_binaries,
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[str(BACKEND_DIR / "pyinstaller_hooks")],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# ── Filter out CUDA DLLs & deduplicate OpenBLAS DLLs ─────────────────────────

CUDA_PATTERNS = (
    "cublas",
    "cudart",
    "cudnn",
    "cufft",
    "curand",
    "cusolver",
    "cusparse",
    "nccl",
    "nvrtc",
    "nvjitlink",
    "nvToolsExt",
)

filtered_binaries = [
    (name, path, typ)
    for name, path, typ in a.binaries
    if not any(pat.lower() in name.lower() for pat in CUDA_PATTERNS)
]

# Deduplicate OpenBLAS DLLs (`libopenblas*.dll` and same-ABI hashed copies) so bloat isn't duplicated.
seen_openblas_keys = set()
deduped_binaries = []
for name, path, typ in filtered_binaries:
    base_name = os.path.basename(name).lower()
    if "openblas" in base_name and base_name.endswith(".dll"):
        if base_name.startswith("libopenblas"):
            key = "libopenblas"
        else:
            key = re.sub(r"[._-][0-9a-f]{8,}(?=\.dll$)", "", base_name)
        if key in seen_openblas_keys:
            continue
        seen_openblas_keys.add(key)
    deduped_binaries.append((name, path, typ))
a.binaries = deduped_binaries


# ── PYZ (compressed Python archive) ──────────────────────────────────────────

pyz = PYZ(a.pure, a.zipped_data)


# ── EXE ───────────────────────────────────────────────────────────────────────

_ICON_PATH = BACKEND_DIR.parent / "src-tauri" / "icons" / "icon.ico"
_VERSION_FILE = BACKEND_DIR / "version_info.txt"
_EXE_ICON = str(_ICON_PATH) if sys.platform == "win32" and _ICON_PATH.exists() else None
_EXE_VERSION = str(_VERSION_FILE) if sys.platform == "win32" and _VERSION_FILE.exists() else None

exe = EXE(
    pyz,
    a.scripts,
    [],                 # --onedir: no bundled binaries in EXE itself
    exclude_binaries=True,
    name="quantiva-backend",
    debug=DEBUG,
    bootloader_ignore_signals=False,
    strip=False,        # Windows PE doesn't benefit from strip
    upx=False,          # UPX on Windows can trigger AV false positives
    console=CONSOLE,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=_EXE_ICON,
    version=_EXE_VERSION,
)


# ── COLLECT (--onedir output) ────────────────────────────────────────────────

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    app_tree,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="quantiva-backend",
)
