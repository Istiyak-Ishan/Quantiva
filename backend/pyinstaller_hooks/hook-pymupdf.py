"""Targeted PyInstaller hook for PyMuPDF.

The upstream ``hook-pymupdf`` (PyInstaller hooks-contrib, pymupdf >= 2.0)
collects *every* non-Python file in the package.  For PyMuPDF 2.1 that pulls in
the full ``mupdf-devel`` header tree and ~50 MB of layout-analysis ONNX models
that Quantiva's text extractor never loads.

The only runtime payload required by ``fitz.open()`` is ``mupdfcpp64.dll``,
which sits next to the ``_mupdf`` extension module.  Collect just that DLL;
the extension modules themselves are discovered by PyInstaller's normal binary
analysis.
"""

from PyInstaller.utils.hooks import collect_dynamic_libs

binaries = collect_dynamic_libs("pymupdf")
