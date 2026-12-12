"""Dijagnostika okruženja, instaliranih biblioteka i dostupnih ONNX providera.

Ne otvara kameru, ne preuzima modele i ne pokreće GUI pri uvozu ili pozivu.
"""

from __future__ import annotations

import importlib.metadata
import platform
import sys
from pathlib import Path
from typing import Any

from prolaz import APP_DISPLAY_NAME, APP_NAME, __version__

TRACKED_DISTRIBUTIONS = (
    "prolaz",
    "PySide6",
    "fast-alpr",
    "fast-plate-ocr",
    "open-image-models",
    "onnxruntime",
    "opencv-python-headless",
    "opencv-python",
    "numpy",
    "Pillow",
    "matplotlib",
    "pytest",
    "ruff",
    "pyinstaller",
)


def _dist_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _probe_onnxruntime() -> dict[str, Any]:
    try:
        import onnxruntime as ort  # noqa: PLC0415
    except Exception as exc:  # pragma: no cover - defensive when ORT missing
        return {
            "importable": False,
            "error": str(exc),
            "version": None,
            "available_providers": [],
            "default_provider": "CPUExecutionProvider",
            "coreml_listed_not_verified": False,
            "provider_note": "onnxruntime nije uvoziv.",
        }

    providers = list(ort.get_available_providers())
    coreml_listed = "CoreMLExecutionProvider" in providers
    note = (
        "CPUExecutionProvider je obvezni osnovni provider. "
        "Prisutnost CoreMLExecutionProvider na popisu ne dokazuje kompatibilnost ni ubrzanje "
        "za odabrane ALPR modele bez zasebnog mjernog pokusa."
        if coreml_listed
        else "CPUExecutionProvider je aktivni osnovni provider."
    )
    return {
        "importable": True,
        "version": getattr(ort, "__version__", None),
        "available_providers": providers,
        "default_provider": "CPUExecutionProvider",
        "coreml_listed_not_verified": coreml_listed,
        "provider_note": note,
    }


def _probe_imports() -> dict[str, dict[str, Any]]:
    modules = ("PySide6", "cv2", "numpy", "onnxruntime", "fast_alpr", "fast_plate_ocr", "PIL")
    results: dict[str, dict[str, Any]] = {}
    for mod_name in modules:
        try:
            mod = __import__(mod_name)
            results[mod_name] = {
                "importable": True,
                "version": getattr(mod, "__version__", None),
            }
        except Exception as exc:
            results[mod_name] = {"importable": False, "error": str(exc)}
    return results


def collect_diagnostics(data_dir: Path | None = None) -> dict[str, Any]:
    """Prikuplja JSON-serijalizabilnu dijagnostiku bez aktiviranja kamere ili mreže."""
    packages = {name: _dist_version(name) for name in TRACKED_DISTRIBUTIONS}
    opencv_conflict = bool(packages.get("opencv-python") and packages.get("opencv-python-headless"))
    ort_info = _probe_onnxruntime()
    imports = _probe_imports()

    writable_check: dict[str, Any] = {"checked": False, "path": None, "writable": None}
    if data_dir is not None:
        try:
            data_dir.mkdir(parents=True, exist_ok=True)
            probe_file = data_dir / ".write_probe"
            probe_file.write_text("ok", encoding="utf-8")
            probe_file.unlink()
            writable_check = {"checked": True, "path": str(data_dir), "writable": True}
        except Exception as exc:
            writable_check = {
                "checked": True,
                "path": str(data_dir),
                "writable": False,
                "error": str(exc),
            }

    return {
        "app": {
            "name": APP_NAME,
            "display_name": APP_DISPLAY_NAME,
            "version": __version__,
        },
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "architecture": platform.machine(),
            "platform": platform.platform(),
            "in_venv": sys.prefix != sys.base_prefix,
        },
        "camera_checked": False,
        "model_download_triggered": False,
        "packages": packages,
        "opencv_distribution_conflict": opencv_conflict,
        "imports": imports,
        "onnxruntime": ort_info,
        "data_dir_check": writable_check,
    }
