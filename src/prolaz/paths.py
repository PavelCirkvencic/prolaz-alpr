"""Razrješavanje putanja resursa i korisničkih podatkovnih direktorija.

Radi identično u razvojnom okruženju i u zamrznutom PyInstaller macOS `.app` paketu.
Read-only resursi ne ovise o radnom direktoriju (cwd), a baza i model cache
uvijek se pišu izvan `.app` paketa (u korisnički AppData/Log direktorij ili eksplicitni override).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from prolaz import APP_NAME

ENV_DATA_DIR = "PROLAZ_DATA_DIR"
ENV_LOG_DIR = "PROLAZ_LOG_DIR"
ENV_MODEL_DIR = "PROLAZ_MODEL_DIR"


def is_frozen_bundle() -> bool:
    """Vraća True ako se aplikacija izvodi unutar PyInstaller zamrznutog paketa."""
    return bool(getattr(sys, "frozen", False)) and hasattr(sys, "_MEIPASS")


def resource_root() -> Path:
    """Korijen read-only resursa projekta (neovisan o trenutnom radnom direktoriju)."""
    if is_frozen_bundle():
        return Path(sys._MEIPASS).resolve()  # type: ignore[attr-defined]
    # src/prolaz/paths.py -> parents[2] je korijen repozitorija
    return Path(__file__).resolve().parents[2]


def resource_path(relative: str | Path) -> Path:
    """Vraća apsolutnu putanju do read-only resursa projekta (config, assets, notices)."""
    rel = Path(relative)
    if rel.is_absolute():
        return rel
    return (resource_root() / rel).resolve()


def _qt_standard_dir(kind: str) -> Path | None:
    """Dohvaća konzistentnu korisničku putanju neovisnu o nazivu pokrenute skripte/procesa."""
    try:
        from PySide6.QtCore import QStandardPaths  # noqa: PLC0415

        loc_enum = (
            QStandardPaths.StandardLocation.GenericDataLocation
            if kind == "data"
            else QStandardPaths.StandardLocation.GenericDataLocation
        )
        raw = QStandardPaths.writableLocation(loc_enum)
        if raw:
            return Path(raw) / "hr.seminar.prolaz" / APP_NAME
    except Exception:
        return None
    return None


def writable_data_dir(override: Path | str | None = None) -> Path:
    """Korisnički direktorij za bazu, postavke i lokalne dokaze (nikad unutar .app)."""
    if override is not None:
        target = Path(override).expanduser().resolve()
    elif env_val := os.environ.get(ENV_DATA_DIR):
        target = Path(env_val).expanduser().resolve()
    else:
        qt_dir = _qt_standard_dir("data")
        if qt_dir is not None:
            target = qt_dir.resolve()
        elif sys.platform == "darwin":
            target = (Path.home() / "Library" / "Application Support" / APP_NAME).resolve()
        else:
            target = (Path.home() / ".local" / "share" / APP_NAME.lower()).resolve()

    target.mkdir(parents=True, exist_ok=True)
    return target


def writable_log_dir(override: Path | str | None = None) -> Path:
    """Korisnički direktorij za rotirajuće log datoteke."""
    if override is not None:
        target = Path(override).expanduser().resolve()
    elif env_val := os.environ.get(ENV_LOG_DIR):
        target = Path(env_val).expanduser().resolve()
    elif env_data := os.environ.get(ENV_DATA_DIR):
        target = (Path(env_data).expanduser().resolve() / "logs").resolve()
    elif sys.platform == "darwin":
        target = (Path.home() / "Library" / "Logs" / APP_NAME).resolve()
    else:
        target = (writable_data_dir() / "logs").resolve()

    target.mkdir(parents=True, exist_ok=True)
    return target


def model_cache_dir(override: Path | str | None = None) -> Path:
    """Trajni direktorij za lokalno spremljene ONNX modele i konfiguracije."""
    if override is not None:
        target = Path(override).expanduser().resolve()
    elif env_val := os.environ.get(ENV_MODEL_DIR):
        target = Path(env_val).expanduser().resolve()
    else:
        target = (writable_data_dir() / "models").resolve()

    target.mkdir(parents=True, exist_ok=True)
    return target


def database_path(data_dir: Path | str | None = None, filename: str = "prolaz.sqlite3") -> Path:
    """Zadana putanja SQLite baze unutar korisničkog podatkovnog direktorija."""
    return writable_data_dir(override=data_dir) / filename
