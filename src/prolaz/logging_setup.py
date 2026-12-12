"""Rotirajuće strukturirano logiranje aplikacije Prolaz (SDD §23.4).

- Rotacija: 5 datoteka × 2 MiB u korisničkom log direktoriju.
- Svaki zapis uključuje UTC vrijeme, razinu, komponentu, run_id i opcionalni decision_id.
- Ne logira sirove kadrove ni osjetljive slike.
"""

from __future__ import annotations

import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from prolaz.paths import writable_log_dir

MAX_LOG_BYTES = 2 * 1024 * 1024  # 2 MiB
BACKUP_COUNT = 5
LOGGER_ROOT_NAME = "prolaz"


class StructuredJsonFormatter(logging.Formatter):
    """Jednolinijski JSON formatter s obveznim poljima time, level, component, run_id."""

    def __init__(self, run_id: str) -> None:
        super().__init__()
        self._run_id = run_id

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.datetime.fromtimestamp(record.created, tz=datetime.UTC).isoformat(
            timespec="milliseconds"
        ).replace("+00:00", "Z")
        payload: dict[str, Any] = {
            "time_utc": ts,
            "level": record.levelname,
            "component": getattr(record, "component", record.name),
            "run_id": getattr(record, "run_id", self._run_id),
            "message": record.getMessage(),
        }
        decision_id = getattr(record, "decision_id", None)
        if decision_id is not None:
            payload["decision_id"] = str(decision_id)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    *,
    run_id: str,
    log_dir: Path | str | None = None,
    level: int = logging.INFO,
    filename: str = "prolaz.log",
) -> tuple[logging.Logger, Path]:
    """Konfigurira rotirajući log za aplikaciju i vraća (root_logger, log_file_path)."""
    target_dir = writable_log_dir(override=log_dir)
    log_file = target_dir / filename

    logger = logging.getLogger(LOGGER_ROOT_NAME)
    logger.setLevel(level)
    logger.propagate = False

    # Ukloni i uredno zatvori prethodne handlere pri ponovnoj konfiguraciji
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        existing.close()

    handler = RotatingFileHandler(
        filename=str(log_file),
        maxBytes=MAX_LOG_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    handler.setLevel(level)
    handler.setFormatter(StructuredJsonFormatter(run_id=run_id))
    logger.addHandler(handler)
    return logger, log_file


def get_component_logger(component: str) -> logging.Logger:
    """Dohvaća pod-logger s nazivom komponente pod 'prolaz.<component>'."""
    return logging.getLogger(f"{LOGGER_ROOT_NAME}.{component}")
