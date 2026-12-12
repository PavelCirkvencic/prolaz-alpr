"""Identitet pojedinog pokretanja aplikacije/pokusa i deterministički konfiguracijski hash."""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from dataclasses import asdict, dataclass
from typing import Any

from prolaz import __version__
from prolaz.config import AppConfig
from prolaz.domain.clock import Clock, SystemClock


def canonical_json(data: Any) -> str:
    """Deterministički kanonizirani JSON bez ovisnosti o redoslijedu ključeva."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_config_hash(config: AppConfig | dict[str, Any]) -> str:
    """Izračunava stabilni SHA-256 hash kanonizirane konfiguracije."""
    payload = config.to_dict() if isinstance(config, AppConfig) else config
    encoded = canonical_json(payload).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def detect_git_commit() -> str | None:
    """Vraća kratki git commit hash ako je dostupan; None ako repozitorij nema commitova ili nije git."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        return None
    return None


@dataclass(frozen=True)
class RunMetadata:
    run_id: str
    started_at_ms: int
    app_version: str
    config_hash: str
    model_manifest_hash: str | None
    source_type: str
    git_commit: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def create_run_metadata(
    config: AppConfig | dict[str, Any],
    *,
    source_type: str = "unspecified",
    model_manifest_hash: str | None = None,
    clock: Clock | None = None,
    run_id: str | None = None,
) -> RunMetadata:
    """Stvara novi nepromjenjivi RunMetadata zapis za pokretanje ili evaluaciju."""
    active_clock = clock or SystemClock()
    return RunMetadata(
        run_id=run_id or str(uuid.uuid4()),
        started_at_ms=active_clock.utc_ms(),
        app_version=__version__,
        config_hash=compute_config_hash(config),
        model_manifest_hash=model_manifest_hash,
        source_type=source_type,
        git_commit=detect_git_commit(),
    )
