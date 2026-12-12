"""Idempotentno postavljanje izmišljenih demonstracijskih dopuštenja u odvojenoj demo bazi (PERM-008)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prolaz.domain.clock import Clock, SystemClock
from prolaz.domain.permissions import PermissionService
from prolaz.paths import database_path, resource_path
from prolaz.persistence.database import Database


@dataclass(frozen=True)
class DemoSeedSpec:
    raw_plate: str
    display_text: str
    owner_label: str
    notes: str
    enabled: bool = True
    entry_allowed: bool = True
    exit_allowed: bool = True
    expired_offset_ms: int | None = None  # ako je negativan, postavlja valid_until u prošlost


def _gallery_seed_specs() -> tuple[DemoSeedSpec, ...]:
    gallery = json.loads(resource_path("config/demo_plates.json").read_text(encoding="utf-8"))["demo"]
    return tuple(
        DemoSeedSpec(
            raw_plate=p["display_text"], display_text=p["display_text"],
            owner_label=p["label"], notes=f"PNG galerija: {p['id']} ({p['expected_role']}).",
            enabled=p["expected_role"] != "blocked",
            expired_offset_ms=-3_600_000 if p["expected_role"] == "expired" else None,
        )
        for p in gallery if p["expected_role"] != "unknown"
    )


# Isti izvor istine za PNG galeriju i prava; nepoznate oznake se ne seedaju.
DEMO_SEED_PLATES = _gallery_seed_specs()


def setup_demo_database(
    *,
    data_dir: Path | str | None = None,
    db_filename: str = "prolaz_demo.sqlite3",
    clock: Clock | None = None,
) -> dict[str, Any]:
    """Stvara ili dopunjava odvojenu demo bazu bez brisanja postojeće korisničke baze."""
    active_clock = clock or SystemClock()
    target_db = database_path(data_dir=data_dir, filename=db_filename)
    db = Database(target_db, clock=active_clock)
    try:
        db.apply_migrations()
        svc = PermissionService(db, clock=active_clock)
        now_ms = active_clock.utc_ms()
        created: list[str] = []
        existing: list[str] = []

        for spec in DEMO_SEED_PLATES:
            key_candidate = "".join(ch for ch in spec.raw_plate.upper() if ch not in {" ", "-"})
            if svc.get("HR_DEMO", key_candidate) is not None:
                existing.append(key_candidate)
                continue
            valid_from = None
            valid_until = None
            if spec.expired_offset_ms is not None:
                valid_from = now_ms + spec.expired_offset_ms - 86_400_000
                valid_until = now_ms + spec.expired_offset_ms
            rec = svc.create(
                spec.raw_plate,
                profile="HR_DEMO",
                display_text=spec.display_text,
                owner_label=spec.owner_label,
                notes=spec.notes,
                enabled=spec.enabled,
                valid_from_ms=valid_from,
                valid_until_ms=valid_until,
                entry_allowed=spec.entry_allowed,
                exit_allowed=spec.exit_allowed,
                reason="Početno demo-setup punjenje izmišljenih oznaka",
            )
            created.append(rec.plate_key)

        return {
            "database_path": str(target_db),
            "namespace": "HR_DEMO",
            "created": created,
            "already_present": existing,
            "total_demo_plates": len(DEMO_SEED_PLATES),
        }
    finally:
        db.close()
