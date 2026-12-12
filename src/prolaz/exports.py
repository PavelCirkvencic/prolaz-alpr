"""Verzionirani UTF-8 CSV i JSON izvoz događaja i boravaka (UIEVENT-005, SDD §15.2)."""

from __future__ import annotations

import csv
import datetime
import json
from pathlib import Path
from typing import Any

from prolaz import __version__
from prolaz.persistence.repositories import AccessEventRecord, VisitRecord
from prolaz.ui.formatting import format_duration_hr, format_utc_ms_local

EXPORT_SCHEMA_VERSION = 1
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: Any) -> str:
    """Štiti CSV izvoz od Excel/Calc formula injectiona bez mijenjanja izvorne baze (UIEVENT-007)."""
    if value is None:
        return ""
    s = str(value)
    if s and s[0] in _FORMULA_PREFIXES:
        return "'" + s
    return s


def export_events_json(
    events: list[dict[str, Any] | AccessEventRecord],
    output_path: Path | str,
    *,
    filters_applied: dict[str, Any] | None = None,
) -> Path:
    dest = Path(output_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = [e.to_dict() if hasattr(e, "to_dict") else dict(e) for e in events]
    for r in rows:
        r["occurred_at_local_zagreb"] = format_utc_ms_local(r.get("occurred_at_ms"))
    payload = {
        "schema_version": EXPORT_SCHEMA_VERSION,
        "export_type": "access_events",
        "app_version": __version__,
        "exported_at_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "filters": filters_applied or {"scope": "all_filtered_records"},
        "row_count": len(rows),
        "records": rows,
    }
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest


def export_events_csv(
    events: list[dict[str, Any] | AccessEventRecord],
    output_path: Path | str,
) -> Path:
    dest = Path(output_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = [e.to_dict() if hasattr(e, "to_dict") else dict(e) for e in events]
    fieldnames = [
        "id",
        "occurred_at_ms",
        "occurred_at_local_zagreb",
        "namespace",
        "plate_key",
        "direction",
        "decision",
        "reason",
        "permission_revision",
        "command_state",
        "episode_key",
        "run_id",
    ]
    with dest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "id": sanitize_csv_cell(r.get("id")),
                    "occurred_at_ms": sanitize_csv_cell(r.get("occurred_at_ms")),
                    "occurred_at_local_zagreb": sanitize_csv_cell(format_utc_ms_local(r.get("occurred_at_ms"))),
                    "namespace": sanitize_csv_cell(r.get("namespace")),
                    "plate_key": sanitize_csv_cell(r.get("plate_key")),
                    "direction": sanitize_csv_cell(r.get("direction")),
                    "decision": sanitize_csv_cell(r.get("decision")),
                    "reason": sanitize_csv_cell(r.get("reason")),
                    "permission_revision": sanitize_csv_cell(r.get("permission_revision")),
                    "command_state": sanitize_csv_cell(r.get("command_state")),
                    "episode_key": sanitize_csv_cell(r.get("episode_key")),
                    "run_id": sanitize_csv_cell(r.get("run_id")),
                }
            )
    return dest


def export_visits_json(
    visits: list[VisitRecord],
    output_path: Path | str,
    *,
    filters_applied: dict[str, Any] | None = None,
) -> Path:
    dest = Path(output_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in visits:
        d = v.to_dict()
        d["entry_at_local_zagreb"] = format_utc_ms_local(v.entry_at_ms)
        d["exit_at_local_zagreb"] = format_utc_ms_local(v.exit_at_ms)
        d["duration_display_hr"] = format_duration_hr(v.duration_s, visit_status=v.status)
        rows.append(d)
    payload = {
        "schema_version": EXPORT_SCHEMA_VERSION,
        "export_type": "visits",
        "app_version": __version__,
        "exported_at_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "filters": filters_applied or {"scope": "all_filtered_records"},
        "row_count": len(rows),
        "records": rows,
    }
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest


def export_visits_csv(
    visits: list[VisitRecord],
    output_path: Path | str,
) -> Path:
    dest = Path(output_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "namespace",
        "plate_key",
        "status",
        "entry_at_ms",
        "entry_at_local_zagreb",
        "exit_at_ms",
        "exit_at_local_zagreb",
        "duration_s",
        "duration_display_hr",
        "entry_passage_id",
        "exit_passage_id",
        "notes",
    ]
    with dest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for v in visits:
            writer.writerow(
                {
                    "id": sanitize_csv_cell(v.id),
                    "namespace": sanitize_csv_cell(v.namespace),
                    "plate_key": sanitize_csv_cell(v.plate_key),
                    "status": sanitize_csv_cell(v.status),
                    "entry_at_ms": sanitize_csv_cell(v.entry_at_ms),
                    "entry_at_local_zagreb": sanitize_csv_cell(format_utc_ms_local(v.entry_at_ms)),
                    "exit_at_ms": sanitize_csv_cell(v.exit_at_ms),
                    "exit_at_local_zagreb": sanitize_csv_cell(format_utc_ms_local(v.exit_at_ms)),
                    "duration_s": sanitize_csv_cell(v.duration_s),
                    "duration_display_hr": sanitize_csv_cell(format_duration_hr(v.duration_s, visit_status=v.status)),
                    "entry_passage_id": sanitize_csv_cell(v.entry_passage_id),
                    "exit_passage_id": sanitize_csv_cell(v.exit_passage_id),
                    "notes": sanitize_csv_cell(v.notes),
                }
            )
    return dest
