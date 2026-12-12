"""Jedinični testovi UTF-8 izvoza događaja/boravaka, hrvatskih znakova i CSV zaštite (UIEVENT-005, 007)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from prolaz.exports import (
    export_events_csv,
    export_events_json,
    export_visits_csv,
    export_visits_json,
)
from prolaz.persistence.repositories import VisitRecord
from prolaz.ui.theme import (
    COLOR_ALLOWED,
    COLOR_BG,
    COLOR_DENIED,
    COLOR_PRIMARY,
    COLOR_PRIMARY_TEXT,
    COLOR_SURFACE,
    COLOR_TEXT_PRIMARY,
    contrast_ratio,
)


def test_exports_unicode_croatian_null_exit_and_csv_formula_guard(tmp_path: Path) -> None:
    events = [
        {
            "id": "ev-1",
            "episode_key": "ep1:t1:ENTRY",
            "observation_id": "obs-1",
            "permission_id": 1,
            "permission_revision": 2,
            "plate_key": "ZG1234AB",
            "namespace": "HR_DEMO",
            "direction": "ENTRY",
            "decision": "MANUAL_OVERRIDE",
            "reason": "=CMD|'/C calc'!A0 — Čćžšđ napomena\nnovi red",
            "occurred_at_ms": 1_796_119_200_000,
            "run_id": "run-1",
            "command_state": "OPEN_ACK",
        }
    ]
    visits = [
        VisitRecord(
            id="v-open",
            namespace="HR_DEMO",
            plate_key="ZG1234AB",
            entry_passage_id="p1",
            exit_passage_id=None,
            entry_at_ms=1_796_119_200_000,
            exit_at_ms=None,
            duration_s=None,
            status="OPEN",
            notes="+FORMULA; čćžšđ, test",
        )
    ]

    ej = export_events_json(events, tmp_path / "događaji čćžšđ.json")
    ec = export_events_csv(events, tmp_path / "događaji čćžšđ.csv")
    vj = export_visits_json(visits, tmp_path / "boravci.json")
    vc = export_visits_csv(visits, tmp_path / "boravci.csv")

    # JSON roundtrip čuva izvorne sirove podatke i null vrijednosti
    ev_loaded = json.loads(ej.read_text(encoding="utf-8"))
    assert ev_loaded["schema_version"] == 1
    assert ev_loaded["records"][0]["reason"].startswith("=CMD")
    assert "Čćžšđ" in ev_loaded["records"][0]["reason"]

    vis_loaded = json.loads(vj.read_text(encoding="utf-8"))
    assert vis_loaded["records"][0]["exit_at_ms"] is None
    assert vis_loaded["records"][0]["duration_display_hr"] == "U tijeku"

    # CSV štiti od formula injection prefiksom ' i ispravno citira novi red i hrvatske znakove
    with ec.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["reason"].startswith("'=CMD")
    assert "Čćžšđ" in rows[0]["reason"]

    with vc.open("r", encoding="utf-8", newline="") as fh:
        vrows = list(csv.DictReader(fh))
    assert len(vrows) == 1
    assert vrows[0]["exit_at_ms"] == ""
    assert vrows[0]["duration_display_hr"] == "U tijeku"
    assert vrows[0]["notes"].startswith("'+FORMULA")


def test_theme_wcag_contrast_ratios_meet_minimums() -> None:
    assert contrast_ratio(COLOR_TEXT_PRIMARY, COLOR_SURFACE) >= 4.5
    assert contrast_ratio(COLOR_TEXT_PRIMARY, COLOR_BG) >= 4.5
    assert contrast_ratio(COLOR_PRIMARY_TEXT, COLOR_PRIMARY) >= 4.5
    assert contrast_ratio(COLOR_ALLOWED, COLOR_SURFACE) >= 4.5
    assert contrast_ratio(COLOR_DENIED, COLOR_SURFACE) >= 4.5
