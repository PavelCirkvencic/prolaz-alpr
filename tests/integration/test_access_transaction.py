"""Integracijski testovi transakcijskog rollbacka outboxa, svježeg čitanja revizije i manual overridea (GATE-012)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from prolaz.domain.access import AccessDecisionContext, AccessService
from prolaz.domain.clock import FakeClock
from prolaz.domain.consensus import StableReading
from prolaz.domain.models import AccessStatus, Direction, PlateObservation
from prolaz.domain.permissions import PermissionService
from prolaz.persistence.database import Database
from prolaz.persistence.repositories import EventAndOutboxRepository, PermissionRepository


def _reading(clk: FakeClock, key: str = "ZG1234AB", track_id: int = 1) -> StableReading:
    obs = PlateObservation(
        observation_id=f"obs-{track_id}-{key}",
        source_id="cam:0",
        source_epoch="ep-1",
        frame_id=track_id,
        captured_monotonic_ns=clk.monotonic_ns(),
        captured_utc_ms=clk.utc_ms(),
        bbox_xyxy=(50, 50, 250, 120),
        detection_score=0.95,
        raw_text=key,
        normalized_key=key,
        profile="HR_DEMO",
        ocr_score=0.97,
        char_scores=(0.97,) * len(key),
        valid_format=True,
    )
    return StableReading(
        source_id="cam:0",
        source_epoch="ep-1",
        track_id=track_id,
        normalized_key=key,
        profile="HR_DEMO",
        votes=5,
        window_size=5,
        agreement_ratio=1.0,
        span_ms=500.0,
        last_observation=obs,
        last_captured_monotonic_ns=obs.captured_monotonic_ns,
        last_captured_utc_ms=obs.captured_utc_ms,
    )


def test_rollback_after_event_insert_leaves_zero_events_and_zero_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clk = FakeClock()
    db = Database(tmp_path / "tx_gate.sqlite3", clock=clk)
    db.apply_migrations()
    perm_svc = PermissionService(db, clock=clk)
    acc_svc = AccessService(db, clock=clk)
    ev_repo = EventAndOutboxRepository(db)

    perm_svc.create("ZG 1234-AB", profile="HR_DEMO")

    # Injektiraj SQL grešku TOČNO kod insert_barrier_command (nakon insert_access_event!)
    def _boom(*args, **kwargs):
        raise sqlite3.OperationalError("Simulirani kvar diska pri upisu naredbe rampe")

    monkeypatch.setattr(acc_svc._event_repo, "insert_barrier_command", _boom)

    ctx = AccessDecisionContext(
        source_type="camera",
        active_source_epoch="ep-1",
        namespace="HR_DEMO",
        direction=Direction.ENTRY,
        run_id="run-tx-1",
    )
    with pytest.raises(sqlite3.OperationalError, match="Simulirani kvar"):
        acc_svc.decide_stable_reading(_reading(clk, "ZG1234AB", track_id=1), ctx)

    # Cijela transakcija mora biti vraćena: 0 access_events i 0 barrier_commands!
    assert ev_repo.list_events() == []
    assert ev_repo.list_commands_by_states(("PENDING", "SENT", "OPEN_ACK", "COMPLETED", "FAILED")) == []
    db.close()


def test_serialized_deactivation_before_decision_blocks_open_and_manual_override_audited(tmp_path: Path) -> None:
    clk = FakeClock()
    db = Database(tmp_path / "deact_gate.sqlite3", clock=clk)
    db.apply_migrations()
    perm_svc = PermissionService(db, clock=clk)
    acc_svc = AccessService(db, clock=clk)
    perm_repo = PermissionRepository(db)

    rec = perm_svc.create("ST 4821-KM", profile="HR_DEMO")
    assert rec.revision == 1
    # Deaktivacija neposredno prije donošenja odluke -> revizija 2 mora spriječiti OPEN!
    rec2 = perm_svc.deactivate(rec.id, reason="Test deaktivacije prije odluke")
    assert rec2.revision == 2

    ctx = AccessDecisionContext(
        source_type="camera",
        active_source_epoch="ep-1",
        namespace="HR_DEMO",
        direction=Direction.ENTRY,
        run_id="run-tx-2",
    )
    dec = acc_svc.decide_stable_reading(_reading(clk, "ST4821KM", track_id=2), ctx)
    assert dec.status == AccessStatus.BLOCKED
    assert dec.permission_revision == 2
    assert dec.barrier_command_id is None

    # Ručni override zahtijeva razlog i zapisuje MANUAL_OVERRIDE u event + audit (ne stvara boravak)
    with pytest.raises(ValueError, match="razlog"):
        acc_svc.manual_override_open(reason="   ", context=ctx)

    mo = acc_svc.manual_override_open(reason="Hitna dostava na porti", context=ctx, plate_key="ST4821KM")
    assert mo.is_manual_override is True and mo.barrier_command_id is not None
    audits = perm_repo.list_audit_log(entity_type="access_event", entity_id=mo.decision_id)
    assert len(audits) == 1 and audits[0]["action"] == "MANUAL_OVERRIDE"
    assert db.connection.execute("SELECT COUNT(*) FROM visits;").fetchone()[0] == 0
    db.close()
