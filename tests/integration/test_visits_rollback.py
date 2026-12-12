"""Integracijski test atomarnosti passage+visit transakcije i sigurnog ponovnog pokušaja (VISIT-010)."""

from __future__ import annotations

from pathlib import Path

import pytest

from prolaz.barrier.dispatcher import OutboxDispatcher
from prolaz.barrier.simulator import BarrierSimulator, VirtualTimerScheduler
from prolaz.domain.access import AccessDecisionContext, AccessService
from prolaz.domain.clock import FakeClock
from prolaz.domain.consensus import StableReading
from prolaz.domain.models import Direction, PassageOrigin, PlateObservation
from prolaz.domain.permissions import PermissionService
from prolaz.domain.visits import PassageOutcome, PassageService
from prolaz.persistence.database import Database
from prolaz.persistence.repositories import VisitRepository


def test_passage_and_visit_atomic_rollback_and_clean_retry(tmp_path: Path) -> None:
    db_path = tmp_path / "atomic_visit.sqlite3"
    clk = FakeClock()
    sched = VirtualTimerScheduler(clock=clk)
    db = Database(db_path, clock=clk)
    db.apply_migrations()

    perm_svc = PermissionService(db, clock=clk)
    perm_svc.create("ZG 1234-AB", profile="HR_DEMO")
    acc_svc = AccessService(db, clock=clk)
    sim = BarrierSimulator(opening_ms=800, passage_timeout_ms=10_000, closing_ms=800, scheduler=sched, clock=clk)
    disp = OutboxDispatcher(db, sim, clock=clk)

    obs = PlateObservation(
        observation_id="obs-atom-1",
        source_id="cam:0",
        source_epoch="ep-1",
        frame_id=1,
        captured_monotonic_ns=clk.monotonic_ns(),
        captured_utc_ms=clk.utc_ms(),
        bbox_xyxy=(50, 50, 250, 120),
        detection_score=0.95,
        raw_text="ZG1234AB",
        normalized_key="ZG1234AB",
        profile="HR_DEMO",
        ocr_score=0.96,
        char_scores=(0.96,) * 8,
        valid_format=True,
    )
    reading = StableReading(
        source_id="cam:0",
        source_epoch="ep-1",
        track_id=1,
        normalized_key="ZG1234AB",
        profile="HR_DEMO",
        votes=5,
        window_size=5,
        agreement_ratio=1.0,
        span_ms=500.0,
        last_observation=obs,
        last_captured_monotonic_ns=obs.captured_monotonic_ns,
        last_captured_utc_ms=obs.captured_utc_ms,
    )
    dec = acc_svc.decide_stable_reading(
        reading,
        AccessDecisionContext(
            source_type="camera",
            active_source_epoch="ep-1",
            namespace="HR_DEMO",
            direction=Direction.ENTRY,
            run_id="run-atom-1",
        ),
    )
    cmd_id = dec.barrier_command_id
    assert cmd_id is not None
    disp.dispatch_command(cmd_id)
    sched.advance_ms(800)

    # Injektiraj grešku IZMEĐU insert_passage i insert_open_visit!
    def _fail_mid_tx() -> None:
        raise RuntimeError("Injektirani kvar između passage i visit upisa")

    failing_svc = PassageService(db, clock=clk, after_passage_insert_hook=_fail_mid_tx)
    with pytest.raises(RuntimeError, match="Injektirani kvar"):
        failing_svc.confirm(cmd_id, Direction.ENTRY, PassageOrigin.TEST_SIMULATED)

    # Ponovno otvori bazu i provjeri da NEMA zaostalog passagea ni boravka!
    db.close()
    db2 = Database(db_path, clock=clk)
    vrepo2 = VisitRepository(db2)
    assert vrepo2.get_passage_by_command_id(cmd_id) is None
    assert vrepo2.get_open_visit("HR_DEMO", "ZG1234AB") is None

    # Ponovni pokušaj (retry) s ISTIM command_id bez greške uspije TOČNO jednom
    ok_svc = PassageService(db2, clock=clk)
    r_ok = ok_svc.confirm(cmd_id, Direction.ENTRY, PassageOrigin.TEST_SIMULATED)
    assert r_ok.outcome == PassageOutcome.ENTRY_VISIT_OPENED
    assert r_ok.visit is not None and r_ok.visit.status == "OPEN"
    assert db2.connection.execute("SELECT COUNT(*) FROM passages;").fetchone()[0] == 1
    assert db2.connection.execute("SELECT COUNT(*) FROM visits;").fetchone()[0] == 1

    # Još jedan retry vraća idempotentni DUPLICATE_PASSAGE_IGNORED bez novog reda
    r_dup = ok_svc.confirm(cmd_id, Direction.ENTRY, PassageOrigin.TEST_SIMULATED)
    assert r_dup.outcome == PassageOutcome.DUPLICATE_PASSAGE_IGNORED
    assert db2.connection.execute("SELECT COUNT(*) FROM passages;").fetchone()[0] == 1
    assert db2.connection.execute("SELECT COUNT(*) FROM visits;").fetchone()[0] == 1
    db2.close()
