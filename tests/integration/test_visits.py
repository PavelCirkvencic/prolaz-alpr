"""Integracijski testovi prolaska, boravaka, anomalije sata (T-12), ručnog ispravka i DST prikaza (VISIT-001..009)."""

from __future__ import annotations

import datetime
from pathlib import Path

import pytest

from prolaz.barrier.dispatcher import OutboxDispatcher
from prolaz.barrier.simulator import BarrierSimulator, VirtualTimerScheduler
from prolaz.domain.access import AccessDecisionContext, AccessService
from prolaz.domain.clock import FakeClock
from prolaz.domain.consensus import StableReading
from prolaz.domain.models import Direction, PassageOrigin, PlateObservation
from prolaz.domain.permissions import PermissionService
from prolaz.domain.visits import PassageOutcome, PassageService, PassageValidationError
from prolaz.persistence.database import Database
from prolaz.persistence.repositories import PermissionRepository, VisitRepository
from prolaz.ui.formatting import format_duration_hr, format_utc_ms_local


def _open_and_ack(
    db: Database,
    clk: FakeClock,
    sched: VirtualTimerScheduler,
    sim: BarrierSimulator,
    disp: OutboxDispatcher,
    *,
    key: str,
    direction: Direction,
    track_id: int,
) -> str:
    perm_svc = PermissionService(db, clock=clk)
    if perm_svc.get("HR_DEMO", key) is None:
        perm_svc.create(key, profile="HR_DEMO")
    acc_svc = AccessService(db, clock=clk)
    obs = PlateObservation(
        observation_id=f"obs-{track_id}-{direction.value}-{key}",
        source_id="cam:0",
        source_epoch="ep-1",
        frame_id=track_id,
        captured_monotonic_ns=clk.monotonic_ns(),
        captured_utc_ms=clk.utc_ms(),
        bbox_xyxy=(50, 50, 250, 120),
        detection_score=0.94,
        raw_text=key,
        normalized_key=key,
        profile="HR_DEMO",
        ocr_score=0.97,
        char_scores=(0.97,) * len(key),
        valid_format=True,
    )
    reading = StableReading(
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
    ctx = AccessDecisionContext(
        source_type="camera",
        active_source_epoch="ep-1",
        namespace="HR_DEMO",
        direction=direction,
        run_id="run-visit-1",
    )
    dec = acc_svc.decide_stable_reading(reading, ctx)
    assert dec.barrier_command_id is not None
    disp.dispatch_command(dec.barrier_command_id)
    sched.advance_ms(800)  # OPENING -> OPEN + OPEN_ACK
    return dec.barrier_command_id


def test_full_visit_lifecycle_duplicates_anomalies_and_manual_correction(tmp_path: Path) -> None:
    # 2026-12-01T10:00:00Z = 1796119200000 ms
    t_entry = int(datetime.datetime(2026, 12, 1, 10, 0, 0, tzinfo=datetime.UTC).timestamp() * 1000)
    clk = FakeClock(utc_ms=t_entry - 800)  # nakon 800ms OPENING-a bit će točno 10:00:00Z
    sched = VirtualTimerScheduler(clock=clk)
    db = Database(tmp_path / "visits.sqlite3", clock=clk)
    db.apply_migrations()

    sim = BarrierSimulator(opening_ms=800, passage_timeout_ms=10_000, closing_ms=800, scheduler=sched, clock=clk)
    disp = OutboxDispatcher(db, sim, clock=clk)
    psvc = PassageService(db, clock=clk)
    vrepo = VisitRepository(db)

    # 1. Samo OPEN_ACK (bez passage potvrde) NE stvara boravak!
    cmd_entry = _open_and_ack(db, clk, sched, sim, disp, key="ZG1234AB", direction=Direction.ENTRY, track_id=1)
    assert vrepo.get_open_visit("HR_DEMO", "ZG1234AB") is None

    # Krivi smjer za istu naredbu mora biti odbijen!
    with pytest.raises(PassageValidationError, match="Smjer potvrde"):
        psvc.confirm(cmd_entry, Direction.EXIT, PassageOrigin.TEST_SIMULATED)

    # 2. Potvrda ENTRY prolaska -> otvara boravak; ponovljena potvrda istog command_id -> idempotentno bez duplikata!
    res1 = psvc.confirm(cmd_entry, Direction.ENTRY, PassageOrigin.TEST_SIMULATED)
    assert res1.outcome == PassageOutcome.ENTRY_VISIT_OPENED
    assert res1.visit is not None and res1.visit.status == "OPEN"
    assert res1.visit.entry_at_ms == t_entry

    res1_dup = psvc.confirm(cmd_entry, Direction.ENTRY, PassageOrigin.TEST_SIMULATED)
    assert res1_dup.outcome == PassageOutcome.DUPLICATE_PASSAGE_IGNORED
    assert res1_dup.already_confirmed is True
    assert db.connection.execute("SELECT COUNT(*) FROM passages;").fetchone()[0] == 1

    sim.notify_passage_confirmed(cmd_entry)
    sched.advance_ms(800)

    # 3. Dupli ulaz (nova naredba dok boravak već traje) -> ALREADY_INSIDE bez drugog boravka
    cmd_dup_entry = _open_and_ack(db, clk, sched, sim, disp, key="ZG1234AB", direction=Direction.ENTRY, track_id=2)
    res_dup_in = psvc.confirm(cmd_dup_entry, Direction.ENTRY, PassageOrigin.TEST_SIMULATED)
    assert res_dup_in.outcome == PassageOutcome.ALREADY_INSIDE
    assert db.connection.execute("SELECT COUNT(*) FROM visits WHERE status='OPEN';").fetchone()[0] == 1
    sim.notify_passage_confirmed(cmd_dup_entry)
    sched.advance_ms(800)

    # 4. Izlaz točno u 10:12:34 UTC -> 754 sekunde (SDD §13.4)
    t_exit = int(datetime.datetime(2026, 12, 1, 10, 12, 34, tzinfo=datetime.UTC).timestamp() * 1000)
    clk.set_utc_ms(t_exit - 800)
    cmd_exit = _open_and_ack(db, clk, sched, sim, disp, key="ZG1234AB", direction=Direction.EXIT, track_id=3)
    res_out = psvc.confirm(cmd_exit, Direction.EXIT, PassageOrigin.TEST_SIMULATED)
    assert res_out.outcome == PassageOutcome.EXIT_VISIT_CLOSED
    assert res_out.visit is not None and res_out.visit.status == "CLOSED"
    assert res_out.visit.duration_s == pytest.approx(754.0)
    sim.notify_passage_confirmed(cmd_exit)
    sched.advance_ms(800)

    # 5. Izlaz bez ulaza -> EXIT_WITHOUT_ENTRY (ne stvara izmišljeni ulaz)
    cmd_no_in = _open_and_ack(db, clk, sched, sim, disp, key="ST4821KM", direction=Direction.EXIT, track_id=4)
    res_no_in = psvc.confirm(cmd_no_in, Direction.EXIT, PassageOrigin.TEST_SIMULATED)
    assert res_no_in.outcome == PassageOutcome.EXIT_WITHOUT_ENTRY
    assert res_no_in.visit is None
    sim.notify_passage_confirmed(cmd_no_in)
    sched.advance_ms(800)

    # 6. T-12: Anomalija sata (UTC skok unatrag prije izlaza) -> CLOCK_ANOMALY i duration_s=None
    cmd_t12_in = _open_and_ack(db, clk, sched, sim, disp, key="RI731MN", direction=Direction.ENTRY, track_id=5)
    psvc.confirm(cmd_t12_in, Direction.ENTRY, PassageOrigin.TEST_SIMULATED)
    sim.notify_passage_confirmed(cmd_t12_in)
    sched.advance_ms(800)

    clk.jump_utc_ms(-300_000)  # sat skočio 5 min unatrag!
    cmd_t12_out = _open_and_ack(db, clk, sched, sim, disp, key="RI731MN", direction=Direction.EXIT, track_id=6)
    res_anom = psvc.confirm(cmd_t12_out, Direction.EXIT, PassageOrigin.TEST_SIMULATED)
    assert res_anom.outcome == PassageOutcome.EXIT_CLOCK_ANOMALY
    assert res_anom.visit is not None
    assert res_anom.visit.status == "CLOCK_ANOMALY"
    assert res_anom.visit.duration_s is None
    sim.notify_passage_confirmed(cmd_t12_out)
    sched.advance_ms(800)

    # 7. Ručno zatvaranje otvorenog boravka (MANUAL_CORRECTION) s obveznim razlogom i auditom
    cmd_man_in = _open_and_ack(db, clk, sched, sim, disp, key="PU619AB", direction=Direction.ENTRY, track_id=7)
    r_man = psvc.confirm(cmd_man_in, Direction.ENTRY, PassageOrigin.TEST_SIMULATED)
    assert r_man.visit is not None
    with pytest.raises(ValueError, match="razlog"):
        psvc.manual_close_visit(r_man.visit.id, reason="")
    closed_man = psvc.manual_close_visit(r_man.visit.id, reason="Vozilo izašlo na servisni izlaz")
    assert closed_man.status == "MANUAL_CORRECTION"
    audits = PermissionRepository(db).list_audit_log(entity_type="visit", entity_id=r_man.visit.id)
    assert audits[0]["action"] == "MANUAL_CORRECTION"
    assert audits[0]["before"]["status"] == "OPEN" and audits[0]["after"]["status"] == "MANUAL_CORRECTION"
    db.close()


def test_croatian_local_time_dst_and_duration_formatting() -> None:
    # Zima (CET, UTC+1): 2026-12-01 10:00:00 UTC -> 11:00:00 CET
    winter_ms = int(datetime.datetime(2026, 12, 1, 10, 0, 0, tzinfo=datetime.UTC).timestamp() * 1000)
    # Ljeto (CEST, UTC+2): 2026-07-01 10:00:00 UTC -> 12:00:00 CEST
    summer_ms = int(datetime.datetime(2026, 7, 1, 10, 0, 0, tzinfo=datetime.UTC).timestamp() * 1000)

    assert "11:00:00 CET" in format_utc_ms_local(winter_ms)
    assert "12:00:00 CEST" in format_utc_ms_local(summer_ms)
    assert format_utc_ms_local(None) == "—"
    assert format_duration_hr(None, visit_status="OPEN") == "U tijeku"
    assert format_duration_hr(None, visit_status="CLOCK_ANOMALY") == "Anomalija sata"
    assert format_duration_hr(754.0, visit_status="CLOSED") == "12 min 34 s"
