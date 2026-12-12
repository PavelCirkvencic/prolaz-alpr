"""Integracijski testovi outbox dispatchera, ograničenog retrya i restart oporavka (BARRIER-006..008, 010)."""

from __future__ import annotations

from pathlib import Path

from prolaz.barrier.dispatcher import OutboxDispatcher
from prolaz.barrier.simulator import BarrierSimulator, VirtualTimerScheduler
from prolaz.domain.access import AccessDecisionContext, AccessService
from prolaz.domain.clock import FakeClock
from prolaz.domain.consensus import StableReading
from prolaz.domain.models import Direction, PlateObservation
from prolaz.domain.permissions import PermissionService
from prolaz.persistence.database import Database
from prolaz.persistence.repositories import EventAndOutboxRepository


def _create_allowed_command(db: Database, clk: FakeClock, key: str, track_id: int) -> str:
    perm_svc = PermissionService(db, clock=clk)
    if perm_svc.get("HR_DEMO", key) is None:
        perm_svc.create(key, profile="HR_DEMO")
    acc_svc = AccessService(db, clock=clk)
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
        ocr_score=0.96,
        char_scores=(0.96,) * len(key),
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
        direction=Direction.ENTRY,
        run_id="run-outbox-1",
    )
    dec = acc_svc.decide_stable_reading(reading, ctx)
    assert dec.barrier_command_id is not None
    return dec.barrier_command_id


def test_outbox_dispatch_idempotent_retry_and_restart_marks_interrupted(tmp_path: Path) -> None:
    db_path = tmp_path / "outbox.sqlite3"
    clk = FakeClock()
    sched = VirtualTimerScheduler(clock=clk)
    db = Database(db_path, clock=clk)
    db.apply_migrations()
    ev_repo = EventAndOutboxRepository(db)

    sim = BarrierSimulator(opening_ms=800, passage_timeout_ms=10_000, closing_ms=800, scheduler=sched, clock=clk)
    dispatcher = OutboxDispatcher(db, sim, clock=clk, max_attempts=3)

    # 1. Normalan dispatch + ponovljeni dispatch istog ID-a prije ACK-a -> 1 ciklus!
    cmd_id = _create_allowed_command(db, clk, "ZG1234AB", track_id=1)
    r1 = dispatcher.dispatch_command(cmd_id)
    assert r1.dispatched is True
    r2 = dispatcher.dispatch_command(cmd_id)
    assert r2.dispatched is True
    assert sim.cycles_started == 1

    sched.advance_ms(800)
    cmd_after_ack = ev_repo.get_command_by_id(cmd_id)
    assert cmd_after_ack is not None and cmd_after_ack.state == "OPEN_ACK" and cmd_after_ack.ack_at_ms is not None

    # Istek čekanja -> NO_PASSAGE
    sched.advance_ms(10_800)
    cmd_done = ev_repo.get_command_by_id(cmd_id)
    assert cmd_done is not None and cmd_done.state == "NO_PASSAGE"

    # 2. Stvori drugu PENDING naredbu koja NIKAD nije dovršena prije gašenja (simulacija pada/restarta)
    stale_cmd_id = _create_allowed_command(db, clk, "ST4821KM", track_id=2)
    assert ev_repo.get_command_by_id(stale_cmd_id).state == "PENDING"  # type: ignore[union-attr]
    db.close()

    # 3. Restart aplikacije: novi Database, novi Simulator, novi OutboxDispatcher -> recover_on_startup()!
    db2 = Database(db_path, clock=clk)
    sim2 = BarrierSimulator(opening_ms=800, passage_timeout_ms=10_000, closing_ms=800, scheduler=sched, clock=clk)
    disp2 = OutboxDispatcher(db2, sim2, clock=clk, max_attempts=3)
    interrupted = disp2.recover_on_startup()

    assert interrupted == [stale_cmd_id]
    assert sim2.cycles_started == 0  # Rampa se NIKADA ne diže automatski nakon restarta!
    stale_rec = EventAndOutboxRepository(db2).get_command_by_id(stale_cmd_id)
    assert stale_rec is not None and stale_rec.state == "INTERRUPTED"

    # Pokušaj dispatcha INTERRUPTED naredbe je odbijen bez otvaranja rampe
    r_after = disp2.dispatch_command(stale_cmd_id)
    assert r_after.dispatched is False and r_after.final_state == "INTERRUPTED"
    assert sim2.cycles_started == 0
    db2.close()
