"""Jedinični testovi politike pristupa, statusa, namespacea, T-08/09/10 i file-source guarda (GATE-011)."""

from __future__ import annotations

from pathlib import Path

from prolaz.domain.access import AccessDecisionContext, AccessService
from prolaz.domain.clock import FakeClock
from prolaz.domain.consensus import ConsensusResult, StableReading
from prolaz.domain.models import AccessStatus, BarrierState, Direction, PlateObservation
from prolaz.domain.permissions import PermissionService
from prolaz.persistence.database import Database
from prolaz.persistence.repositories import EventAndOutboxRepository, VisitRepository


def _reading(
    clk: FakeClock,
    key: str = "ZG1234AB",
    *,
    track_id: int = 1,
    epoch: str = "ep-1",
    ocr_score: float | None = 0.96,
    profile: str = "HR_DEMO",
) -> StableReading:
    obs = PlateObservation(
        observation_id=f"obs-{epoch}-{track_id}-{key}",
        source_id="cam:0",
        source_epoch=epoch,
        frame_id=10,
        captured_monotonic_ns=clk.monotonic_ns(),
        captured_utc_ms=clk.utc_ms(),
        bbox_xyxy=(100, 100, 300, 160),
        detection_score=0.92,
        raw_text=key,
        normalized_key=key,
        profile=profile,
        ocr_score=ocr_score,
        char_scores=(ocr_score,) * len(key) if ocr_score is not None else None,
        valid_format=True,
    )
    return StableReading(
        source_id="cam:0",
        source_epoch=epoch,
        track_id=track_id,
        normalized_key=key,
        profile=profile,
        votes=5,
        window_size=5,
        agreement_ratio=1.0,
        span_ms=500.0,
        last_observation=obs,
        last_captured_monotonic_ns=obs.captured_monotonic_ns,
        last_captured_utc_ms=obs.captured_utc_ms,
    )


def _ctx(
    *,
    source_type: str = "camera",
    epoch: str = "ep-1",
    namespace: str = "HR_DEMO",
    direction: Direction = Direction.ENTRY,
    barrier_state: BarrierState = BarrierState.CLOSED,
    has_active_command: bool = False,
    allow_exit_for_open_visit: bool = True,
    automatic_open_for_file_sources: bool = False,
    system_healthy: bool = True,
) -> AccessDecisionContext:
    return AccessDecisionContext(
        source_type=source_type,
        active_source_epoch=epoch,
        namespace=namespace,
        direction=direction,
        run_id="run-policy-1",
        config_hash="hash-1",
        system_healthy=system_healthy,
        barrier_state=barrier_state,
        has_active_command=has_active_command,
        allow_exit_for_open_visit=allow_exit_for_open_visit,
        automatic_open_for_file_sources=automatic_open_for_file_sources,
    )


def test_status_distinction_before_lookup_and_no_fuzzy_match(tmp_path: Path) -> None:
    clk = FakeClock(utc_ms=1_796_115_600_000)
    db = Database(tmp_path / "gate.sqlite3", clock=clk)
    db.apply_migrations()
    perm_svc = PermissionService(db, clock=clk)
    acc_svc = AccessService(db, clock=clk)

    perm_svc.create("ZG 1234-AB", profile="HR_DEMO")
    perm_svc.create("RI 731-MN", profile="HR_DEMO", enabled=False)
    perm_svc.create("OS 8402-TK", profile="HR_DEMO", valid_from_ms=100, valid_until_ms=200)

    # 1. Prazan/nečitljiv konsenzus NIKADA nije UNKNOWN
    unreadable_cons = ConsensusResult(
        status=AccessStatus.UNREADABLE, stable_reading=None, leading_key=None,
        leading_votes=0, window_size=3, agreement_ratio=0.0, active_track_count=1,
        closed_track_ids=(), reason_code="LOW_OCR_SCORE",
    )
    d_unr = acc_svc.decide(unreadable_cons, _ctx())
    assert d_unr.status == AccessStatus.UNREADABLE and d_unr.barrier_command_id is None

    # 2. T-08: Slična oznaka (ZG1234AC umjesto ZG1234AB) mora biti UNKNOWN, nikad fuzzy ALLOWED!
    d_unk = acc_svc.decide_stable_reading(_reading(clk, "ZG1234AC", track_id=1), _ctx())
    assert d_unk.status == AccessStatus.UNKNOWN and d_unk.barrier_command_id is None

    # 3. Različit namespace ne odobrava istu oznaku
    d_ns = acc_svc.decide_stable_reading(
        _reading(clk, "ZG1234AB", track_id=2, profile="LATIN_GENERAL"),
        _ctx(namespace="LATIN_GENERAL"),
    )
    assert d_ns.status == AccessStatus.UNKNOWN and d_ns.barrier_command_id is None

    # 4. Deaktivirano -> BLOCKED; isteklo -> EXPIRED
    d_blk = acc_svc.decide_stable_reading(_reading(clk, "RI731MN", track_id=3), _ctx())
    assert d_blk.status == AccessStatus.BLOCKED and d_blk.barrier_command_id is None

    d_exp = acc_svc.decide_stable_reading(_reading(clk, "OS8402TK", track_id=4), _ctx())
    assert d_exp.status == AccessStatus.EXPIRED and d_exp.barrier_command_id is None

    # 5. Null OCR score nikad ne odobrava
    d_null = acc_svc.decide_stable_reading(_reading(clk, "ZG1234AB", track_id=5, ocr_score=None), _ctx())
    assert d_null.status == AccessStatus.UNREADABLE and d_null.barrier_command_id is None

    # 6. Stale opažanje (>500 ms) pri donošenju odluke ne odobrava (GATE-003)
    stale_r = _reading(clk, "ZG1234AB", track_id=6)
    clk.advance_ms(600)
    d_stale = acc_svc.decide_stable_reading(stale_r, _ctx())
    assert d_stale.status == AccessStatus.STABILIZING and d_stale.reason_code == "STALE_OBSERVATION_AT_DECISION"
    assert d_stale.barrier_command_id is None

    db.close()


def test_file_source_guard_barrier_busy_and_open_visit_exit_exception(tmp_path: Path) -> None:
    clk = FakeClock(utc_ms=1_796_115_600_000)
    db = Database(tmp_path / "gate2.sqlite3", clock=clk)
    db.apply_migrations()
    perm_svc = PermissionService(db, clock=clk)
    acc_svc = AccessService(db, clock=clk)
    visit_repo = VisitRepository(db)
    ev_repo = EventAndOutboxRepository(db)

    p = perm_svc.create("ZG 1234-AB", profile="HR_DEMO")

    # 1. File source (image/video) s automatic_open_for_file_sources=False -> ALLOWED bez naredbe rampe
    d_img = acc_svc.decide_stable_reading(
        _reading(clk, "ZG1234AB", track_id=1),
        _ctx(source_type="image", automatic_open_for_file_sources=False),
    )
    assert d_img.status == AccessStatus.ALLOWED
    assert d_img.barrier_command_id is None
    assert "FILE_SOURCE_NO_AUTO_OPEN" in d_img.reason_code

    # 2. Zauzeta ili pokvarena rampa -> nema paralelne OPEN naredbe
    d_busy = acc_svc.decide_stable_reading(
        _reading(clk, "ZG1234AB", track_id=2),
        _ctx(barrier_state=BarrierState.OPEN),
    )
    assert d_busy.barrier_command_id is None
    assert "BARRIER_NOT_READY" in d_busy.reason_code

    # 3. Live kamera i spremna rampa -> ALLOWED + točno 1 PENDING naredba; 100 ponavljanja iste epizode -> isti rezultat!
    r_live = _reading(clk, "ZG1234AB", track_id=3)
    d_ok = acc_svc.decide_stable_reading(r_live, _ctx())
    assert d_ok.status == AccessStatus.ALLOWED and d_ok.barrier_command_id is not None
    for _ in range(100):
        d_rep = acc_svc.decide_stable_reading(r_live, _ctx())
        assert d_rep.decision_id == d_ok.decision_id
        assert d_rep.barrier_command_id == d_ok.barrier_command_id
        assert d_rep.is_duplicate_episode is True
    assert len(ev_repo.list_events(namespace="HR_DEMO")) == 3  # track 1, 2, 3

    # 4. Politika izlaska postojećeg boravka (GATE-005): deaktiviraj pravo, otvori boravak -> EXIT prolazi, ENTRY NE!
    perm_svc.deactivate(p.id)
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO visits(id, namespace, plate_key, entry_at_ms, status) VALUES ('v-open', 'HR_DEMO', 'ZG1234AB', ?, 'OPEN');",
            (clk.utc_ms(),),
        )
    assert visit_repo.get_open_visit("HR_DEMO", "ZG1234AB") is not None

    d_entry_deact = acc_svc.decide_stable_reading(_reading(clk, "ZG1234AB", track_id=4), _ctx(direction=Direction.ENTRY))
    assert d_entry_deact.status == AccessStatus.BLOCKED and d_entry_deact.barrier_command_id is None

    d_exit_open = acc_svc.decide_stable_reading(_reading(clk, "ZG1234AB", track_id=5), _ctx(direction=Direction.EXIT))
    assert d_exit_open.status == AccessStatus.ALLOWED
    assert d_exit_open.reason_code == "EXIT_ALLOWED_FOR_OPEN_VISIT"
    assert d_exit_open.barrier_command_id is not None

    db.close()
