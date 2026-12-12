"""Integracijski test povezane vertikale kontrolera s test doubleom (APP-001..004, 007..010).

NAPOMENA: Koristi kontrolirani InMemorySequenceSource i DeterministicFakeEngine (is_test_double=True)
isključivo za provjeru poslovne orkestracije, outboxa, passage toka i fail-closed ponašanja —
NE predstavlja empirijsku ALPR evaluaciju.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from prolaz.barrier.simulator import VirtualTimerScheduler
from prolaz.config import load_config
from prolaz.controller import ProlazController
from prolaz.domain.clock import FakeClock
from prolaz.domain.models import AccessStatus, BarrierState, Direction, PlateObservation
from prolaz.paths import resource_path
from prolaz.telemetry import FpsTelemetry
from prolaz.vision.engine import DeterministicFakeEngine
from prolaz.vision.sources import InMemorySequenceSource


def _make_obs(
    fid: int,
    clk: FakeClock,
    epoch: str,
    key: str = "ZG1234AB",
    profile: str = "LATIN_GENERAL",
) -> PlateObservation:
    return PlateObservation(
        observation_id=f"obs-{epoch}-{fid}",
        source_id="synthetic:seq",
        source_epoch=epoch,
        frame_id=fid,
        captured_monotonic_ns=clk.monotonic_ns(),
        captured_utc_ms=clk.utc_ms(),
        bbox_xyxy=(100, 100, 320, 170),
        detection_score=0.92,
        raw_text=key,
        normalized_key=key,
        profile=profile,
        ocr_score=0.96,
        char_scores=(0.96,) * len(key),
        valid_format=True,
    )


def test_controller_vertical_flow_and_stale_epoch_and_fail_closed(qtbot, tmp_path: Path) -> None:
    clk = FakeClock(utc_ms=1_796_115_600_000, monotonic_ns=1_000_000_000)
    sched = VirtualTimerScheduler(clock=clk)
    cfg = load_config(resource_path("config/defaults.toml"))
    db_path = tmp_path / "vertical.sqlite3"

    # Skriptiramo test double koji dinamički koristi trenutni epoch kadra
    class _DynamicTestDoubleEngine(DeterministicFakeEngine):
        def predict(self, frame, *, roi_xyxy=None, profile="LATIN_GENERAL"):
            obs = _make_obs(frame.frame_id, clk, frame.source_epoch, "ZG1234AB", profile=profile)
            clk.advance_ms(120)
            from prolaz.vision.engine import EngineInferenceResult

            return EngineInferenceResult(
                frame_identity=frame.identity,
                observations=(obs,),
                detect_ms=1.0,
                ocr_ms=1.0,
                total_ms=2.0,
                roi_xyxy=roi_xyxy,
                is_test_double=True,
            )

    ctrl = ProlazController(
        config=cfg,
        db_path=db_path,
        engine_factory=_DynamicTestDoubleEngine,
        scheduler=sched,
        clock=clk,
    )
    try:
        # 1. Dodaj dopuštenu oznaku ZG1234AB u aktivnom profilu
        ctrl.create_permission("ZG 1234-AB", profile=cfg.access.profile, owner_label="Test")
        assert len(ctrl.list_permissions()) == 1

        # 2. Pokreni 10 kadrova iz kontroliranog izvora -> >=5 glasova potvrđuje -> ALLOWED -> OPEN_ACK
        frames = [np.full((240, 420, 3), 80, dtype=np.uint8) for _ in range(10)]
        src = InMemorySequenceSource(frames, step_ms=120, clock=clk)
        ctrl.start_source(src, pace_interval_s=0.025)

        qtbot.waitUntil(
            lambda: ctrl.state.last_decision is not None and ctrl.state.last_decision.status == AccessStatus.ALLOWED,
            timeout=4000,
        )
        assert ctrl.state.last_decision is not None
        assert ctrl.state.last_decision.barrier_command_id is not None
        assert ctrl.state.barrier_state == BarrierState.OPENING

        # 3. Pomakni virtualni timer 800 ms -> OPEN_ACK -> gumb za potvrdu prolaska je aktivan!
        sched.advance_ms(800)
        assert ctrl.state.barrier_state == BarrierState.OPEN
        assert ctrl.state.can_confirm_passage is True
        # Prije potvrde prolaska NEMA otvorenog boravka!
        assert len(ctrl.list_visits(status="OPEN")) == 0

        # 4. Zasebna korisnička potvrda prolaska -> otvara boravak i zatvara simuliranu rampu
        p_res = ctrl.confirm_simulated_passage()
        assert p_res is not None
        assert len(ctrl.list_visits(status="OPEN")) == 1
        assert ctrl.state.barrier_state == BarrierState.CLOSING
        sched.advance_ms(800)
        assert ctrl.state.barrier_state == BarrierState.CLOSED

        # 5. Stale epoch test (APP-007): promijeni aktivnu epohu i pošalji zakašnjeli rezultat stare epohe
        old_events_count = len(ctrl.list_events())
        ctrl.domain.set_source_context(source_epoch="nova-epoha-999", source_type="camera")
        from prolaz.domain.models import FramePacket
        from prolaz.vision.engine import EngineInferenceResult

        old_pkt = FramePacket(
            source_id="synthetic:seq", source_epoch="stara-epoha-111", frame_id=99,
            captured_monotonic_ns=clk.monotonic_ns(), captured_utc_ms=clk.utc_ms(),
            image_bgr=np.zeros((64, 64, 3), dtype=np.uint8),
        )
        old_res = EngineInferenceResult(
            frame_identity=old_pkt.identity, observations=(), detect_ms=0.0, ocr_ms=0.0, total_ms=0.0, is_test_double=True
        )
        step = ctrl.domain.process_inference(old_pkt, old_res)
        assert step.ignored_stale_epoch is True
        assert len(ctrl.list_events()) == old_events_count

        # 6. Fail-closed na kvar simulatora (APP-008): sprječava nove odluke, ali pregled dopuštenja radi!
        ctrl.trigger_barrier_fault("Simulirani kvar motora")
        assert ctrl.state.barrier_state == BarrierState.FAULT
        assert ctrl.state.current_status == AccessStatus.SYSTEM_ERROR
        assert len(ctrl.list_permissions()) == 1
        ctrl.reset_barrier_simulation()
        assert ctrl.state.barrier_state == BarrierState.CLOSED

        # 7. Promjena smjera poništava prikupljene glasove
        ctrl.set_direction(Direction.EXIT)
        assert ctrl.state.direction == Direction.EXIT
        assert ctrl.state.current_votes == 0
    finally:
        ctrl.shutdown()


def test_fps_telemetry_interval_and_placeholder_before_enough_samples() -> None:
    tele = FpsTelemetry(window_ms=2000, min_samples=3, min_span_ms=200)
    # Premalo uzoraka -> None / "—"
    tele.record_displayed(("cam:0", "ep1", 1), 1_000_000_000)
    tele.record_displayed(("cam:0", "ep1", 1), 1_100_000_000)  # isti kadar ne smije napuhati FPS
    snap1 = tele.snapshot(1_100_000_000)
    assert snap1.displayed_fps is None and snap1.format_displayed_fps() == "—"

    # 3 različita kadra u 500 ms -> 2 intervala / 0.5 s = 4.0 FPS
    tele.record_displayed(("cam:0", "ep1", 2), 1_250_000_000)
    tele.record_displayed(("cam:0", "ep1", 3), 1_500_000_000)
    snap2 = tele.snapshot(1_500_000_000)
    assert snap2.displayed_fps == 4.0
    assert snap2.processed_fps is None  # odvojeno od prikazanog FPS-a!
