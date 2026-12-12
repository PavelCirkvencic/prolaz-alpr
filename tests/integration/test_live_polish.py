"""Integracijski testovi za glatki prikaz uživo, HR_ALL profil, holdover i UI interakcije."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from prolaz.barrier.simulator import VirtualTimerScheduler
from prolaz.config import load_config
from prolaz.controller import ProlazController
from prolaz.domain.clock import FakeClock
from prolaz.domain.models import AccessStatus, FramePacket, PlateObservation
from prolaz.domain.normalization import normalize_plate
from prolaz.paths import resource_path
from prolaz.ui.main_window import ProlazMainWindow
from prolaz.vision.engine import DeterministicFakeEngine, EngineInferenceResult
from prolaz.vision.sources import SourceMetadata, SourceType


def test_hr_all_profile_accepts_all_croatian_cities_and_rejects_invalid() -> None:
    for plate in ("BJ 1576-AH", "ZD 123 AB", "DU 9999 ZZ", "ZG 1234-AB", "KC 456 CD", "VK 789 EF"):
        res = normalize_plate(plate, profile="HR_ALL")
        assert res.valid, f"HR_ALL mora prihvatiti {plate}: {res}"
    bad = normalize_plate("XY 1234 AB", profile="HR_ALL")
    assert not bad.valid
    assert bad.reason == "INVALID_PROFILE_SYNTAX"


def test_controller_shows_live_text_honest_profile_mismatch_and_400ms_visual_holdover(
    qtbot, tmp_path: Path
) -> None:
    clk = FakeClock(utc_ms=1_796_115_600_000, monotonic_ns=1_000_000_000)
    sched = VirtualTimerScheduler(clock=clk)
    cfg = load_config(resource_path("config/defaults.toml"))
    ctrl = ProlazController(
        config=cfg,
        db_path=tmp_path / "live_polish.sqlite3",
        engine_factory=DeterministicFakeEngine,
        scheduler=sched,
        clock=clk,
    )
    try:
        # 1. Postavi HR_DEMO profil i pošalji čitljivu BJ1576AH koja ne odgovara HR_DEMO sintaksi
        ctrl.set_profile("HR_DEMO")
        ctrl._on_source_opened(SourceMetadata(
            "camera:0", SourceType.CAMERA, "ep-1", "test", 0, None,
            640, 360, 30, 640, 360, 30,
        ))

        frame1 = FramePacket(
            source_id="camera:0",
            source_epoch="ep-1",
            frame_id=1,
            captured_monotonic_ns=clk.monotonic_ns(),
            captured_utc_ms=clk.utc_ms(),
            image_bgr=np.zeros((360, 640, 3), dtype=np.uint8),
            source_kind="camera",
        )
        obs_mismatch = PlateObservation(
            observation_id="obs-1",
            source_id="camera:0",
            source_epoch="ep-1",
            frame_id=1,
            captured_monotonic_ns=frame1.captured_monotonic_ns,
            captured_utc_ms=frame1.captured_utc_ms,
            bbox_xyxy=(200, 120, 420, 180),
            detection_score=0.31,
            raw_text="BJ1576AH",
            normalized_key=None,
            profile="HR_DEMO",
            ocr_score=0.99,
            char_scores=(0.99,) * 8,
            valid_format=False,
        )
        res1 = EngineInferenceResult(
            frame_identity=frame1.identity,
            observations=(obs_mismatch,),
            detect_ms=40.0,
            ocr_ms=20.0,
            total_ms=60.0,
            is_test_double=True,
        )

        frame_display_calls: list[int] = []
        obs_update_calls: list[tuple] = []
        ctrl.frame_for_display.connect(lambda _f, _o: frame_display_calls.append(1))
        ctrl.observations_updated.connect(lambda o, s: obs_update_calls.append((o, s)))

        ctrl._on_inference_ready(frame1, res1)

        # Mora prikazati stvarno očitanu oznaku BJ1576AH i iskreno objašnjenje profila!
        assert ctrl.state.current_plate_text == "BJ1576AH"
        assert ctrl.state.current_status == AccessStatus.UNREADABLE
        assert "ne odgovara aktivnom profilu (HR_DEMO)" in ctrl.state.current_reason_hr
        # Kamera ne smije prepisati noviji video kadar starim kadrom iz inferencije
        assert len(frame_display_calls) == 0
        assert len(obs_update_calls) == 1

        # 2. Vizualni holdover: 150 ms kasnije prazan kadar zadržava vizualni okvir bez treperenja
        clk.advance_ms(150)
        frame2 = FramePacket(
            source_id="camera:0",
            source_epoch="ep-1",
            frame_id=2,
            captured_monotonic_ns=clk.monotonic_ns(),
            captured_utc_ms=clk.utc_ms(),
            image_bgr=np.zeros((360, 640, 3), dtype=np.uint8),
            source_kind="camera",
        )
        res_empty = EngineInferenceResult(
            frame_identity=frame2.identity,
            observations=(),
            detect_ms=35.0,
            ocr_ms=0.0,
            total_ms=35.0,
            is_test_double=True,
        )
        ctrl._on_inference_ready(frame2, res_empty)
        assert len(ctrl.state.current_observations) == 1

        # 3. Nakon isteka 400 ms holdovera okvir se uredno briše
        clk.advance_ms(300)
        frame3 = FramePacket(
            source_id="camera:0",
            source_epoch="ep-1",
            frame_id=3,
            captured_monotonic_ns=clk.monotonic_ns(),
            captured_utc_ms=clk.utc_ms(),
            image_bgr=np.zeros((360, 640, 3), dtype=np.uint8),
            source_kind="camera",
        )
        ctrl._on_inference_ready(frame3, res_empty)
        assert ctrl.state.current_observations == ()
    finally:
        ctrl.shutdown()


def test_live_view_profile_sync_button_states_and_two_arg_add_permission_signal(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    cfg = load_config(resource_path("config/defaults.toml"))
    ctrl = ProlazController(
        config=cfg,
        db_path=tmp_path / "ui_polish.sqlite3",
        engine_factory=DeterministicFakeEngine,
    )
    win = ProlazMainWindow(ctrl, ui_state_path=tmp_path / "ui_state.json")
    qtbot.addWidget(win)
    try:
        # Zadani profil je LATIN_GENERAL na oba zaslona
        assert ctrl.state.profile == "LATIN_GENERAL"
        assert win.live_view._live_profile_cb.currentData() == "LATIN_GENERAL"
        assert win.settings_view._plate_profile_cb.currentData() == "LATIN_GENERAL"

        # Promjena inline profila na Uživo sinkronizira i kontroler i Postavke
        idx_hr_all = win.live_view._live_profile_cb.findData("HR_ALL")
        assert idx_hr_all >= 0
        win.live_view._live_profile_cb.setCurrentIndex(idx_hr_all)
        assert ctrl.state.profile == "HR_ALL"
        assert win.settings_view._plate_profile_cb.currentData() == "HR_ALL"

        # Gumb Pokreni kameru je onemogućen kad je izvor pokrenut
        ctrl._update_state(source_running=True)
        assert not win.live_view._btn_start_cam.isEnabled()
        assert win.live_view._btn_stop.isEnabled()

        # Klik na "Dodaj dopuštenje za ovu oznaku…" šalje (plate, profile) bez TypeError-a
        captured: list[tuple[str | None, str | None]] = []
        monkeypatch.setattr(
            win.permissions_view,
            "open_add_dialog",
            lambda suggested_plate=None, profile=None: captured.append((suggested_plate, profile)),
        )
        ctrl._update_state(
            current_status=AccessStatus.UNKNOWN,
            current_plate_text="BJ1576AH",
        )
        assert not win.live_view._btn_add_unknown.isHidden()
        win.live_view._btn_add_unknown.click()
        assert captured == [("BJ1576AH", "HR_ALL")]
        assert win.current_section_index() == 1
    finally:
        win.close()
        ctrl.shutdown()
