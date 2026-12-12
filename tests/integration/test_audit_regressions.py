"""Regresije pronađene neovisnim funkcionalnim pregledom 12. prosinca 2026.

Test doubles ovdje dokazuju rubne slučajeve orkestracije, a ne kvalitetu OCR-a.
Sve baze i postavke nalaze se u privremenim testnim direktorijima.
"""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest
from PySide6.QtCore import QThread

from prolaz.barrier.simulator import VirtualTimerScheduler
from prolaz.config import load_config
from prolaz.controller import ProlazController
from prolaz.demo import setup_demo_database
from prolaz.domain.clock import FakeClock
from prolaz.domain.consensus import TemporalConsensus
from prolaz.domain.episodes import EpisodeManager
from prolaz.domain.models import AccessStatus, Direction, FramePacket, PlateObservation
from prolaz.domain.permissions import PermissionService
from prolaz.paths import resource_path
from prolaz.persistence.database import Database
from prolaz.persistence.repositories import EventAndOutboxRepository
from prolaz.ui.evaluation_view import EvaluationView
from prolaz.ui.main_window import ProlazMainWindow
from prolaz.ui.settings_view import save_user_overrides_toml
from prolaz.vision.engine import DeterministicFakeEngine, EngineInferenceResult
from prolaz.vision.sources import SourceMetadata, SourceType


def _meta(epoch: str) -> SourceMetadata:
    return SourceMetadata("camera:0", SourceType.CAMERA, epoch, "test", 0, None,
                          420, 240, 30, 420, 240, 30)


def _obs(fid: int, clk: FakeClock, epoch: str = "audit") -> PlateObservation:
    return PlateObservation(
        observation_id=f"{epoch}-{fid}", source_id="camera:0", source_epoch=epoch,
        frame_id=fid, captured_monotonic_ns=clk.monotonic_ns(),
        captured_utc_ms=clk.utc_ms(), bbox_xyxy=(100, 100, 320, 170),
        detection_score=0.98, raw_text="ZG1234AB", normalized_key="ZG1234AB",
        profile="LATIN_GENERAL", ocr_score=0.98, char_scores=(0.98,) * 8,
        valid_format=True,
    )


def _feed(ctrl: ProlazController, clk: FakeClock, fid: int, epoch: str = "audit") -> None:
    obs = _obs(fid, clk, epoch)
    frame = FramePacket(
        source_id="camera:0", source_epoch=epoch, frame_id=fid,
        captured_monotonic_ns=clk.monotonic_ns(), captured_utc_ms=clk.utc_ms(),
        image_bgr=np.zeros((240, 420, 3), dtype=np.uint8), source_kind="camera",
    )
    result = EngineInferenceResult(frame.identity, (obs,), 1.0, 1.0, 2.0)
    ctrl._on_inference_ready(frame, result)
    clk.advance_ms(120)


@pytest.fixture
def audit_controller(qtbot, tmp_path):
    clk = FakeClock(utc_ms=1_800_000_000_000, monotonic_ns=1_000_000_000)
    sched = VirtualTimerScheduler(clock=clk)
    ctrl = ProlazController(
        config=load_config(), db_path=tmp_path / "audit.sqlite3", clock=clk,
        scheduler=sched, engine_factory=DeterministicFakeEngine,
    )
    ctrl.create_permission("ZG1234AB", profile="LATIN_GENERAL")
    ctrl._on_source_opened(_meta("audit"))
    ctrl._update_state(model_ready=True, model_healthy=True)
    ctrl._recompute_health()
    yield ctrl, clk, sched
    ctrl.shutdown()


def test_stopping_source_rejects_queued_final_vote(audit_controller):
    ctrl, clk, _ = audit_controller
    for fid in range(1, 5):
        _feed(ctrl, clk, fid)
    assert not ctrl.list_events()
    ctrl.stop_source()
    _feed(ctrl, clk, 5)  # Simulira već emitiran Qt signal koji je ostao u redu.
    assert not ctrl.list_events(), "Stop ne smije dopustiti naknadni OPEN iz starog kadra."
    assert ctrl.state.current_status == AccessStatus.NO_PLATE
    assert ctrl.state.current_plate_text is None


def test_old_source_eof_does_not_stop_replacement(audit_controller):
    ctrl, _, _ = audit_controller
    ctrl._on_source_opened(_meta("replacement"))
    ctrl._on_source_eof("audit")
    ctrl._on_capture_stopped("audit")
    assert ctrl.state.source_running is True
    assert ctrl.domain.active_source_epoch == "replacement"


def test_empty_frame_never_returns_old_stable_reading():
    cfg = load_config()
    cons = TemporalConsensus(cfg.consensus)
    clk = FakeClock(monotonic_ns=1_000_000_000)
    for fid in range(1, 6):
        result = cons.update((_obs(fid, clk),), source_epoch="audit",
                             now_monotonic_ns=clk.monotonic_ns(), profile="LATIN_GENERAL",
                             direction="ENTRY")
        clk.advance_ms(120)
    assert result.stable_reading is not None
    empty = cons.update((), source_epoch="audit", now_monotonic_ns=clk.monotonic_ns(),
                        profile="LATIN_GENERAL", direction="ENTRY")
    assert empty.stable_reading is None
    assert empty.status == AccessStatus.NO_PLATE


def test_consensus_frame_bookkeeping_remains_bounded():
    cfg = load_config()
    cons = TemporalConsensus(cfg.consensus)
    clk = FakeClock(monotonic_ns=1_000_000_000)
    for fid in range(1, 301):
        cons.update((_obs(fid, clk),), source_epoch="audit",
                    now_monotonic_ns=clk.monotonic_ns(), profile="LATIN_GENERAL",
                    direction="ENTRY")
        clk.advance_ms(120)
    assert all(len(seen) <= cfg.consensus.max_samples
               for seen in cons._seen_frames_per_track.values())


def test_new_track_id_alone_is_not_evidence_of_disappearance():
    episodes = EpisodeManager(cooldown_ms=5000)
    episodes.record_decision(episode_key="audit:track-1:ENTRY", track_id=1,
                             namespace="LATIN_GENERAL", plate_key="ZG1234AB",
                             direction=Direction.ENTRY, decided_monotonic_ns=0)
    result = episodes.check_rearm(source_epoch="audit", track_id=2,
                                  namespace="LATIN_GENERAL", plate_key="ZG1234AB",
                                  direction=Direction.ENTRY, now_monotonic_ns=6_000_000_000,
                                  barrier_cycle_active=False)
    assert result.allowed_to_decide is False


def test_restart_interrupts_an_open_unconfirmed_command(audit_controller, tmp_path):
    ctrl, clk, sched = audit_controller
    dec = ctrl.manual_override_open("Audit restart probe", plate_key="ZG1234AB")
    sched.advance_ms(800)
    repo = EventAndOutboxRepository(ctrl.domain.database)
    assert repo.get_command_by_id(dec.barrier_command_id).state == "OPEN_ACK"
    ctrl.shutdown()
    restarted = ProlazController(config=load_config(), db_path=tmp_path / "audit.sqlite3",
                                 clock=clk, scheduler=VirtualTimerScheduler(clock=clk),
                                 engine_factory=DeterministicFakeEngine)
    try:
        command = EventAndOutboxRepository(restarted.domain.database).get_command_by_id(
            dec.barrier_command_id)
        assert command.state == "INTERRUPTED"
        assert restarted.barrier.cycles_started == 0
    finally:
        restarted.shutdown()


def test_saving_preferences_preserves_other_override_values(tmp_path):
    path = tmp_path / "user_overrides.toml"
    path.write_text('[vision]\ndetection_threshold = 0.33\n[access]\ndirection = "EXIT"\n')
    save_user_overrides_toml(path, mirror_preview=True, vision_profile="fast",
                             save_evidence_crops=False, save_full_video=False,
                             plate_profile="LATIN_GENERAL")
    cfg = load_config(overrides_path=path)
    assert cfg.vision.detection_threshold == 0.33
    assert cfg.access.direction == "EXIT"


def test_malformed_saved_metrics_are_a_user_error_not_an_exception(qtbot, tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"incomplete": False}))
    (tmp_path / "metrics.json").write_text("{}")
    (tmp_path / "predictions.jsonl").write_text("")
    view = EvaluationView(load_config())
    qtbot.addWidget(view)
    view.load_saved_run(tmp_path)
    assert view._loaded_run_dir is None
    assert view._btn_export_csv.isEnabled() is False


class _RunningEvaluation(QThread):
    def __init__(self):
        super().__init__()
        self.cancelled = threading.Event()

    def request_cancel(self):
        self.cancelled.set()

    def run(self):
        self.cancelled.wait(5)


def test_window_close_cancels_active_evaluation(audit_controller, qtbot, tmp_path):
    ctrl, _, _ = audit_controller
    win = ProlazMainWindow(ctrl, overrides_path=tmp_path / "prefs.toml")
    qtbot.addWidget(win)
    worker = _RunningEvaluation()
    win.evaluation_view._worker = worker
    worker.start()
    qtbot.waitUntil(worker.isRunning)
    try:
        win.show()
        win.close()
        assert worker.cancelled.is_set(), "Zatvaranje mora zatražiti prekid evaluacije."
        qtbot.waitUntil(lambda: not worker.isRunning(), timeout=2000)
    finally:
        worker.request_cancel()
        worker.wait(2000)


def test_demo_seed_matches_gallery_roles(tmp_path):
    result = setup_demo_database(data_dir=tmp_path)
    db = Database(result["database_path"])
    try:
        service = PermissionService(db)
        gallery = json.loads(resource_path("config/demo_plates.json").read_text())["demo"]
        for plate in gallery:
            permission = service.get("HR_DEMO", plate["plate_key"])
            if plate["expected_role"] == "unknown":
                assert permission is None
            else:
                assert permission is not None, f"Nedostaje demo dopuštenje {plate['id']}"
                assert permission.enabled is (plate["expected_role"] != "blocked")
    finally:
        db.close()


def test_gui_export_contains_all_filtered_rows(audit_controller, qtbot, tmp_path, monkeypatch):
    ctrl, _, _ = audit_controller
    win = ProlazMainWindow(ctrl, overrides_path=tmp_path / "prefs.toml")
    qtbot.addWidget(win)
    for i in range(105):
        ctrl.domain.manual_override_open(reason=f"Audit event {i}")
        ctrl.barrier.reset_simulation()
    out = tmp_path / "all_events.json"
    monkeypatch.setattr("prolaz.ui.events_view.QFileDialog.getSaveFileName",
                        lambda *a, **k: (str(out), "JSON"))
    try:
        win.events_view.refresh()
        assert win.events_view._ev_model.rowCount() == 100
        assert win.events_view._ev_next.isEnabled()
        win.events_view._ev_next.click()
        assert win.events_view._ev_model.rowCount() == 5
        assert not win.events_view._ev_next.isEnabled()
        win.events_view._export_events("json")
        assert json.loads(out.read_text())["row_count"] == 105
    finally:
        win.close()


def test_evidence_crop_is_opt_in_and_linked_to_the_decision(qtbot, tmp_path):
    from dataclasses import replace

    cfg = load_config()
    cfg = replace(cfg, storage=replace(cfg.storage, save_evidence_crops=True))
    clk = FakeClock(monotonic_ns=1_000_000_000)
    ctrl = ProlazController(config=cfg, db_path=tmp_path / "crops.sqlite3", clock=clk,
                            scheduler=VirtualTimerScheduler(clock=clk),
                            engine_factory=DeterministicFakeEngine)
    try:
        ctrl.create_permission("ZG1234AB", profile="LATIN_GENERAL")
        ctrl._on_source_opened(_meta("audit"))
        for i in range(1, 6):
            _feed(ctrl, clk, i)
        row = ctrl.domain.database.connection.execute(
            "SELECT evidence_crop_path FROM observations"
        ).fetchone()
        assert row is not None and row["evidence_crop_path"]
        from pathlib import Path

        assert Path(row["evidence_crop_path"]).is_file()
        assert len(ctrl.list_events()) == 1
    finally:
        ctrl.shutdown()


def test_demo_gui_flag_is_explicit(monkeypatch, tmp_path):
    from prolaz.cli import main

    calls = []
    monkeypatch.setattr("prolaz.app.run_gui", lambda **kw: calls.append(kw) or 0)
    assert main(["gui", "--demo", "--data-dir", str(tmp_path)]) == 0
    assert calls == [{"data_dir": tmp_path, "demo_mode": True}]


def test_accessible_checked_navigation_changes_visible_page(audit_controller, qtbot, tmp_path):
    ctrl, _, _ = audit_controller
    win = ProlazMainWindow(ctrl, ui_state_path=tmp_path / 'ui.json')
    qtbot.addWidget(win)
    for index in (1, 4, 2, 0, 3):
        win._nav_buttons[index].setChecked(True)
        assert win.current_section_index() == index
    win.live_view._btn_exit.setChecked(True)
    assert ctrl.state.direction == Direction.EXIT
    win.live_view._btn_entry.setChecked(True)
    assert ctrl.state.direction == Direction.ENTRY
    assert str(ctrl.domain.database.path) in win.settings_view._paths_lbl.text()
    win.close()


@pytest.mark.parametrize('ocr_score,char_scores,expected', [
    (0.98, (0.98,) * 8, AccessStatus.ALLOWED),
    (0.20, (0.98,) * 8, AccessStatus.UNREADABLE),
    (0.98, (0.10,) * 8, AccessStatus.UNREADABLE),
])
def test_static_image_obeys_score_thresholds_but_has_no_live_expiry(
    audit_controller, ocr_score, char_scores, expected
):
    from dataclasses import replace

    ctrl, clk, _ = audit_controller
    meta = replace(_meta('image-audit'), source_type=SourceType.IMAGE)
    ctrl._on_source_opened(meta)
    obs = replace(_obs(1, clk, 'image-audit'), ocr_score=ocr_score, char_scores=char_scores)
    frame = FramePacket('camera:0', 'image-audit', 1, clk.monotonic_ns(), clk.utc_ms(),
                        np.zeros((240, 420, 3), dtype=np.uint8), source_kind='image')
    clk.advance_ms(1500)
    ctrl._on_inference_ready(frame, EngineInferenceResult(frame.identity, (obs,), 1400, 100, 1500))
    assert ctrl.state.current_status == expected
    assert ctrl.state.active_command_id is None
    assert not ctrl.domain.database.connection.execute('SELECT * FROM barrier_commands').fetchall()


def test_camera_recovers_from_transient_read_failure_with_fresh_votes(audit_controller):
    ctrl, clk, _ = audit_controller
    for fid in range(1, 5):
        _feed(ctrl, clk, fid)
    ctrl._on_source_error('Privremena greška čitanja kadra iz kamere.')
    assert not ctrl.state.source_healthy
    frame = FramePacket('camera:0', 'audit', 5, clk.monotonic_ns(), clk.utc_ms(),
                        np.zeros((240, 420, 3), dtype=np.uint8), source_kind='camera')
    ctrl._on_frame_captured(frame)
    assert ctrl.state.source_healthy
    assert ctrl.state.system_error_reason is None
    _feed(ctrl, clk, 5)
    assert not ctrl.list_events(), 'Nakon greške potrebno je ponovno prikupiti glasove.'
    for fid in range(6, 10):
        _feed(ctrl, clk, fid)
    assert ctrl.list_events()[0].decision == 'ALLOWED'


def test_successful_inference_recovers_from_transient_model_failure(audit_controller):
    ctrl, clk, _ = audit_controller
    ctrl._on_engine_error('Greška inferencije: kontrolirana privremena greška')
    assert not ctrl.state.model_healthy
    _feed(ctrl, clk, 1)
    assert ctrl.state.model_healthy
    assert ctrl.state.system_error_reason is None


def test_capture_notifications_are_bounded_while_gui_is_busy(qtbot):
    from prolaz.vision.capture import CaptureWorker
    from prolaz.vision.sources import InMemorySequenceSource

    image = np.zeros((12, 24, 3), dtype=np.uint8)
    worker = CaptureWorker(InMemorySequenceSource([image] * 1000), emit_frame_packets=False)
    notifications = []
    packets = []
    worker.frame_available.connect(lambda: notifications.append(True))
    worker.frame_ready.connect(packets.append)
    worker.start()
    assert worker.wait(3000)  # Deliberately do not process UI events during capture.
    qtbot.waitUntil(lambda: bool(notifications))
    assert len(notifications) == 1
    assert packets == []
    latest = worker.take_latest_frame()
    assert latest.frame_id == 1000
    assert worker.buffer.stats().dropped_frames == 999
    assert worker.take_latest_frame() is None
    worker._publish_frame(latest)
    qtbot.waitUntil(lambda: len(notifications) == 2)
    assert worker.take_latest_frame() is latest


def test_video_preview_scales_to_retina_backing_pixels_without_changing_inference(qtbot):
    from prolaz.ui.live_view import VideoCanvasWidget

    canvas = VideoCanvasWidget()
    qtbot.addWidget(canvas)
    canvas.resize(640, 360)
    canvas.show()
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[:, :640] = (255, 0, 0)
    image[:, 640:] = (0, 0, 255)
    frame = FramePacket('test', 'test', 1, 0, 0, image)
    canvas.set_frame(frame, (), mirror_x=False)
    for width, height in ((640, 360), (1000, 700)):
        canvas.resize(width, height)
        qtbot.wait(10)
        transform = canvas._current_transform()
        dpr = canvas.devicePixelRatioF()
        assert canvas._qimage.width() == round(1280 * transform.scale * dpr)
        assert canvas._qimage.height() == round(720 * transform.scale * dpr)
        assert canvas._qimage.devicePixelRatioF() == dpr
    assert image.shape == (720, 1280, 3)
    assert tuple(image[200, 200]) == (255, 0, 0)
    canvas.set_overlay_settings(mirror_x=True, roi_enabled=False, roi=None)
    assert canvas._qimage.pixelColor(10, 10).red() == 255
    assert tuple(image[200, 200]) == (255, 0, 0)
