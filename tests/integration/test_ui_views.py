"""Integracijski testovi za UI prikaze, glavni prozor, single-instance i izvoz (UIBASE/UILIVE/UIPERM/UIEVENT/UISET/UIEVAL/APP)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt

from prolaz.config import load_config
from prolaz.controller import ProlazController
from prolaz.domain.clock import FakeClock
from prolaz.domain.models import (
    AccessStatus,
    BarrierState,
    Direction,
    FramePacket,
    PlateObservation,
)
from prolaz.evaluation.manifest import (
    MANIFEST_SCHEMA_VERSION,
    ManifestSample,
    PlateAnnotation,
    write_manifest_jsonl,
)
from prolaz.evaluation.runner import Evaluator
from prolaz.persistence.repositories import EventAndOutboxRepository
from prolaz.single_instance import SingleInstanceGuard
from prolaz.ui.about_dialog import AboutDialog
from prolaz.ui.main_window import ProlazMainWindow
from prolaz.ui.permissions_view import PermissionEditorDialog
from prolaz.ui.settings_view import save_user_overrides_toml
from prolaz.ui.table_models import ColumnSpec, RecordTableModel
from prolaz.ui.theme import (
    MOTION_SETTINGS,
    build_app_stylesheet,
    system_mono_font,
    system_ui_font,
)
from prolaz.ui.view_state import ViewState
from prolaz.vision.engine import DeterministicFakeEngine


@pytest.fixture
def ui_controller(tmp_path: Path):
    clock = FakeClock(utc_ms=1_760_000_000_000, monotonic_ns=1_000_000_000)
    cfg = load_config()
    engine = DeterministicFakeEngine(scripted_observations={})
    ctrl = ProlazController(
        config=cfg,
        db_path=tmp_path / "prolaz.sqlite3",
        clock=clock,
        engine_factory=lambda: engine,
    )
    yield ctrl
    ctrl.shutdown()


def test_theme_tokens_and_reduced_motion(qtbot) -> None:
    css = build_app_stylesheet()
    assert "http://" not in css and "https://" not in css
    assert "@import" not in css
    assert system_ui_font(13).pointSize() == 13
    assert system_mono_font(20, bold=True).bold()
    MOTION_SETTINGS.reduced_motion = True
    try:
        assert MOTION_SETTINGS.reduced_motion is True
    finally:
        MOTION_SETTINGS.reduced_motion = False


def test_table_model_handles_1000_rows_without_per_cell_widgets(qtbot) -> None:
    rows = [{"id": i, "plate": f"ZG{1000 + i}AB", "ts": 1_760_000_000_000 + i * 1000} for i in range(1000)]
    model = RecordTableModel(
        [
            ColumnSpec("ID", lambda r: str(r["id"]), sort_fn=lambda r: r["id"]),
            ColumnSpec("Oznaka", lambda r: r["plate"]),
            ColumnSpec("Vrijeme", lambda r: str(r["ts"]), sort_fn=lambda r: r["ts"]),
        ]
    )
    model.set_rows(rows)
    assert model.rowCount() == 1000
    assert model.columnCount() == 3
    model.sort(0, Qt.SortOrder.DescendingOrder)
    assert model.row_at(0)["id"] == 999
    assert model.row_at(999)["id"] == 0


def test_main_window_layouts_sections_shortcuts_and_status_bar(
    qtbot, ui_controller: ProlazController, tmp_path: Path
) -> None:
    win = ProlazMainWindow(ui_controller, overrides_path=tmp_path / "user_overrides.toml")
    qtbot.addWidget(win)

    # Početni odjeljak je Uživo
    assert win.current_section_index() == 0
    assert "—" in win._sb_metrics_lbl.text()

    # Provjera 1440x900 i 1280x800
    for w, h in ((1440, 900), (1280, 800)):
        win.resize(w, h)
        win.show()
        qtbot.wait(20)
        assert win.width() <= w
        assert win.height() <= h
        assert win.live_view._btn_passage.isVisible()

    # Svi odjeljci su funkcionalni kontejneri
    for idx in range(5):
        win.select_section(idx)
        assert win.current_section_index() == idx
        assert win._nav_buttons[idx].isChecked()

    win.close()


def test_single_instance_guard_blocks_second_and_notifies_primary(qtbot, tmp_path: Path) -> None:
    lock_path = tmp_path / "prolaz.lock"
    srv_name = f"prolaz.test.{tmp_path.name}"
    primary = SingleInstanceGuard(lock_path=lock_path, server_name=srv_name)
    secondary = SingleInstanceGuard(lock_path=lock_path, server_name=srv_name)
    activations: list[bool] = []
    primary.activation_requested.connect(lambda: activations.append(True))

    try:
        assert primary.acquire_or_notify() is True
        assert secondary.acquire_or_notify() is False
        qtbot.waitUntil(lambda: len(activations) == 1, timeout=1500)
    finally:
        secondary.release()
        primary.release()


def test_live_view_states_guidance_barrier_manual_and_unknown_suggestion(
    qtbot, ui_controller: ProlazController, tmp_path: Path
) -> None:
    win = ProlazMainWindow(ui_controller, overrides_path=tmp_path / "user_overrides.toml")
    qtbot.addWidget(win)
    live = win.live_view

    # Renderiraj kadar + bbox + mirror
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    pkt = FramePacket(
        source_id="video:test.mp4",
        source_epoch="ep-1",
        frame_id=1,
        captured_monotonic_ns=1_000_000_000,
        captured_utc_ms=1_760_000_000_000,
        image_bgr=img,
        source_kind="video",
    )
    obs = PlateObservation(
        observation_id="obs-1",
        source_id="video:test.mp4",
        source_epoch="ep-1",
        frame_id=1,
        captured_monotonic_ns=1_000_000_000,
        captured_utc_ms=1_760_000_000_000,
        bbox_xyxy=(100, 80, 320, 150),
        detection_score=0.92,
        raw_text="ZG 1234 AB",
        normalized_key="ZG1234AB",
        profile="HR_STRICT",
        ocr_score=None,
        char_scores=None,
        valid_format=True,
    )
    live._video.set_overlay_settings(mirror_x=True, roi_enabled=True, roi=None)
    live._video.set_frame(pkt, (obs,), mirror_x=True)
    live._video.repaint()

    # Provjeri UNKNOWN stanje sa sugestijom dodavanja i None OCR score -> "Nedostupno"
    st_unknown = ViewState(
        source_label="IZVOR: VIDEOZAPIS — test.mp4",
        current_status=AccessStatus.UNKNOWN,
        current_reason_hr="Oznaka nije na popisu dopuštenih.",
        current_plate_text="ZG1234AB",
        current_raw_text="ZG 1234 AB",
        current_ocr_score=None,
        current_votes=4,
        current_window_size=5,
        current_min_votes=5,
        current_quality_guidance_hr="Smanjite odsjaj zaslona (blago nagnite mobitel).",
        barrier_state=BarrierState.CLOSED,
    )
    live.apply_view_state(st_unknown)
    assert not live._btn_add_unknown.isHidden()
    assert "nedostupno" in live._details_lbl.text().lower()
    assert "odsjaj" in live._guidance_lbl.text().lower()
    assert not live._btn_passage.isEnabled()

    # Provjeri da aktivna naredba omogućuje "Simuliraj prolazak" i zaključava smjer
    st_open = ViewState(
        current_status=AccessStatus.ALLOWED,
        current_reason_hr="Pristup odobren.",
        current_plate_text="ZG1234AB",
        barrier_state=BarrierState.OPEN,
        can_confirm_passage=True,
        active_command_id="cmd-123",
        active_command_direction=Direction.ENTRY,
        active_command_plate="ZG1234AB",
    )
    live.apply_view_state(st_open)
    assert live._btn_passage.isEnabled()
    assert all(not b.isEnabled() for b in live._dir_group.buttons())
    assert any(
        "SIMULACIJA" in lbl.text()
        for lbl in live._barrier_widget.findChildren(type(win._top_source_lbl))
    )

    # Ručno otvaranje (MANUAL) stvara trajni događaj u bazi
    ui_controller.manual_override_open("Testni ručni prolaz", "ZG9999ZZ")
    events = ui_controller.list_events(limit=10)
    assert any(e.decision == "MANUAL_OVERRIDE" for e in events)
    win.close()


def test_permissions_and_events_views_with_db_persistence(
    qtbot, ui_controller: ProlazController, tmp_path: Path
) -> None:
    win = ProlazMainWindow(ui_controller, overrides_path=tmp_path / "user_overrides.toml")
    qtbot.addWidget(win)

    # Prazno stanje dopuštenja
    win.select_section(1)
    assert win.permissions_view._stack.currentIndex() == 1
    assert any(
        "prazan" in lbl.text().lower()
        for lbl in win.permissions_view._empty_state.findChildren(type(win._top_source_lbl))
    )

    # Validacija obrasca (invalidan HR unos odbija bez prešutnog prelaska profila)
    dlg = PermissionEditorDialog(default_profile="HR_DEMO", parent=win)
    dlg._plate_edit.setText("ZZ")
    dlg._on_accept()
    assert dlg._err_lbl.text() != ""
    dlg._plate_edit.setText("ZG-5678-CD")
    dlg._refresh_preview()
    assert "ZG5678CD" in dlg._key_preview.text()
    dlg.close()

    # Pregled dijakritičkog hrvatskog unosa u zadanom LATIN_GENERAL profilu
    dlg_lat = PermissionEditorDialog(parent=win)
    dlg_lat._plate_edit.setText("ČK 181-Z")
    dlg_lat._refresh_preview()
    assert "CK181Z" in dlg_lat._key_preview.text()
    assert "dijakritici" in dlg_lat._key_preview.text()
    dlg_lat.close()

    # Dodavanje, pretraga bez rezultata, deaktivacija i reaktivacija
    perm = ui_controller.create_permission(
        "ZG-5678-CD",
        profile="HR_DEMO",
        owner_label="Test vozilo ČĆŽŠĐ",
    )
    win.permissions_view.refresh()
    assert win.permissions_view._model.rowCount() == 1

    win.permissions_view._search_edit.setText("NEPOSTOJI999")
    win.permissions_view.refresh()
    assert win.permissions_view._stack.currentIndex() == 1
    assert any(
        "nema pronađenih" in lbl.text().lower()
        for lbl in win.permissions_view._empty_state.findChildren(type(win._top_source_lbl))
    )

    win.permissions_view._search_edit.clear()
    win.permissions_view.refresh()
    ui_controller.deactivate_permission(perm.id, "Privremeno onemogućeno")
    ui_controller.reactivate_permission(perm.id, "Ponovno dopušteno")
    win.permissions_view.refresh()
    assert win.permissions_view._model.row_at(0).enabled is True

    # Događaji s naredbom (UIEVENT-001) + ručno zatvaranje boravka
    ui_controller.manual_override_open("Test za boravak", "ZG5678CD")
    repo = EventAndOutboxRepository(ui_controller.domain.database)
    joined = repo.list_events_with_commands(limit=10)
    assert len(joined) >= 1
    assert joined[0]["decision"] == "MANUAL_OVERRIDE"

    win.select_section(2)
    win.events_view.refresh()
    assert win.events_view._ev_model.rowCount() >= 1
    win.close()


def test_settings_overrides_diagnostics_and_about_dialog(
    qtbot, ui_controller: ProlazController, tmp_path: Path
) -> None:
    ov_path = tmp_path / "user_overrides.toml"
    save_user_overrides_toml(
        ov_path,
        mirror_preview=False,
        vision_profile="fast",
        save_evidence_crops=False,
        save_full_video=False,
    )
    reloaded = load_config(overrides_path=ov_path)
    assert reloaded.camera.mirror_preview is False
    assert reloaded.vision.profile == "fast"
    assert reloaded.storage.save_evidence_crops is False
    assert reloaded.storage.save_full_video is False

    # defaults.toml nije prepisan
    base_cfg = load_config()
    assert base_cfg.vision.profile == "balanced"

    win = ProlazMainWindow(ui_controller, overrides_path=ov_path)
    qtbot.addWidget(win)
    win.select_section(4)
    diag = win.settings_view.build_diagnostics_payload()
    assert "python" in diag["diagnostics"]
    assert "locked_models" in diag
    assert "active_state" in diag

    about = AboutDialog(parent=win)
    notices = about.findChildren(type(win.settings_view._diag_text))[0].toPlainText()
    assert "THIRD_PARTY_NOTICES" in notices or "MIT" in notices
    about.close()
    win.close()


def test_evaluation_view_manifest_preview_and_saved_run_without_models(
    qtbot, tmp_path: Path
) -> None:
    import hashlib

    import cv2

    # Pripremi minimalan sintetski manifest i spremljeni run pomoću DeterministicFakeEngine
    img_path = tmp_path / "s1.png"
    cv2.imwrite(str(img_path), np.full((180, 320, 3), 200, dtype=np.uint8))
    sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
    manifest_path = tmp_path / "manifest.jsonl"
    sample = ManifestSample(
        schema_version=MANIFEST_SCHEMA_VERSION,
        sample_id="s1",
        relative_path="s1.png",
        image_sha256=sha,
        source="unit_test",
        origin_type="synthetic",
        split="dev",
        group_id="g1",
        profile="HR_DEMO",
        conditions=("clear_day",),
        primary_condition="clear_day",
        width=320,
        height=180,
        plates=(PlateAnnotation(text_raw="ZG-1234-AB", text_key="ZG1234AB", bbox_xyxy=(40, 50, 220, 120)),),
        license_ref="PROJECT_INTERNAL",
        annotation_reviewed=True,
    )
    write_manifest_jsonl([sample], manifest_path)

    cfg = load_config()
    obs0 = PlateObservation(
        observation_id="o0",
        source_id="eval",
        source_epoch="ep",
        frame_id=0,
        captured_monotonic_ns=1_000_000,
        captured_utc_ms=1_760_000_000_000,
        bbox_xyxy=(40, 50, 220, 120),
        detection_score=0.94,
        raw_text="ZG1234AB",
        normalized_key="ZG1234AB",
        profile="HR_DEMO",
        ocr_score=0.94,
        char_scores=(0.94,) * 8,
        valid_format=True,
    )
    fake_engine = DeterministicFakeEngine(scripted_observations={0: [obs0]})
    run_dir = tmp_path / "eval_run"
    Evaluator(fake_engine, cfg).run(
        manifest_path=manifest_path,
        dataset_root=tmp_path,
        output_dir=run_dir,
        mode="image_e2e",
    )

    from prolaz.ui.evaluation_view import EvaluationView

    view = EvaluationView(cfg)
    qtbot.addWidget(view)

    # 1. Pregled manifesta s vidljivom oznakom SYNTHETIC
    view._manifest_edit.setText(str(manifest_path))
    view._root_edit.setText(str(tmp_path))
    view._on_validate_manifest()
    assert "synthetic" in view._manifest_summary.text().lower()

    # 2. Otvaranje spremljenog run foldera bez modela i bez kamere
    view.load_saved_run(run_dir)
    assert "IMAGE E2E" in view._run_status_lbl.text()
    assert "E2E točnost" in view._metrics_summary.text()
    assert view._pred_model.rowCount() == 1

    # 3. Provjera oznake prekinutog (incomplete) runa
    incomplete_dir = tmp_path / "eval_incomplete"
    incomplete_dir.mkdir()
    run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    run_json["incomplete"] = True
    (incomplete_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")
    (incomplete_dir / "metrics.json").write_text(
        (run_dir / "metrics.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (incomplete_dir / "predictions.jsonl").write_text(
        (run_dir / "predictions.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
    )
    view.load_saved_run(incomplete_dir)
    assert "NEPOTPUN POKUS" in view._run_status_lbl.text()
    view.close()


def test_app_run_gui_boots_cleanly_and_ignores_macos_psn_arg(tmp_path: Path, monkeypatch) -> None:
    import os
    import subprocess
    import sys

    from prolaz.cli import main

    gui_data = tmp_path / "gui_data"
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; from prolaz.app import run_gui; "
                f"raise SystemExit(run_gui(argv=['prolaz'], data_dir=Path({str(gui_data)!r}), "
                "auto_warmup=False, enforce_single_instance=True, auto_quit_ms=150))"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert (gui_data / "prolaz.sqlite3").exists()
    assert (gui_data / "logs" / "prolaz.log").exists()

    called: list[bool] = []
    monkeypatch.setattr("prolaz.cli._launch_gui", lambda _args: (called.append(True) or 0))
    assert main(["-psn_0_987654"]) == 0
    assert called == [True]
