"""Integracijski testovi za prebacivanje jezika sučelja (HR <-> EN) i trajnost odabira."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt

from prolaz.config import load_config
from prolaz.controller import ProlazController
from prolaz.domain.clock import FakeClock
from prolaz.ui.i18n import get_language, load_ui_language, set_language
from prolaz.ui.main_window import ProlazMainWindow
from prolaz.ui.theme import MOTION_SETTINGS
from prolaz.vision.engine import DeterministicFakeEngine


def test_language_toggle_hr_en_persistence_and_spotlight_tour(qtbot, tmp_path: Path) -> None:
    cfg = load_config()
    ui_state_path = tmp_path / "ui_state.json"
    ctrl = ProlazController(
        config=cfg,
        db_path=tmp_path / "i18n.sqlite3",
        clock=FakeClock(),
        engine_factory=lambda: DeterministicFakeEngine(),
    )
    win = ProlazMainWindow(
        ctrl,
        overrides_path=tmp_path / "user_overrides.toml",
        ui_state_path=ui_state_path,
    )
    qtbot.addWidget(win)
    win.resize(1280, 800)
    win.show()
    qtbot.wait(25)

    try:
        # Zadano je hrvatski radi potpune kompatibilnosti
        assert get_language() == "hr"
        assert win.windowTitle() == "Prolaz · ALPR laboratorij"
        assert win._btn_lang.text() == "EN"
        assert win.live_view._btn_start_cam.text() == "Pokreni kameru"

        # Klik na gumb 'EN' u gornjoj traci odmah prevodi cijelo sučelje na engleski
        qtbot.mouseClick(win._btn_lang, Qt.MouseButton.LeftButton)
        assert get_language() == "en"
        assert load_ui_language(ui_state_path) == "en"
        assert win.windowTitle() == "Prolaz · ALPR Lab"
        assert win._btn_lang.text() == "HR"
        assert win._sim_badge.text() == "BARRIER SIMULATION"
        assert win.live_view._btn_start_cam.text() == "Start camera"
        assert win.live_view._btn_entry.text() == "ENTRY"
        assert win.live_view._btn_exit.text() == "EXIT"
        assert win.events_view._title_lbl.text() == "Passages & Visits"
        assert win.evaluation_view._title_lbl.text() == "Evaluation"
        assert win.permissions_view._title_lbl.text() == "Permissions"
        assert win.settings_view._title_lbl.text() == "Settings & Diagnostics"

        # Spotlight vodič koristi engleske tekstove
        MOTION_SETTINGS.reduced_motion = True
        assert win.start_tour() is True
        assert "Step 1 of" in win._tour._popover._progress_lbl.text()
        assert win._tour._popover._title_lbl.text() == "Video source and direction"
        win._tour.finish(completed=False)

        # Ponovni klik na 'HR' vraća cijelo sučelje na hrvatski
        qtbot.mouseClick(win._btn_lang, Qt.MouseButton.LeftButton)
        assert get_language() == "hr"
        assert load_ui_language(ui_state_path) == "hr"
        assert win.windowTitle() == "Prolaz · ALPR laboratorij"
        assert win.live_view._btn_start_cam.text() == "Pokreni kameru"
        assert win.events_view._title_lbl.text() == "Prolasci i boravci"
    finally:
        MOTION_SETTINGS.reduced_motion = False
        set_language("hr")
        win.close()
        ctrl.shutdown()
