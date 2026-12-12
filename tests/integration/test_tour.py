"""Integracijski testovi za interaktivni Spotlight Product Tour vodič."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt

from prolaz.config import load_config
from prolaz.controller import ProlazController
from prolaz.domain.clock import FakeClock
from prolaz.ui.main_window import ProlazMainWindow
from prolaz.ui.theme import MOTION_SETTINGS
from prolaz.ui.tour_steps import (
    DEFAULT_TOUR_STEPS,
    EVALUATION_TOUR_STEPS,
    EVENTS_TOUR_STEPS,
    TOUR_ID_EVALUATION,
    TOUR_ID_EVENTS,
    is_tour_completed,
    mark_tour_completed,
)
from prolaz.vision.engine import DeterministicFakeEngine


def test_spotlight_tour_all_steps_viewport_clamping_and_persistence(qtbot, tmp_path: Path) -> None:
    cfg = load_config()
    ctrl = ProlazController(
        config=cfg,
        db_path=tmp_path / "tour.sqlite3",
        clock=FakeClock(),
        engine_factory=lambda: DeterministicFakeEngine(),
    )
    ui_state_path = tmp_path / "ui_state.json"
    win = ProlazMainWindow(
        ctrl,
        overrides_path=tmp_path / "user_overrides.toml",
        ui_state_path=ui_state_path,
    )
    qtbot.addWidget(win)
    win.resize(1280, 800)
    win.show()
    qtbot.wait(30)

    # Prvo pokretanje automatski otvara vodič
    assert not is_tour_completed(ui_state_path)
    assert win.maybe_start_first_run_tour() is True
    assert win._tour.is_active
    assert win._tour.total_steps == len(DEFAULT_TOUR_STEPS)

    # Prođi kroz sve korake i provjeri da je oblačić UVIJEK unutar viewporta
    MOTION_SETTINGS.reduced_motion = True
    try:
        for expected_idx in range(len(DEFAULT_TOUR_STEPS)):
            assert win._tour.current_step_index == expected_idx
            pop = win._tour.popover_geometry
            assert pop.left() >= 0
            assert pop.top() >= 0
            assert pop.right() <= win.width()
            assert pop.bottom() <= win.height()
            assert not win._tour.spotlight_rect.isEmpty()
            qtbot.keyClick(win._tour, Qt.Key.Key_Right)
            qtbot.wait(15)
    finally:
        MOTION_SETTINGS.reduced_motion = False

    # Nakon zadnjeg koraka vodič je zatvoren, korisnik vraćen na Uživo i stanje je spremljeno
    assert not win._tour.is_active
    assert is_tour_completed(ui_state_path)
    assert win.current_section_index() == 0

    # Ponovno prvo pokretanje ne otvara vodič automatski
    assert win.maybe_start_first_run_tour() is False

    # Gumb '? Vodič' u zaglavlju i u Postavkama ponovno pokreće vodič, a Esc ga uredno zatvara
    qtbot.mouseClick(win._btn_tour, Qt.MouseButton.LeftButton)
    assert win._tour.is_active
    qtbot.keyClick(win._tour, Qt.Key.Key_Right)
    assert win._tour.current_step_index == 1
    qtbot.keyClick(win._tour, Qt.Key.Key_Left)
    assert win._tour.current_step_index == 0
    qtbot.keyClick(win._tour, Qt.Key.Key_Escape)
    assert not win._tour.is_active

    win.select_section(4)
    qtbot.mouseClick(win.settings_view._btn_replay_tour, Qt.MouseButton.LeftButton)
    assert win._tour.is_active
    win._tour.finish(completed=False)

    # Glavni vodič ne smije preuranjeno označiti kontekstne vodiče (Prolasci / Evaluacija) kao dovršene
    assert not is_tour_completed(ui_state_path, TOUR_ID_EVENTS)
    assert not is_tour_completed(ui_state_path, TOUR_ID_EVALUATION)

    win.close()
    ctrl.shutdown()


def test_contextual_first_visit_tours_for_events_and_evaluation(qtbot, tmp_path: Path) -> None:
    cfg = load_config()
    ctrl = ProlazController(
        config=cfg,
        db_path=tmp_path / "tour_ctx.sqlite3",
        clock=FakeClock(),
        engine_factory=lambda: DeterministicFakeEngine(),
    )
    ui_state_path = tmp_path / "ui_state.json"
    # Glavni uvodni vodič već je dovršen; korisnik prvi put klikne na Prolaske pa na Evaluaciju
    mark_tour_completed(ui_state_path, True)

    win = ProlazMainWindow(
        ctrl,
        overrides_path=tmp_path / "user_overrides.toml",
        ui_state_path=ui_state_path,
    )
    qtbot.addWidget(win)
    win.resize(1280, 800)
    win.show()
    qtbot.wait(30)

    MOTION_SETTINGS.reduced_motion = True
    try:
        # 1. Prvi klik na Prolaske automatski pokreće 4-koračni Spotlight vodič za Prolaske
        qtbot.mouseClick(win._nav_buttons[2], Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: win._tour.is_active, timeout=1500)
        assert win._tour.active_tour_id == TOUR_ID_EVENTS
        assert win._tour.total_steps == len(EVENTS_TOUR_STEPS)

        for idx in range(len(EVENTS_TOUR_STEPS)):
            assert win._tour.current_step_index == idx
            if idx == len(EVENTS_TOUR_STEPS) - 1:
                # Zadnji korak automatski prebacuje na karticu Boravci (index 1)
                assert win.events_view.current_subtab_index() == 1
            pop = win._tour.popover_geometry
            assert pop.left() >= 0 and pop.top() >= 0
            assert pop.right() <= win.width() and pop.bottom() <= win.height()
            assert not win._tour.spotlight_rect.isEmpty()
            qtbot.keyClick(win._tour, Qt.Key.Key_Right)
            qtbot.wait(15)

        assert not win._tour.is_active
        assert win.current_section_index() == 2  # Ostaje na Prolascima
        assert win.events_view.current_subtab_index() == 0
        assert is_tour_completed(ui_state_path, TOUR_ID_EVENTS)

        # Drugi klik na Prolaske NE pokreće vodič ponovno
        qtbot.mouseClick(win._nav_buttons[0], Qt.MouseButton.LeftButton)
        qtbot.mouseClick(win._nav_buttons[2], Qt.MouseButton.LeftButton)
        qtbot.wait(140)
        assert not win._tour.is_active

        # Gumb '? Vodič' dok smo na Prolascima ponovno pokreće baš vodič za Prolaske
        qtbot.mouseClick(win._btn_tour, Qt.MouseButton.LeftButton)
        assert win._tour.is_active and win._tour.active_tour_id == TOUR_ID_EVENTS
        qtbot.keyClick(win._tour, Qt.Key.Key_Escape)
        assert not win._tour.is_active

        # 2. Prvi klik na Evaluaciju automatski pokreće 4-koračni Spotlight vodič za Evaluaciju
        qtbot.mouseClick(win._nav_buttons[3], Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: win._tour.is_active, timeout=1500)
        assert win._tour.active_tour_id == TOUR_ID_EVALUATION
        assert win._tour.total_steps == len(EVALUATION_TOUR_STEPS)

        for idx in range(len(EVALUATION_TOUR_STEPS)):
            assert win._tour.current_step_index == idx
            pop = win._tour.popover_geometry
            assert pop.left() >= 0 and pop.top() >= 0
            assert pop.right() <= win.width() and pop.bottom() <= win.height()
            assert not win._tour.spotlight_rect.isEmpty()
            qtbot.keyClick(win._tour, Qt.Key.Key_Right)
            qtbot.wait(15)

        assert not win._tour.is_active
        assert win.current_section_index() == 3  # Ostaje na Evaluaciji
        assert is_tour_completed(ui_state_path, TOUR_ID_EVALUATION)

        # Drugi klik na Evaluaciju NE pokreće vodič ponovno
        qtbot.mouseClick(win._nav_buttons[0], Qt.MouseButton.LeftButton)
        qtbot.mouseClick(win._nav_buttons[3], Qt.MouseButton.LeftButton)
        qtbot.wait(140)
        assert not win._tour.is_active

        # Gumb '? Vodič' dok smo na Evaluaciji ponovno pokreće baš vodič za Evaluaciju
        qtbot.mouseClick(win._btn_tour, Qt.MouseButton.LeftButton)
        assert win._tour.is_active and win._tour.active_tour_id == TOUR_ID_EVALUATION
        qtbot.keyClick(win._tour, Qt.Key.Key_Escape)
        assert not win._tour.is_active
    finally:
        MOTION_SETTINGS.reduced_motion = False

    win.close()
    ctrl.shutdown()
