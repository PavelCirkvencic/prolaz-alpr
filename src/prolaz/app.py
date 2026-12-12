"""GUI pokretanje aplikacije Prolaz · ALPR laboratorij (APP-005, APP-006)."""

from __future__ import annotations

import hashlib
import logging
import sys
import uuid
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from prolaz.config import load_config
from prolaz.controller import ProlazController
from prolaz.logging_setup import configure_logging
from prolaz.paths import APP_NAME, resource_path, writable_data_dir, writable_log_dir
from prolaz.single_instance import SingleInstanceGuard
from prolaz.ui.main_window import ProlazMainWindow
from prolaz.ui.theme import build_app_stylesheet

logger = logging.getLogger(__name__)


def _server_name_for_data_dir(data_dir: Path) -> str:
    digest = hashlib.sha256(str(data_dir.resolve()).encode("utf-8")).hexdigest()[:12]
    return f"hr.seminar.prolaz.{digest}"


def create_application(argv: list[str] | None = None) -> QApplication:
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("hr.seminar.prolaz")
    app.setStyleSheet(build_app_stylesheet())
    return app


def run_gui(
    argv: list[str] | None = None,
    *,
    data_dir: Path | None = None,
    auto_warmup: bool = True,
    enforce_single_instance: bool = True,
    auto_quit_ms: int | None = None,
    demo_mode: bool = False,
) -> int:
    """Pokreće GUI aplikaciju s prikazom prozora prije warmupa i urednim gašenjem (APP-005)."""
    app = create_application(argv)
    app.setStyleSheet(build_app_stylesheet())

    resolved_data = (data_dir or writable_data_dir()).resolve()
    resolved_data.mkdir(parents=True, exist_ok=True)
    log_dir = (resolved_data / "logs") if data_dir is not None else writable_log_dir()
    configure_logging(run_id=str(uuid.uuid4()), log_dir=log_dir)

    guard: SingleInstanceGuard | None = None
    try:
        if enforce_single_instance:
            guard = SingleInstanceGuard(
                lock_path=resolved_data / ("prolaz_demo.lock" if demo_mode else "prolaz.lock"),
                server_name=_server_name_for_data_dir(resolved_data / "demo" if demo_mode else resolved_data),
                parent=app,
            )
            if not guard.acquire_or_notify():
                logger.info("Druga instanca aplikacije Prolaz je već aktivna; šaljem fokus i izlazim.")
                return 0

        overrides_path = resolved_data / "user_overrides.toml"
        defaults_path = resource_path("config/defaults.toml")
        cfg = load_config(
            defaults_path=defaults_path,
            overrides_path=overrides_path if overrides_path.exists() else None,
        )

        if demo_mode:
            from prolaz.demo import setup_demo_database  # noqa: PLC0415

            setup_demo_database(data_dir=resolved_data)
            cfg = replace(cfg, access=replace(cfg.access, profile="HR_DEMO", namespace="HR_DEMO"))
        db_path = resolved_data / ("prolaz_demo.sqlite3" if demo_mode else "prolaz.sqlite3")
        ui_state_path = resolved_data / ("ui_state_demo.json" if demo_mode else "ui_state.json")
        controller = ProlazController(config=cfg, db_path=db_path)
        window = ProlazMainWindow(
            controller,
            overrides_path=overrides_path,
            ui_state_path=ui_state_path,
        )
        if demo_mode:
            window.setWindowTitle("Prolaz · ALPR laboratorij — DEMO BAZA")
    except Exception as exc:
        logger.exception("Kritična greška pri pokretanju aplikacije Prolaz.")
        if guard is not None:
            guard.release()
        if auto_quit_ms is None:
            QMessageBox.critical(
                None,
                "Prolaz · Greška pokretanja",
                f"Aplikacija se nije mogla pokrenuti:\n\n{exc}\n\nDetalji su zapisani u: {log_dir}",
            )
        return 1

    if guard is not None:
        guard.activation_requested.connect(window.bring_to_front)

    def _on_about_to_quit() -> None:
        controller.shutdown()
        if guard is not None:
            guard.release()

    app.aboutToQuit.connect(_on_about_to_quit)

    # Prikaži prozor ODMAH prije warmupa modela (APP-005)
    window.show()
    window.raise_()
    window.activateWindow()
    if auto_warmup:
        QTimer.singleShot(50, controller.start_engine)
    if auto_quit_ms is None:
        QTimer.singleShot(350, window.maybe_start_first_run_tour)
    if auto_quit_ms is not None:
        QTimer.singleShot(auto_quit_ms, app.quit)

    return app.exec()
