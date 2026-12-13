"""Glavni prozor aplikacije Prolaz · ALPR laboratorij (UIBASE-002, UIBASE-003, UIBASE-006, UILIVE-013)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from prolaz.controller import ProlazController
from prolaz.paths import writable_data_dir
from prolaz.ui.evaluation_view import EvaluationView
from prolaz.ui.events_view import EventsAndVisitsView
from prolaz.ui.i18n import (
    get_language,
    load_ui_language,
    save_ui_language,
    set_language,
    t,
    translate_runtime_message,
)
from prolaz.ui.live_view import LiveView
from prolaz.ui.permissions_view import PermissionsView
from prolaz.ui.settings_view import SettingsAndDiagnosticsView
from prolaz.ui.theme import COLOR_BORDER, COLOR_SURFACE, COLOR_TEXT_SECONDARY
from prolaz.ui.tour import SpotlightTourOverlay
from prolaz.ui.tour_steps import (
    SECTION_CONTEXTUAL_TOURS,
    TOUR_ID_MAIN,
    get_tour_steps,
    is_tour_completed,
    mark_tour_completed,
)
from prolaz.ui.view_state import ViewState

NAV_SECTIONS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "live",
        "●  Uživo",
        "●  Live",
        "Prikaz uživo, očitanje i simulirana rampa (Ctrl+1)",
        "Live camera feed, plate reading, and simulated barrier (Ctrl+1)",
    ),
    (
        "permissions",
        "☰  Dopuštenja",
        "☰  Permissions",
        "Popis dopuštenih registarskih oznaka (Ctrl+2)",
        "Authorized license plates allowlist (Ctrl+2)",
    ),
    (
        "events",
        "⏱  Prolasci",
        "⏱  Passages",
        "Dnevnik događaja, boravci i izvoz (Ctrl+3)",
        "Decision audit log, visits, and export (Ctrl+3)",
    ),
    (
        "evaluation",
        "◔  Evaluacija",
        "◔  Evaluation",
        "Offline evaluacija, metrike i pogreške (Ctrl+4)",
        "Offline evaluation, metrics, and error inspector (Ctrl+4)",
    ),
    (
        "settings",
        "⚙  Postavke",
        "⚙  Settings",
        "Kamera, modeli, pohrana i dijagnostika (Ctrl+5)",
        "Camera, models, storage, and diagnostics (Ctrl+5)",
    ),
)


class ProlazMainWindow(QMainWindow):
    """Glavni prilagodljivi prozor s lijevom navigacijom, pet odjeljaka i stvarnim status barom."""

    def __init__(
        self,
        controller: ProlazController,
        *,
        overrides_path: Path | None = None,
        ui_state_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._shutdown_done = False
        self._close_retry_timer = QTimer(self)
        self._close_retry_timer.setSingleShot(True)
        self._close_retry_timer.timeout.connect(self.close)
        self._ui_state_path = ui_state_path or (
            overrides_path.parent / "ui_state.json"
            if overrides_path is not None
            else writable_data_dir() / "ui_state.json"
        )
        set_language(load_ui_language(self._ui_state_path))

        self.setWindowTitle(t("Prolaz · ALPR laboratorij", "Prolaz · ALPR Lab"))
        self.resize(1440, 900)
        self.setMinimumSize(1160, 720)

        central = QWidget(self)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Gornja traka (TopBar)
        top_bar = QFrame(self)
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(52)
        top_lay = QHBoxLayout(top_bar)
        top_lay.setContentsMargins(16, 6, 16, 6)
        top_lay.setSpacing(12)

        self._brand_lbl = QLabel(t("Prolaz · ALPR laboratorij", "Prolaz · ALPR Lab"), top_bar)
        self._brand_lbl.setStyleSheet("font-size: 16px; font-weight: 700; background: transparent;")
        top_lay.addWidget(self._brand_lbl)

        self._top_source_lbl = QLabel(t("IZVOR: NIJE POKRENUTO", "SOURCE: NOT STARTED"), top_bar)
        self._top_source_lbl.setStyleSheet(
            f"color: {COLOR_TEXT_SECONDARY}; font-size: 12px; font-weight: 600; "
            f"background: {COLOR_SURFACE}; border: 1px solid {COLOR_BORDER}; "
            f"border-radius: 6px; padding: 3px 8px;"
        )
        top_lay.addWidget(self._top_source_lbl)

        top_lay.addStretch(1)

        self._top_engine_lbl = QLabel(t("Model: pokretanje…", "Model: starting…"), top_bar)
        self._top_engine_lbl.setObjectName("MutedLabel")
        top_lay.addWidget(self._top_engine_lbl)

        self._btn_lang = QPushButton("EN" if get_language() == "hr" else "HR", top_bar)
        self._btn_lang.setProperty("tour_id", "topbar-lang-button")
        self._btn_lang.setToolTip(t("Prebaci sučelje na engleski (English)", "Switch interface to Croatian (Hrvatski)"))
        self._btn_lang.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._btn_lang.setMinimumWidth(46)
        self._btn_lang.clicked.connect(self.toggle_language)
        top_lay.addWidget(self._btn_lang)

        self._btn_tour = QPushButton(t("?  Vodič", "?  Guide"), top_bar)
        self._btn_tour.setProperty("tour_id", "topbar-tour-button")
        self._btn_tour.setToolTip(
            t(
                "Pokreni interaktivni vodič za trenutačni zaslon ili cijelu aplikaciju",
                "Start the interactive walkthrough for the current screen or app",
            )
        )
        self._btn_tour.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._btn_tour.clicked.connect(self.start_current_context_tour)
        top_lay.addWidget(self._btn_tour)

        self._sim_badge = QLabel(t("SIMULACIJA RAMPE", "BARRIER SIMULATION"), top_bar)
        self._sim_badge.setObjectName("SimBadge")
        self._sim_badge.setToolTip(
            t(
                "Rampa je softverska simulacija. Aplikacija ne upravlja fizičkim vratima ni barijerom.",
                "The barrier is software-simulated. This app does not control physical gate hardware.",
            )
        )
        top_lay.addWidget(self._sim_badge)
        outer.addWidget(top_bar)

        # Tijelo: lijeva navigacijska traka + centralni stacked prikaz
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        nav_rail = QFrame(self)
        nav_rail.setObjectName("NavRail")
        nav_rail.setFixedWidth(186)
        nav_lay = QVBoxLayout(nav_rail)
        nav_lay.setContentsMargins(10, 12, 10, 12)
        nav_lay.setSpacing(6)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._nav_buttons: list[QPushButton] = []

        for idx, (key, label_hr, label_en, tip_hr, tip_en) in enumerate(NAV_SECTIONS):
            btn = QPushButton(t(label_hr, label_en), nav_rail)
            btn.setObjectName("NavButton")
            btn.setProperty("tour_id", f"nav-{key}")
            btn.setCheckable(True)
            tip = t(tip_hr, tip_en)
            btn.setToolTip(
                tip.replace(f"Ctrl+{idx + 1}", QKeySequence(f"Ctrl+{idx + 1}").toString(QKeySequence.SequenceFormat.NativeText))
            )
            btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self._nav_group.addButton(btn, idx)
            nav_lay.addWidget(btn)
            self._nav_buttons.append(btn)

        nav_lay.addStretch(1)

        shortcut_hint = QKeySequence("Ctrl+1").toString(QKeySequence.SequenceFormat.NativeText)
        self._nav_hint_lbl = QLabel(
            t(f"Prečaci: {shortcut_hint} … 5\nTab za kretanje", f"Shortcuts: {shortcut_hint} … 5\nTab to navigate"),
            nav_rail,
        )
        self._nav_hint_lbl.setObjectName("MutedLabel")
        self._nav_hint_lbl.setWordWrap(True)
        nav_lay.addWidget(self._nav_hint_lbl)
        body.addWidget(nav_rail)

        # Pet stvarnih odjeljaka (UIBASE-003)
        self._stack = QStackedWidget(self)
        self.live_view = LiveView(controller, parent=self)
        self.permissions_view = PermissionsView(controller, parent=self)
        self.events_view = EventsAndVisitsView(controller, parent=self)
        self.evaluation_view = EvaluationView(controller.config, parent=self)
        self.settings_view = SettingsAndDiagnosticsView(
            controller,
            overrides_path=overrides_path,
            parent=self,
        )

        self._stack.addWidget(self.live_view)
        self._stack.addWidget(self.permissions_view)
        self._stack.addWidget(self.events_view)
        self._stack.addWidget(self.evaluation_view)
        self._stack.addWidget(self.settings_view)
        body.addWidget(self._stack, stretch=1)
        outer.addLayout(body, stretch=1)
        self.setCentralWidget(central)

        # Status bar sa stvarnim telemetrijskim brojkama (UILIVE-013)
        sb = QStatusBar(self)
        self.setStatusBar(sb)
        self._sb_metrics_lbl = QLabel(
            "Prikaz: — FPS  |  Obrada: — FPS  |  Preskočeno: 0  |  Profil: —",
            self,
        )
        self._sb_metrics_lbl.setStyleSheet("padding: 0 6px; font-size: 12px;")
        sb.addWidget(self._sb_metrics_lbl, stretch=1)

        self._btn_tech_details = QPushButton("Tehnički detalji", self)
        self._btn_tech_details.setFlat(True)
        self._btn_tech_details.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._btn_tech_details.clicked.connect(lambda: self.select_section(4))
        sb.addPermanentWidget(self._btn_tech_details)

        # Povezivanje navigacije i tipkovničkih prečaca (UIBASE-006)
        self._nav_group.idToggled.connect(
            lambda index, checked: self.select_section(index) if checked else None
        )
        self._shortcuts: list[QShortcut] = []
        for idx in range(len(NAV_SECTIONS)):
            sc = QShortcut(QKeySequence(f"Ctrl+{idx + 1}"), self)
            sc.activated.connect(lambda i=idx: self.select_section(i))
            self._shortcuts.append(sc)

        for i in range(len(self._nav_buttons) - 1):
            self.setTabOrder(self._nav_buttons[i], self._nav_buttons[i + 1])

        # Povezivanje signala između odjeljaka i kontrolera
        self.live_view.request_add_permission.connect(self._on_add_permission_from_live)
        self.settings_view.replay_tour_requested.connect(lambda: self.start_tour(tour_id=TOUR_ID_MAIN))
        for view in (
            self.live_view,
            self.permissions_view,
            self.events_view,
            self.evaluation_view,
            self.settings_view,
        ):
            view.status_notice.connect(self._show_status_notice)

        controller.view_state_changed.connect(self._on_view_state_changed)
        controller.toast_message.connect(self._show_status_notice)

        # Interaktivni Spotlight Product Tour overlay (glavni + kontekstni vodiči za Prolaske i Evaluaciju)
        self._pending_section_tour_timer = QTimer(self)
        self._pending_section_tour_timer.setSingleShot(True)
        self._pending_section_tour_index: int | None = None
        self._pending_section_tour_timer.timeout.connect(self._on_pending_section_tour_timeout)

        self._tour = SpotlightTourOverlay(
            self,
            section_switcher=lambda idx: self.select_section(idx, trigger_contextual_tour=False),
            sub_tab_switcher=self._switch_sub_tab,
        )
        self._tour.tour_finished.connect(self._on_tour_finished)

        # Početni odjeljak je Uživo (UIBASE-002)
        self.select_section(0, trigger_contextual_tour=False)
        self.retranslate_ui()
        self._on_view_state_changed(controller.state)

    def set_ui_language(self, lang: str, *, persist: bool = True) -> None:
        """Mijenja jezik cijelog sučelja ('hr' ili 'en') u hodu i sprema odabir."""
        chosen = set_language(lang)
        if persist:
            save_ui_language(self._ui_state_path, chosen)
        self.retranslate_ui()
        if self._tour.is_active:
            self._tour._apply_current_step(animate=False)

    def toggle_language(self) -> None:
        next_lang = "en" if get_language() == "hr" else "hr"
        self.set_ui_language(next_lang, persist=True)
        self._show_status_notice(
            "Interface language switched to English." if next_lang == "en" else "Jezik sučelja prebačen na hrvatski."
        )

    def retranslate_ui(self) -> None:
        """Osvježava sve tekstove glavnog prozora i svih pet podzaslona."""
        self.setWindowTitle(t("Prolaz · ALPR laboratorij", "Prolaz · ALPR Lab"))
        self._brand_lbl.setText(t("Prolaz · ALPR laboratorij", "Prolaz · ALPR Lab"))
        self._btn_lang.setText("EN" if get_language() == "hr" else "HR")
        self._btn_lang.setToolTip(
            t("Prebaci sučelje na engleski (English)", "Switch interface to Croatian (Hrvatski)")
        )
        self._btn_tour.setText(t("?  Vodič", "?  Guide"))
        self._btn_tour.setToolTip(
            t(
                "Pokreni interaktivni vodič za trenutačni zaslon ili cijelu aplikaciju",
                "Start the interactive walkthrough for the current screen or app",
            )
        )
        self._sim_badge.setText(t("SIMULACIJA RAMPE", "BARRIER SIMULATION"))
        self._sim_badge.setToolTip(
            t(
                "Rampa je softverska simulacija. Aplikacija ne upravlja fizičkim vratima ni barijerom.",
                "The barrier is software-simulated. This app does not control physical gate hardware.",
            )
        )
        for idx, (_key, label_hr, label_en, tip_hr, tip_en) in enumerate(NAV_SECTIONS):
            btn = self._nav_buttons[idx]
            btn.setText(t(label_hr, label_en))
            tip = t(tip_hr, tip_en)
            btn.setToolTip(
                tip.replace(f"Ctrl+{idx + 1}", QKeySequence(f"Ctrl+{idx + 1}").toString(QKeySequence.SequenceFormat.NativeText))
            )
        shortcut_hint = QKeySequence("Ctrl+1").toString(QKeySequence.SequenceFormat.NativeText)
        self._nav_hint_lbl.setText(
            t(f"Prečaci: {shortcut_hint} … 5\nTab za kretanje", f"Shortcuts: {shortcut_hint} … 5\nTab to navigate")
        )
        self._btn_tech_details.setText(t("Tehnički detalji", "Technical details"))

        self.live_view.retranslate_ui()
        self.permissions_view.retranslate_ui()
        self.events_view.retranslate_ui()
        self.evaluation_view.retranslate_ui()
        self.settings_view.retranslate_ui()
        self._on_view_state_changed(self._controller.state)

    def _switch_sub_tab(self, section_index: int, sub_tab_index: int) -> None:
        if section_index == 2:
            self.events_view.set_active_subtab(sub_tab_index)

    def start_tour(self, *, tour_id: str = TOUR_ID_MAIN) -> bool:
        """Pokreće interaktivni Spotlight vodič za zadani tour_id ('main', 'events', 'evaluation')."""
        self._pending_section_tour_timer.stop()
        steps = get_tour_steps(tour_id)
        restore_section = tour_id == TOUR_ID_MAIN
        return self._tour.start(
            steps,
            tour_id=tour_id,
            restore_section_on_finish=restore_section,
        )

    def start_current_context_tour(self) -> bool:
        """Pokreće vodič prikladan za aktivni zaslon (Prolasci/Evaluacija ili glavni uvodni vodič)."""
        ctx_tour_id = SECTION_CONTEXTUAL_TOURS.get(self.current_section_index(), TOUR_ID_MAIN)
        return self.start_tour(tour_id=ctx_tour_id)

    def maybe_start_first_run_tour(self) -> bool:
        """Pokreće glavni vodič automatski samo pri prvom pokretanju aplikacije."""
        if is_tour_completed(self._ui_state_path, TOUR_ID_MAIN):
            return False
        return self.start_tour(tour_id=TOUR_ID_MAIN)

    def maybe_start_section_tour(self, section_index: int) -> bool:
        """Pokreće kontekstni Spotlight vodič prvi put kad korisnik otvori Prolaske ili Evaluaciju."""
        tour_id = SECTION_CONTEXTUAL_TOURS.get(section_index)
        if tour_id is None or self._tour.is_active:
            return False
        if is_tour_completed(self._ui_state_path, tour_id):
            return False
        return self.start_tour(tour_id=tour_id)

    def _on_pending_section_tour_timeout(self) -> None:
        idx = self._pending_section_tour_index
        self._pending_section_tour_index = None
        if idx is None or not self.isVisible() or self._tour.is_active:
            return
        if self.current_section_index() != idx:
            return
        self.maybe_start_section_tour(idx)

    def _on_tour_finished(self, completed: bool) -> None:
        tour_id = self._tour.last_finished_tour_id
        mark_tour_completed(self._ui_state_path, True, tour_id=tour_id)
        labels = {
            TOUR_ID_MAIN: "Uvodni vodič",
            "events": "Vodič za Prolaske i boravke",
            "evaluation": "Vodič za Evaluaciju",
        }
        name = labels.get(tour_id, "Vodič")
        msg = (
            f"{name} je dovršen. Uvijek ga možete ponovno pokrenuti gumbom '? Vodič'."
            if completed
            else f"{name} je preskočen. Možete ga pokrenuti kad god želite gumbom '? Vodič'."
        )
        self._show_status_notice(msg)

    def select_section(self, index: int, *, trigger_contextual_tour: bool = True) -> None:
        """Prebacuje aktivni odjeljak, označava gumb i osvježava podatke prikaza."""
        if not (0 <= index < self._stack.count()):
            return
        self._pending_section_tour_timer.stop()
        self._pending_section_tour_index = None
        self._stack.setCurrentIndex(index)
        self._nav_buttons[index].blockSignals(True)
        self._nav_buttons[index].setChecked(True)
        self._nav_buttons[index].blockSignals(False)
        if index == 1:
            self.permissions_view.refresh()
        elif index == 2:
            self.events_view.refresh()
        elif index == 4:
            self.settings_view.refresh_diagnostics()
        self._nav_buttons[index].setFocus(Qt.FocusReason.TabFocusReason)

        if (
            trigger_contextual_tour
            and self.isVisible()
            and not self._tour.is_active
            and index in SECTION_CONTEXTUAL_TOURS
            and not is_tour_completed(self._ui_state_path, SECTION_CONTEXTUAL_TOURS[index])
        ):
            self._pending_section_tour_index = index
            self._pending_section_tour_timer.start(80)

    def current_section_index(self) -> int:
        return self._stack.currentIndex()

    def bring_to_front(self) -> None:
        """Aktivira postojeći prozor pri drugom pokušaju pokretanja aplikacije (APP-006)."""
        self.setWindowState(
            (self.windowState() & ~Qt.WindowState.WindowMinimized)
            | Qt.WindowState.WindowActive
        )
        self.show()
        self.raise_()
        self.activateWindow()

    def _on_add_permission_from_live(self, plate_key: str, profile: str) -> None:
        prev_focus = self.focusWidget()
        self.select_section(1)
        self.permissions_view.open_add_dialog(suggested_plate=plate_key, profile=profile)
        if prev_focus is not None:
            QTimer.singleShot(0, lambda: self._nav_buttons[1].setFocus())

    def _show_status_notice(self, message: str) -> None:
        self.statusBar().showMessage(translate_runtime_message(message), 4500)

    def _on_view_state_changed(self, st: ViewState) -> None:
        src_txt = translate_runtime_message(st.source_label)
        mod_txt = translate_runtime_message(st.model_label)
        self._top_source_lbl.setText(src_txt)
        if not st.model_healthy:
            self._top_engine_lbl.setText(t(f"Model: greška ({mod_txt})", f"Model: error ({mod_txt})"))
        else:
            self._top_engine_lbl.setText(f"Model: {mod_txt}")

        disp = f"{st.displayed_fps:.1f}" if st.displayed_fps is not None else "—"
        proc = f"{st.processed_fps:.1f}" if st.processed_fps is not None else "—"
        self._sb_metrics_lbl.setText(
            t(
                f"Prikaz: {disp} FPS  |  Obrada: {proc} FPS  |  Preskočeno: {st.dropped_frames}  |  {src_txt}  |  Profil: {st.profile}",
                f"Display: {disp} FPS  |  Inference: {proc} FPS  |  Dropped: {st.dropped_frames}  |  {src_txt}  |  Profile: {st.profile}",
            )
        )

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._pending_section_tour_timer.stop()
        if not self._shutdown_done:
            if not self.evaluation_view.prepare_close():
                self._show_status_notice("Prekidam evaluaciju i spremam djelomične rezultate prije zatvaranja…")
                self._close_retry_timer.start(100)
                event.ignore()
                return
            if not self._controller.shutdown():
                self._show_status_notice("Čekam uredno zaustavljanje kamere i modela…")
                self._close_retry_timer.start(100)
                event.ignore()
                return
            self._shutdown_done = True
        self._close_retry_timer.stop()
        super().closeEvent(event)
