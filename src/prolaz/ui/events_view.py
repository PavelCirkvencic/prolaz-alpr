"""Zaslon Prolasci: odvojene kartice Događaji i Boravci, filteri, ručno zatvaranje i izvoz (UIEVENT-002..006)."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from prolaz.controller import ProlazController
from prolaz.exports import (
    export_events_csv,
    export_events_json,
    export_visits_csv,
    export_visits_json,
)
from prolaz.persistence.repositories import EventAndOutboxRepository, VisitRecord
from prolaz.ui.components import ErrorBanner
from prolaz.ui.formatting import (
    ZAGREB_TZ,
    format_duration_hr,
    format_utc_ms_local,
    format_visit_status_hr,
)
from prolaz.ui.i18n import direction_label, t
from prolaz.ui.table_models import ColumnSpec, RecordTableModel


class EventsAndVisitsView(QWidget):
    """Događaji odluka i evidencija boravaka u dvije jasne kartice (SDD §16.7)."""

    status_notice = Signal(str)
    PAGE_SIZE = 100

    def __init__(self, controller: ProlazController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._ev_page = 0
        self._vis_page = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        hdr = QHBoxLayout()
        self._title_lbl = QLabel(t("Prolasci i boravci", "Passages & Visits"), self)
        self._title_lbl.setObjectName("SectionTitle")
        hdr.addWidget(self._title_lbl)
        hdr.addStretch(1)
        self._btn_refresh = QPushButton(t("Osvježi", "Refresh"), self)
        self._btn_refresh.clicked.connect(self.refresh)
        hdr.addWidget(self._btn_refresh)
        root.addLayout(hdr)

        self._error_banner = ErrorBanner(self)
        root.addWidget(self._error_banner)

        self._tabs = QTabWidget(self)
        self._tabs.tabBar().setProperty("tour_id", "events-tabs-bar")
        self._tabs.addTab(self._build_events_tab(), "Događaji (odluke)")
        self._tabs.addTab(self._build_visits_tab(), "Boravci (nakon prolaska)")
        root.addWidget(self._tabs, stretch=1)

        self._controller.data_changed.connect(self.refresh)
        self.refresh()

    def current_subtab_index(self) -> int:
        return self._tabs.currentIndex()

    def set_active_subtab(self, index: int) -> None:
        if 0 <= index < self._tabs.count():
            self._tabs.setCurrentIndex(index)

    def _build_events_tab(self) -> QWidget:
        tab = QWidget(self)
        lay = QVBoxLayout(tab)
        lay.setSpacing(10)

        flt_wrap = QWidget(tab)
        flt_wrap.setProperty("tour_id", "events-filters-export")
        flt = QHBoxLayout(flt_wrap)
        flt.setContentsMargins(0, 0, 0, 0)
        self._ev_search = QLineEdit(self)
        self._ev_search.setPlaceholderText("Filtriraj po oznaci ili razlogu…")
        self._ev_search.textChanged.connect(self._on_ev_filter_changed)
        flt.addWidget(self._ev_search, stretch=2)

        self._ev_range = QComboBox(self)
        self._ev_range.addItem("Sva vremena", "all")
        self._ev_range.addItem("Danas (Europe/Zagreb)", "today")
        self._ev_range.currentIndexChanged.connect(self._on_ev_filter_changed)
        flt.addWidget(self._ev_range)

        self._ev_dir = QComboBox(self)
        self._ev_dir.addItem("Svi smjerovi", None)
        self._ev_dir.addItem("Ulaz", "ENTRY")
        self._ev_dir.addItem("Izlaz", "EXIT")
        self._ev_dir.currentIndexChanged.connect(self._on_ev_filter_changed)
        flt.addWidget(self._ev_dir)

        self._ev_dec = QComboBox(self)
        self._ev_dec.addItem("Svi ishodi", None)
        for st in ("ALLOWED", "UNKNOWN", "BLOCKED", "EXPIRED", "MANUAL_OVERRIDE"):
            self._ev_dec.addItem(st, st)
        self._ev_dec.currentIndexChanged.connect(self._on_ev_filter_changed)
        flt.addWidget(self._ev_dec)

        self._btn_ev_csv = QPushButton("Izvezi CSV…", self)
        self._btn_ev_csv.clicked.connect(lambda: self._export_events("csv"))
        self._btn_ev_json = QPushButton("Izvezi JSON…", self)
        self._btn_ev_json.clicked.connect(lambda: self._export_events("json"))
        flt.addWidget(self._btn_ev_csv)
        flt.addWidget(self._btn_ev_json)
        lay.addWidget(flt_wrap)

        self._ev_model = RecordTableModel(
            [
                ColumnSpec("Vrijeme (Europe/Zagreb)", lambda r: format_utc_ms_local(r["occurred_at_ms"]), lambda r: r["occurred_at_ms"]),
                ColumnSpec("Oznaka", lambda r: r["plate_key"] or "—"),
                ColumnSpec("Smjer", lambda r: direction_label(r["direction"])),
                ColumnSpec("Odluka", lambda r: r["decision"]),
                ColumnSpec("Naredba rampe", lambda r: r["command_state"] or "—"),
                ColumnSpec("Rev. prava", lambda r: f"v{r['permission_revision']}" if r["permission_revision"] else "—"),
                ColumnSpec("Razlog", lambda r: r["reason"]),
            ],
            parent=self,
        )
        self._ev_table = QTableView(self)
        self._ev_table.setModel(self._ev_model)
        self._ev_table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self._ev_table.setSelectionMode(QTableView.SelectionMode.SingleSelection)
        self._ev_table.setAlternatingRowColors(True)
        self._ev_table.verticalHeader().setVisible(False)
        self._ev_table.horizontalHeader().setStretchLastSection(True)
        self._ev_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._ev_table.selectionModel().selectionChanged.connect(self._on_ev_selected)
        lay.addWidget(self._ev_table, stretch=1)
        self._ev_prev, self._ev_next, self._ev_page_lbl = self._add_pager(lay, "events")

        # Panel detalja odabranog događaja (UIEVENT-002)
        det_card = QFrame(self)
        det_card.setObjectName("Card")
        det_card.setProperty("tour_id", "events-detail-card")
        det_lay = QVBoxLayout(det_card)
        det_lay.setContentsMargins(12, 8, 12, 8)
        self._ev_detail = QLabel("Odaberite događaj u tablici za prikaz opažanja, revizije prava i naredbe rampe.", self)
        self._ev_detail.setWordWrap(True)
        self._ev_detail.setStyleSheet("background: transparent;")
        det_lay.addWidget(self._ev_detail)
        lay.addWidget(det_card)

        return tab

    def _build_visits_tab(self) -> QWidget:
        tab = QWidget(self)
        lay = QVBoxLayout(tab)
        lay.setSpacing(10)

        vis_flt_wrap = QWidget(tab)
        vis_flt_wrap.setProperty("tour_id", "visits-controls-bar")
        flt = QHBoxLayout(vis_flt_wrap)
        flt.setContentsMargins(0, 0, 0, 0)
        self._vis_search = QLineEdit(self)
        self._vis_search.setPlaceholderText("Filtriraj boravke po oznaci…")
        self._vis_search.textChanged.connect(self._on_vis_filter_changed)
        flt.addWidget(self._vis_search, stretch=2)

        self._vis_status = QComboBox(self)
        self._vis_status.addItem("Svi statusi", None)
        self._vis_status.addItem("Otvoreni (U tijeku)", "OPEN")
        self._vis_status.addItem("Završeni", "CLOSED")
        self._vis_status.addItem("Ručni ispravak", "MANUAL_CORRECTION")
        self._vis_status.addItem("Anomalija sata", "CLOCK_ANOMALY")
        self._vis_status.currentIndexChanged.connect(self._on_vis_filter_changed)
        flt.addWidget(self._vis_status)

        self._btn_manual_close = QPushButton("Ručno zatvori boravak…", self)
        self._btn_manual_close.setObjectName("DangerButton")
        self._btn_manual_close.setEnabled(False)
        self._btn_manual_close.clicked.connect(self._on_manual_close_visit)
        flt.addWidget(self._btn_manual_close)

        self._btn_vis_csv = QPushButton("Izvezi CSV…", self)
        self._btn_vis_csv.clicked.connect(lambda: self._export_visits("csv"))
        self._btn_vis_json = QPushButton("Izvezi JSON…", self)
        self._btn_vis_json.clicked.connect(lambda: self._export_visits("json"))
        flt.addWidget(self._btn_vis_csv)
        flt.addWidget(self._btn_vis_json)
        lay.addWidget(vis_flt_wrap)

        self._vis_model = RecordTableModel(
            [
                ColumnSpec("Oznaka", lambda v: v.plate_key),
                ColumnSpec("Prostor", lambda v: v.namespace),
                ColumnSpec("Status", lambda v: format_visit_status_hr(v.status)),
                ColumnSpec("Potvrđen ulaz", lambda v: format_utc_ms_local(v.entry_at_ms), lambda v: v.entry_at_ms),
                ColumnSpec("Potvrđen izlaz", lambda v: format_utc_ms_local(v.exit_at_ms), lambda v: v.exit_at_ms or 0),
                ColumnSpec("Trajanje", lambda v: format_duration_hr(v.duration_s, visit_status=v.status), lambda v: v.duration_s or -1.0),
                ColumnSpec("Napomena", lambda v: v.notes or "—"),
            ],
            parent=self,
        )
        self._vis_table = QTableView(self)
        self._vis_table.setModel(self._vis_model)
        self._vis_table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self._vis_table.setSelectionMode(QTableView.SelectionMode.SingleSelection)
        self._vis_table.setAlternatingRowColors(True)
        self._vis_table.verticalHeader().setVisible(False)
        self._vis_table.horizontalHeader().setStretchLastSection(True)
        self._vis_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._vis_table.selectionModel().selectionChanged.connect(self._on_vis_selected)
        lay.addWidget(self._vis_table, stretch=1)
        self._vis_prev, self._vis_next, self._vis_page_lbl = self._add_pager(lay, "visits")

        return tab

    def _add_pager(self, layout: QVBoxLayout, kind: str):
        row = QHBoxLayout()
        previous = QPushButton("Prethodna stranica", self)
        following = QPushButton("Sljedeća stranica", self)
        label = QLabel("Stranica 1", self)
        previous.clicked.connect(lambda: self._change_page(kind, -1))
        following.clicked.connect(lambda: self._change_page(kind, 1))
        row.addWidget(previous)
        row.addWidget(label)
        row.addWidget(following)
        row.addStretch(1)
        layout.addLayout(row)
        return previous, following, label

    def _change_page(self, kind: str, delta: int) -> None:
        if kind == "events":
            self._ev_page = max(0, self._ev_page + delta)
        else:
            self._vis_page = max(0, self._vis_page + delta)
        self.refresh()

    def _today_start_utc_ms(self) -> int:
        now_local = datetime.datetime.now(ZAGREB_TZ)
        midnight = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        return int(midnight.astimezone(datetime.UTC).timestamp() * 1000)

    def _query_events(self, *, offset: int | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        repo = EventAndOutboxRepository(self._controller.domain.database)
        from_ms = self._today_start_utc_ms() if self._ev_range.currentData() == "today" else None
        return repo.list_events_with_commands(
            plate_search=self._ev_search.text().strip() or None,
            direction=self._ev_dir.currentData(),
            decision=self._ev_dec.currentData(),
            from_utc_ms=from_ms,
            limit=self.PAGE_SIZE if limit is None else limit,
            offset=self._ev_page * self.PAGE_SIZE if offset is None else offset,
        )

    def _query_visits(self, *, offset: int | None = None, limit: int | None = None) -> list[VisitRecord]:
        return self._controller.list_visits(
            status=self._vis_status.currentData(),
            plate_search=self._vis_search.text().strip() or None,
            limit=self.PAGE_SIZE if limit is None else limit,
            offset=self._vis_page * self.PAGE_SIZE if offset is None else offset,
        )

    def _on_ev_filter_changed(self) -> None:
        self._ev_page = 0
        self.refresh()

    def _on_vis_filter_changed(self) -> None:
        self._vis_page = 0
        self.refresh()

    def refresh(self) -> None:
        try:
            events = self._query_events(limit=self.PAGE_SIZE + 1)
            visits = self._query_visits(limit=self.PAGE_SIZE + 1)
            self._ev_model.set_rows(events[:self.PAGE_SIZE])
            self._vis_model.set_rows(visits[:self.PAGE_SIZE])
            self._ev_prev.setEnabled(self._ev_page > 0)
            self._ev_next.setEnabled(len(events) > self.PAGE_SIZE)
            self._vis_prev.setEnabled(self._vis_page > 0)
            self._vis_next.setEnabled(len(visits) > self.PAGE_SIZE)
            self._ev_page_lbl.setText(t(f"Stranica {self._ev_page + 1}", f"Page {self._ev_page + 1}"))
            self._vis_page_lbl.setText(t(f"Stranica {self._vis_page + 1}", f"Page {self._vis_page + 1}"))
            self._error_banner.clear_error()
        except Exception as exc:
            self._error_banner.show_error(f"{t('Greška učitavanja događaja/boravaka', 'Error loading events/visits')}: {exc}")
        self._on_vis_selected()

    def _on_ev_selected(self) -> None:
        idxs = self._ev_table.selectionModel().selectedRows()
        if not idxs:
            return
        r = self._ev_model.row_at(idxs[0].row())
        if not r:
            return
        self._ev_detail.setText(
            t(
                f"ID odluke: {r['id']}  |  Epizoda: {r['episode_key']}\n"
                f"Opažanje: {r['observation_id'] or '—'}  |  Revizija prava: {r['permission_revision'] or '—'}  |  "
                f"Naredba rampe: {r['command_id'] or '—'} ({r['command_state'] or 'bez naredbe'})\n"
                f"Razlog: {r['reason']}  |  Run ID: {r['run_id']}",
                f"Decision ID: {r['id']}  |  Episode: {r['episode_key']}\n"
                f"Observation: {r['observation_id'] or '—'}  |  Permission rev.: {r['permission_revision'] or '—'}  |  "
                f"Barrier command: {r['command_id'] or '—'} ({r['command_state'] or 'no command'})\n"
                f"Reason: {r['reason']}  |  Run ID: {r['run_id']}",
            )
        )

    def retranslate_ui(self) -> None:
        self._title_lbl.setText(t("Prolasci i boravci", "Passages & Visits"))
        self._btn_refresh.setText(t("Osvježi", "Refresh"))
        self._tabs.setTabText(0, t("Događaji (odluke)", "Events (decisions)"))
        self._tabs.setTabText(1, t("Boravci (nakon prolaska)", "Visits (after passage)"))
        self._ev_search.setPlaceholderText(t("Filtriraj po oznaci ili razlogu…", "Filter by plate or reason…"))
        self._ev_range.setItemText(0, t("Sva vremena", "All time"))
        self._ev_range.setItemText(1, t("Danas (Europe/Zagreb)", "Today (Europe/Zagreb)"))
        self._ev_dir.setItemText(0, t("Svi smjerovi", "All directions"))
        self._ev_dir.setItemText(1, t("Ulaz", "Entry"))
        self._ev_dir.setItemText(2, t("Izlaz", "Exit"))
        self._ev_dec.setItemText(0, t("Svi ishodi", "All outcomes"))
        self._btn_ev_csv.setText(t("Izvezi CSV…", "Export CSV…"))
        self._btn_ev_json.setText(t("Izvezi JSON…", "Export JSON…"))
        self._ev_model.set_headers(
            [
                t("Vrijeme (Europe/Zagreb)", "Time (Europe/Zagreb)"),
                t("Oznaka", "Plate"),
                t("Smjer", "Direction"),
                t("Odluka", "Decision"),
                t("Naredba rampe", "Barrier cmd"),
                t("Rev. prava", "Perm. rev."),
                t("Razlog", "Reason"),
            ]
        )
        self._vis_search.setPlaceholderText(t("Filtriraj boravke po oznaci…", "Filter visits by plate…"))
        self._vis_status.setItemText(0, t("Svi statusi", "All statuses"))
        self._vis_status.setItemText(1, t("Otvoreni (U tijeku)", "Open (In progress)"))
        self._vis_status.setItemText(2, t("Završeni", "Closed"))
        self._vis_status.setItemText(3, t("Ručni ispravak", "Manual correction"))
        self._vis_status.setItemText(4, t("Anomalija sata", "Clock anomaly"))
        self._btn_manual_close.setText(t("Ručno zatvori boravak…", "Manually close visit…"))
        self._btn_vis_csv.setText(t("Izvezi CSV…", "Export CSV…"))
        self._btn_vis_json.setText(t("Izvezi JSON…", "Export JSON…"))
        self._vis_model.set_headers(
            [
                t("Oznaka", "Plate"),
                t("Prostor", "Namespace"),
                t("Status", "Status"),
                t("Potvrđen ulaz", "Confirmed entry"),
                t("Potvrđen izlaz", "Confirmed exit"),
                t("Trajanje", "Duration"),
                t("Napomena", "Notes"),
            ]
        )
        self._ev_prev.setText(t("Prethodna stranica", "Previous page"))
        self._ev_next.setText(t("Sljedeća stranica", "Next page"))
        self._vis_prev.setText(t("Prethodna stranica", "Previous page"))
        self._vis_next.setText(t("Sljedeća stranica", "Next page"))
        self._ev_page_lbl.setText(t(f"Stranica {self._ev_page + 1}", f"Page {self._ev_page + 1}"))
        self._vis_page_lbl.setText(t(f"Stranica {self._vis_page + 1}", f"Page {self._vis_page + 1}"))
        if not self._ev_table.selectionModel().selectedRows():
            self._ev_detail.setText(
                t(
                    "Odaberite događaj u tablici za prikaz opažanja, revizije prava i naredbe rampe.",
                    "Select an event row to inspect its observation ID, permission revision, and barrier command.",
                )
            )
        else:
            self._on_ev_selected()
        self._error_banner.retranslate_ui()

    def _selected_visit(self) -> VisitRecord | None:
        idxs = self._vis_table.selectionModel().selectedRows()
        if not idxs:
            return None
        return self._vis_model.row_at(idxs[0].row())

    def _on_vis_selected(self) -> None:
        v = self._selected_visit()
        self._btn_manual_close.setEnabled(v is not None and v.status == "OPEN")

    def _on_manual_close_visit(self) -> None:
        v = self._selected_visit()
        if v is None or v.status != "OPEN":
            return
        reason, ok = QInputDialog.getText(
            self,
            "Ručno zatvaranje boravka",
            f"Unesite razlog ručnog zatvaranja boravka za {v.plate_key} (bilježi se kao MANUAL_CORRECTION):",
        )
        if not ok:
            return
        try:
            updated = self._controller.manual_close_visit(v.id, reason=reason)
            self.status_notice.emit(f"Boravak za {updated.plate_key} ručno zatvoren (MANUAL_CORRECTION).")
        except Exception as exc:
            self._error_banner.show_error(f"Ručno zatvaranje nije uspjelo: {exc}")

    def _export_events(self, fmt: str) -> None:
        ext = "csv" if fmt == "csv" else "json"
        path, _ = QFileDialog.getSaveFileName(
            self,
            f"Izvezi događaje ({ext.upper()})",
            str(Path.home() / f"prolaz_dogadjaji.{ext}"),
            f"{ext.upper()} datoteke (*.{ext})",
        )
        if not path:
            return
        try:
            rows = []
            while True:
                batch = self._query_events(offset=len(rows), limit=500)
                rows.extend(batch)
                if len(batch) < 500:
                    break
            out = export_events_csv(rows, path) if fmt == "csv" else export_events_json(rows, path)
            self.status_notice.emit(f"Izvezeno {len(rows)} događaja u: {out}")
        except Exception as exc:
            self._error_banner.show_error(f"Izvoz događaja nije uspio: {exc}")

    def _export_visits(self, fmt: str) -> None:
        ext = "csv" if fmt == "csv" else "json"
        path, _ = QFileDialog.getSaveFileName(
            self,
            f"Izvezi boravke ({ext.upper()})",
            str(Path.home() / f"prolaz_boravci.{ext}"),
            f"{ext.upper()} datoteke (*.{ext})",
        )
        if not path:
            return
        try:
            rows = []
            while True:
                batch = self._query_visits(offset=len(rows), limit=500)
                rows.extend(batch)
                if len(batch) < 500:
                    break
            out = export_visits_csv(rows, path) if fmt == "csv" else export_visits_json(rows, path)
            self.status_notice.emit(f"Izvezeno {len(rows)} boravaka u: {out}")
        except Exception as exc:
            self._error_banner.show_error(f"Izvoz boravaka nije uspio: {exc}")
