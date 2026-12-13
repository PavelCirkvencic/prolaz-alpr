"""Zaslon upravljanja dopuštenjima i dijalog za dodavanje/uređivanje (UIPERM-001..006, SDD §16.6)."""

from __future__ import annotations

import datetime
from typing import Any

from PySide6.QtCore import QDateTime, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateTimeEdit,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QStackedWidget,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from prolaz.controller import ProlazController
from prolaz.domain.normalization import normalize_plate
from prolaz.domain.permissions import DuplicatePermissionError, PermissionError
from prolaz.persistence.repositories import PlatePermissionRecord
from prolaz.ui.components import EmptyStateWidget, ErrorBanner
from prolaz.ui.formatting import ZAGREB_TZ, format_utc_ms_local
from prolaz.ui.i18n import t
from prolaz.ui.table_models import ColumnSpec, RecordTableModel
from prolaz.ui.theme import COLOR_ALLOWED, COLOR_DENIED, COLOR_TEXT_SECONDARY


class PermissionEditorDialog(QDialog):
    """Dijalog za dodavanje ili uređivanje prava s trenutnim pregledom normaliziranog ključa (UIPERM-003)."""

    def __init__(
        self,
        *,
        existing: PlatePermissionRecord | None = None,
        suggested_plate: str | None = None,
        default_profile: str = "LATIN_GENERAL",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._existing = existing
        self.setWindowTitle(
            t("Uredi dopuštenje", "Edit permission") if existing else t("Dodaj dopuštenje", "Add permission")
        )
        self.setMinimumWidth(460)

        root = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(10)

        self._profile_cb = QComboBox(self)
        self._profile_cb.addItems(["LATIN_GENERAL", "HR_ALL", "HR_DEMO"])
        if existing:
            self._profile_cb.setCurrentText(existing.namespace)
            self._profile_cb.setEnabled(False)  # Profil/namespace postojećeg zapisa ne mijenja se tiho
        else:
            self._profile_cb.setCurrentText(default_profile)
        form.addRow(t("Profil / prostor:", "Profile / namespace:"), self._profile_cb)

        self._plate_edit = QLineEdit(self)
        self._plate_edit.setPlaceholderText(
            t("npr. ČK 181-Z, BJ 1576-AH ili 7ABC123", "e.g. LB57 AYW, ČK 181-Z, or 7ABC123")
        )
        if existing:
            self._plate_edit.setText(existing.display_text)
        elif suggested_plate:
            self._plate_edit.setText(suggested_plate)
        form.addRow(t("Oznaka (prikazni tekst):", "Plate (display text):"), self._plate_edit)

        self._key_preview = QLabel("—", self)
        self._key_preview.setWordWrap(True)
        form.addRow(t("Normalizirani ključ:", "Normalized key:"), self._key_preview)

        self._owner_edit = QLineEdit(self)
        self._owner_edit.setPlaceholderText(t("npr. Demo vozilo 1", "e.g. Demo Vehicle 1"))
        if existing:
            self._owner_edit.setText(existing.owner_label)
        form.addRow(t("Oznaka korisnika / vozila:", "Owner / vehicle label:"), self._owner_edit)

        self._notes_edit = QLineEdit(self)
        self._notes_edit.setPlaceholderText(t("Opcionalna napomena", "Optional notes"))
        if existing:
            self._notes_edit.setText(existing.notes)
        form.addRow(t("Napomena:", "Notes:"), self._notes_edit)

        dir_row = QHBoxLayout()
        self._entry_chk = QCheckBox(t("Dopušten ULAZ", "Allow ENTRY"), self)
        self._exit_chk = QCheckBox(t("Dopušten IZLAZ", "Allow EXIT"), self)
        self._entry_chk.setChecked(existing.entry_allowed if existing else True)
        self._exit_chk.setChecked(existing.exit_allowed if existing else True)
        dir_row.addWidget(self._entry_chk)
        dir_row.addWidget(self._exit_chk)
        dir_row.addStretch(1)
        form.addRow(t("Smjerovi:", "Directions:"), dir_row)

        # Opcionalne vremenske granice (lokalno vrijeme Europe/Zagreb)
        self._use_from = QCheckBox(
            t("Ograniči početak valjanosti (Europe/Zagreb)", "Limit valid from (Europe/Zagreb)"), self
        )
        self._from_dt = QDateTimeEdit(QDateTime.currentDateTime(), self)
        self._from_dt.setDisplayFormat("dd.MM.yyyy. HH:mm")
        self._from_dt.setCalendarPopup(True)
        self._from_dt.setEnabled(False)
        self._use_from.toggled.connect(self._from_dt.setEnabled)

        self._use_until = QCheckBox(
            t("Ograniči istek valjanosti (Europe/Zagreb)", "Limit valid until (Europe/Zagreb)"), self
        )
        self._until_dt = QDateTimeEdit(QDateTime.currentDateTime().addDays(30), self)
        self._until_dt.setDisplayFormat("dd.MM.yyyy. HH:mm")
        self._until_dt.setCalendarPopup(True)
        self._until_dt.setEnabled(False)
        self._use_until.toggled.connect(self._until_dt.setEnabled)

        if existing and existing.valid_from_ms is not None:
            self._use_from.setChecked(True)
            dt_f = datetime.datetime.fromtimestamp(existing.valid_from_ms / 1000.0, tz=datetime.UTC).astimezone(ZAGREB_TZ)
            self._from_dt.setDateTime(QDateTime(dt_f.year, dt_f.month, dt_f.day, dt_f.hour, dt_f.minute, dt_f.second))
        if existing and existing.valid_until_ms is not None:
            self._use_until.setChecked(True)
            dt_u = datetime.datetime.fromtimestamp(existing.valid_until_ms / 1000.0, tz=datetime.UTC).astimezone(ZAGREB_TZ)
            self._until_dt.setDateTime(QDateTime(dt_u.year, dt_u.month, dt_u.day, dt_u.hour, dt_u.minute, dt_u.second))

        form.addRow(self._use_from, self._from_dt)
        form.addRow(self._use_until, self._until_dt)

        root.addLayout(form)

        self._err_lbl = QLabel("", self)
        self._err_lbl.setWordWrap(True)
        self._err_lbl.setStyleSheet(f"color: {COLOR_DENIED}; font-weight: 600;")
        root.addWidget(self._err_lbl)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self._buttons.button(QDialogButtonBox.StandardButton.Save).setText(t("Spremi", "Save"))
        self._buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(t("Odustani", "Cancel"))
        self._buttons.accepted.connect(self._on_accept)
        self._buttons.rejected.connect(self.reject)
        root.addWidget(self._buttons)

        self._plate_edit.textChanged.connect(self._refresh_preview)
        self._profile_cb.currentTextChanged.connect(self._refresh_preview)
        self._refresh_preview()

    def _qdt_to_utc_ms(self, qdt: QDateTime) -> int:
        py_naive = datetime.datetime(
            qdt.date().year(),
            qdt.date().month(),
            qdt.date().day(),
            qdt.time().hour(),
            qdt.time().minute(),
            qdt.time().second(),
        )
        aware = py_naive.replace(tzinfo=ZAGREB_TZ).astimezone(datetime.UTC)
        return int(aware.timestamp() * 1000)

    def _refresh_preview(self) -> None:
        raw = self._plate_edit.text()
        prof = self._profile_cb.currentText()
        if self._existing is not None:
            self._key_preview.setText(f"{self._existing.plate_key} (postojeći ključ, revizija {self._existing.revision})")
            self._key_preview.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-weight: 600;")
            return
        res = normalize_plate(raw, profile=prof)
        if res.valid and res.normalized_key:
            note = (
                f"✓  {res.normalized_key} (valjan za {prof}; dijakritici mapirani u ASCII OCR ključ)"
                if res.diacritics_folded
                else f"✓  {res.normalized_key} (valjan za {prof})"
            )
            self._key_preview.setText(note)
            self._key_preview.setStyleSheet(f"color: {COLOR_ALLOWED}; font-weight: 700;")
            self._err_lbl.setText("")
        else:
            self._key_preview.setText(f"✕  Neispravno ({res.reason})")
            self._key_preview.setStyleSheet(f"color: {COLOR_DENIED}; font-weight: 600;")

    def _on_accept(self) -> None:
        vals = self.values()
        if self._existing is None:
            res = normalize_plate(vals["display_text"], profile=vals["profile"])
            if not res.valid:
                self._err_lbl.setText(
                    f"Oznaka nije valjana za profil {vals['profile']} (razlog: {res.reason})."
                )
                return
        elif not vals["display_text"].strip():
            self._err_lbl.setText("Prikazni tekst oznake ne smije biti prazan.")
            return
        if not vals["entry_allowed"] and not vals["exit_allowed"]:
            self._err_lbl.setText("Odaberite barem jedan dopušteni smjer (ulaz ili izlaz).")
            return
        if vals["valid_from_ms"] is not None and vals["valid_until_ms"] is not None:
            if vals["valid_until_ms"] <= vals["valid_from_ms"]:
                self._err_lbl.setText("Vrijeme isteka mora biti strogo nakon vremena početka.")
                return
        self.accept()

    def values(self) -> dict[str, Any]:
        return {
            "profile": self._profile_cb.currentText(),
            "display_text": self._plate_edit.text().strip(),
            "owner_label": self._owner_edit.text().strip(),
            "notes": self._notes_edit.text().strip(),
            "entry_allowed": self._entry_chk.isChecked(),
            "exit_allowed": self._exit_chk.isChecked(),
            "valid_from_ms": self._qdt_to_utc_ms(self._from_dt.dateTime()) if self._use_from.isChecked() else None,
            "valid_until_ms": self._qdt_to_utc_ms(self._until_dt.dateTime()) if self._use_until.isChecked() else None,
        }


class PermissionsView(QWidget):
    """Zaslon za pretragu, dodavanje, uređivanje, deaktivaciju i reaktivaciju dopuštenja (UIPERM-001..006)."""

    status_notice = Signal(str)
    PAGE_SIZE = 50

    def __init__(self, controller: ProlazController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._page = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        # Naslov i primarna radnja
        hdr = QHBoxLayout()
        self._title_lbl = QLabel(t("Dopuštenja", "Permissions"), self)
        self._title_lbl.setObjectName("SectionTitle")
        hdr.addWidget(self._title_lbl)
        hdr.addStretch(1)
        self._btn_add = QPushButton(t("+ Dodaj oznaku", "+ Add plate"), self)
        self._btn_add.setObjectName("PrimaryButton")
        self._btn_add.clicked.connect(lambda: self.open_add_dialog())
        hdr.addWidget(self._btn_add)
        root.addLayout(hdr)

        self._error_banner = ErrorBanner(self)
        root.addWidget(self._error_banner)

        # Traka filtera
        flt = QHBoxLayout()
        self._search_edit = QLineEdit(self)
        self._search_edit.setPlaceholderText("Pretraži oznaku, vlasnika ili napomenu…")
        self._search_edit.textChanged.connect(self._on_filter_changed)
        flt.addWidget(self._search_edit, stretch=2)

        self._status_cb = QComboBox(self)
        self._status_cb.addItem("Svi statusi", None)
        self._status_cb.addItem("Aktivna", True)
        self._status_cb.addItem("Deaktivirana", False)
        self._status_cb.currentIndexChanged.connect(self._on_filter_changed)
        flt.addWidget(self._status_cb)

        self._ns_cb = QComboBox(self)
        self._ns_cb.addItem("Svi prostori", None)
        self._ns_cb.addItem("LATIN_GENERAL", "LATIN_GENERAL")
        self._ns_cb.addItem("HR_ALL", "HR_ALL")
        self._ns_cb.addItem("HR_DEMO", "HR_DEMO")
        self._ns_cb.currentIndexChanged.connect(self._on_filter_changed)
        flt.addWidget(self._ns_cb)

        self._btn_reset_flt = QPushButton("Poništi filtere", self)
        self._btn_reset_flt.clicked.connect(self._reset_filters)
        flt.addWidget(self._btn_reset_flt)
        root.addLayout(flt)

        # Sadržaj: tablica ili jasno prazno / bez-rezultata stanje (UIPERM-006)
        self._stack = QStackedWidget(self)

        self._model = RecordTableModel(
            [
                ColumnSpec("Oznaka", lambda r: r.display_text, lambda r: r.plate_key),
                ColumnSpec("Ključ", lambda r: r.plate_key),
                ColumnSpec("Prostor", lambda r: r.namespace),
                ColumnSpec("Status", lambda r: t("✓ Aktivno", "✓ Active") if r.enabled else t("⊘ Deaktivirano", "⊘ Deactivated"), lambda r: int(r.enabled)),
                ColumnSpec(
                    "Smjerovi",
                    lambda r: " / ".join(
                        ([t("Ulaz", "Entry")] if r.entry_allowed else [])
                        + ([t("Izlaz", "Exit")] if r.exit_allowed else [])
                    ),
                ),
                ColumnSpec(
                    "Valjanost (Europe/Zagreb)",
                    lambda r: (
                        t("Bez ograničenja", "No limit")
                        if (r.valid_from_ms is None and r.valid_until_ms is None)
                        else f"{format_utc_ms_local(r.valid_from_ms, include_tz=False)} → {format_utc_ms_local(r.valid_until_ms, include_tz=False)}"
                    ),
                    lambda r: r.valid_until_ms or 0,
                ),
                ColumnSpec("Vlasnik / opis", lambda r: r.owner_label or "—"),
                ColumnSpec("Rev.", lambda r: f"v{r.revision}", lambda r: r.revision),
            ],
            parent=self,
        )

        self._table = QTableView(self)
        self._table.setModel(self._model)
        self._table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableView.SelectionMode.SingleSelection)
        self._table.setAlternatingRowColors(True)
        self._table.setSortingEnabled(True)
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._table.selectionModel().selectionChanged.connect(self._update_row_actions)
        self._stack.addWidget(self._table)

        self._empty_state = EmptyStateWidget(
            "Popis dopuštenja je prazan",
            "Dodajte prvu registarsku oznaku kako bi sustav mogao odobravati prolazak.",
            "+ Dodaj oznaku",
            parent=self,
        )
        self._empty_state.action_triggered.connect(self._on_empty_action)
        self._stack.addWidget(self._empty_state)
        root.addWidget(self._stack, stretch=1)

        # Donja traka: radnje nad odabranim retkom + paginacija
        footer = QHBoxLayout()
        self._btn_edit = QPushButton("Uredi odabranu", self)
        self._btn_edit.clicked.connect(self._on_edit_selected)
        self._btn_deactivate = QPushButton("Deaktiviraj pristup", self)
        self._btn_deactivate.setObjectName("DangerButton")
        self._btn_deactivate.clicked.connect(self._on_deactivate_selected)
        self._btn_reactivate = QPushButton("Ponovno aktiviraj", self)
        self._btn_reactivate.setObjectName("SuccessButton")
        self._btn_reactivate.clicked.connect(self._on_reactivate_selected)

        footer.addWidget(self._btn_edit)
        footer.addWidget(self._btn_deactivate)
        footer.addWidget(self._btn_reactivate)
        footer.addStretch(1)

        self._page_lbl = QLabel("Stranica 1", self)
        self._page_lbl.setObjectName("MutedLabel")
        self._btn_prev = QPushButton("← Prethodna", self)
        self._btn_prev.clicked.connect(self._prev_page)
        self._btn_next = QPushButton("Sljedeća →", self)
        self._btn_next.clicked.connect(self._next_page)
        footer.addWidget(self._page_lbl)
        footer.addWidget(self._btn_prev)
        footer.addWidget(self._btn_next)
        root.addLayout(footer)

        self._controller.data_changed.connect(self.refresh)
        self.refresh()

    def _has_active_filters(self) -> bool:
        return bool(
            self._search_edit.text().strip()
            or self._status_cb.currentData() is not None
            or self._ns_cb.currentData() is not None
        )

    def _on_filter_changed(self) -> None:
        self._page = 0
        self.refresh()

    def _reset_filters(self) -> None:
        self._search_edit.clear()
        self._status_cb.setCurrentIndex(0)
        self._ns_cb.setCurrentIndex(0)
        self._page = 0
        self.refresh()

    def _on_empty_action(self) -> None:
        if self._has_active_filters():
            self._reset_filters()
        else:
            self.open_add_dialog()

    def _selected_record(self) -> PlatePermissionRecord | None:
        idxs = self._table.selectionModel().selectedRows()
        if not idxs:
            return None
        return self._model.row_at(idxs[0].row())

    def _update_row_actions(self) -> None:
        rec = self._selected_record()
        self._btn_edit.setEnabled(rec is not None)
        self._btn_deactivate.setEnabled(rec is not None and rec.enabled)
        self._btn_reactivate.setEnabled(rec is not None and not rec.enabled)

    def refresh(self) -> None:
        try:
            rows = self._controller.list_permissions(
                namespace=self._ns_cb.currentData(),
                search=self._search_edit.text().strip() or None,
                enabled=self._status_cb.currentData(),
                limit=self.PAGE_SIZE,
                offset=self._page * self.PAGE_SIZE,
            )
        except Exception as exc:
            # UIPERM-006: greška baze čuva prethodni prikaz i pokazuje trajni ErrorBanner
            self._error_banner.show_error(f"Greška čitanja dopuštenja iz baze: {exc}")
            return

        self._error_banner.clear_error()
        self._model.set_rows(rows)
        self._page_lbl.setText(
            t(
                f"Stranica {self._page + 1} (prikazano {len(rows)})",
                f"Page {self._page + 1} (showing {len(rows)})",
            )
        )
        self._btn_prev.setEnabled(self._page > 0)
        self._btn_next.setEnabled(len(rows) == self.PAGE_SIZE)

        if not rows and self._page == 0:
            if self._has_active_filters():
                self._empty_state.configure(
                    t("Nema pronađenih dopuštenja za zadane filtere", "No permissions match the active filters"),
                    t("Promijenite pojam pretrage ili poništite aktivne filtere.", "Adjust the search query or reset filters."),
                    t("Poništi filtere", "Reset filters"),
                )
            else:
                self._empty_state.configure(
                    t("Popis dopuštenja je prazan", "Allowlist is empty"),
                    t(
                        "Dodajte prvu registarsku oznaku kako bi sustav mogao odobravati prolazak.",
                        "Add your first license plate so the system can authorize passage.",
                    ),
                    t("+ Dodaj oznaku", "+ Add plate"),
                )
            self._stack.setCurrentWidget(self._empty_state)
        else:
            self._stack.setCurrentWidget(self._table)
        self._update_row_actions()

    def retranslate_ui(self) -> None:
        self._title_lbl.setText(t("Dopuštenja", "Permissions"))
        self._btn_add.setText(t("+ Dodaj oznaku", "+ Add plate"))
        self._search_edit.setPlaceholderText(
            t("Pretraži oznaku, vlasnika ili napomenu…", "Search plate, owner, or notes…")
        )
        self._status_cb.setItemText(0, t("Svi statusi", "All statuses"))
        self._status_cb.setItemText(1, t("Aktivna", "Active"))
        self._status_cb.setItemText(2, t("Deaktivirana", "Deactivated"))
        self._ns_cb.setItemText(0, t("Svi prostori", "All namespaces"))
        self._btn_reset_flt.setText(t("Poništi filtere", "Reset filters"))
        self._model.set_headers(
            [
                t("Oznaka", "Plate"),
                t("Ključ", "Key"),
                t("Prostor", "Namespace"),
                "Status",
                t("Smjerovi", "Directions"),
                t("Valjanost (Europe/Zagreb)", "Validity (Europe/Zagreb)"),
                t("Vlasnik / opis", "Owner / description"),
                "Rev.",
            ]
        )
        self._btn_edit.setText(t("Uredi odabranu", "Edit selected"))
        self._btn_deactivate.setText(t("Deaktiviraj pristup", "Deactivate access"))
        self._btn_reactivate.setText(t("Ponovno aktiviraj", "Reactivate"))
        self._btn_prev.setText(t("← Prethodna", "← Previous"))
        self._btn_next.setText(t("Sljedeća →", "Next →"))
        self._error_banner.retranslate_ui()
        self.refresh()

    def open_add_dialog(self, suggested_plate: str | None = None, profile: str | None = None) -> None:
        dlg = PermissionEditorDialog(
            suggested_plate=suggested_plate,
            default_profile=profile or self._controller.state.profile,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        vals = dlg.values()
        try:
            rec = self._controller.create_permission(
                vals["display_text"],
                profile=vals["profile"],
                display_text=vals["display_text"],
                owner_label=vals["owner_label"],
                notes=vals["notes"],
                valid_from_ms=vals["valid_from_ms"],
                valid_until_ms=vals["valid_until_ms"],
                entry_allowed=vals["entry_allowed"],
                exit_allowed=vals["exit_allowed"],
            )
            self.status_notice.emit(f"Dodano dopuštenje {rec.plate_key} (revizija v{rec.revision}).")
        except DuplicatePermissionError as exc:
            self._error_banner.show_error(
                f"{exc} Potražite postojeći zapis u tablici ako ga želite urediti ili ponovno aktivirati."
            )
        except (PermissionError, Exception) as exc:
            self._error_banner.show_error(f"Spremanje nije uspjelo: {exc}")
        finally:
            self._btn_add.setFocus()

    def _on_edit_selected(self) -> None:
        rec = self._selected_record()
        if rec is None:
            return
        dlg = PermissionEditorDialog(existing=rec, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        vals = dlg.values()
        try:
            updated = self._controller.update_permission(
                rec.id,
                display_text=vals["display_text"],
                owner_label=vals["owner_label"],
                notes=vals["notes"],
                valid_from_ms=vals["valid_from_ms"],
                valid_until_ms=vals["valid_until_ms"],
                entry_allowed=vals["entry_allowed"],
                exit_allowed=vals["exit_allowed"],
            )
            self.status_notice.emit(f"Ažurirano dopuštenje {updated.plate_key} (revizija v{updated.revision}).")
        except Exception as exc:
            self._error_banner.show_error(f"Ažuriranje nije uspjelo: {exc}")

    def _on_deactivate_selected(self) -> None:
        rec = self._selected_record()
        if rec is None:
            return
        try:
            updated = self._controller.deactivate_permission(rec.id)
            self.status_notice.emit(
                f"Pristup za {updated.plate_key} je deaktiviran (revizija v{updated.revision}); povijest je sačuvana."
            )
        except Exception as exc:
            self._error_banner.show_error(f"Deaktivacija nije uspjela: {exc}")

    def _on_reactivate_selected(self) -> None:
        rec = self._selected_record()
        if rec is None:
            return
        try:
            updated = self._controller.reactivate_permission(rec.id)
            self.status_notice.emit(
                f"Pristup za {updated.plate_key} je ponovno aktiviran (revizija v{updated.revision})."
            )
        except Exception as exc:
            self._error_banner.show_error(f"Reaktivacija nije uspjela: {exc}")

    def _prev_page(self) -> None:
        if self._page > 0:
            self._page -= 1
            self.refresh()

    def _next_page(self) -> None:
        self._page += 1
        self.refresh()
