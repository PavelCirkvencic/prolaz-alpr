"""Zajedničke UI komponente: status kartica, trajni error banner, prazno stanje i proširivi detalji (UIBASE-004)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from prolaz.domain.models import AccessStatus
from prolaz.ui.i18n import status_label, t, translate_runtime_message
from prolaz.ui.theme import (
    COLOR_ALLOWED,
    COLOR_ALLOWED_BG,
    COLOR_BORDER,
    COLOR_DENIED,
    COLOR_DENIED_BG,
    COLOR_NEUTRAL,
    COLOR_NEUTRAL_BG,
    COLOR_TEXT_SECONDARY,
    COLOR_WARNING,
    COLOR_WARNING_BG,
)

STATUS_STYLE_MAP: dict[AccessStatus, tuple[str, str, str]] = {
    # (ikonica/znak, boja teksta, boja podloge)
    AccessStatus.ALLOWED: ("✓", COLOR_ALLOWED, COLOR_ALLOWED_BG),
    AccessStatus.UNKNOWN: ("✕", COLOR_DENIED, COLOR_DENIED_BG),
    AccessStatus.BLOCKED: ("⊘", COLOR_DENIED, COLOR_DENIED_BG),
    AccessStatus.EXPIRED: ("⏱", COLOR_DENIED, COLOR_DENIED_BG),
    AccessStatus.SYSTEM_ERROR: ("⚠", COLOR_DENIED, COLOR_DENIED_BG),
    AccessStatus.STABILIZING: ("…", COLOR_WARNING, COLOR_WARNING_BG),
    AccessStatus.UNREADABLE: ("?", COLOR_WARNING, COLOR_WARNING_BG),
    AccessStatus.AMBIGUOUS: ("⇄", COLOR_WARNING, COLOR_WARNING_BG),
    AccessStatus.NO_PLATE: ("○", COLOR_NEUTRAL, COLOR_NEUTRAL_BG),
}


class StatusPanel(QFrame):
    """Prikazuje status pristupa uz ikonu, boju i prelamajući hrvatski razlog (nikad samo bojom)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        self._title_lbl = QLabel("○  Nema tablice u kadru", self)
        self._title_lbl.setWordWrap(True)
        self._title_lbl.setStyleSheet("font-size: 17px; font-weight: 700; background: transparent;")
        layout.addWidget(self._title_lbl)

        self._reason_lbl = QLabel("Usmjerite tablicu prema kameri ili učitajte sliku.", self)
        self._reason_lbl.setWordWrap(True)
        self._reason_lbl.setStyleSheet(f"font-size: 13px; color: {COLOR_TEXT_SECONDARY}; background: transparent;")
        layout.addWidget(self._reason_lbl)

        self._last_status: AccessStatus = AccessStatus.NO_PLATE
        self._last_reason: str = "Usmjerite tablicu prema kameri ili učitajte sliku."
        self.set_status(self._last_status, self._last_reason)

    def set_status(self, status: AccessStatus, reason_hr: str) -> None:
        self._last_status = status
        self._last_reason = reason_hr
        icon, fg, bg = STATUS_STYLE_MAP.get(status, ("○", COLOR_NEUTRAL, COLOR_NEUTRAL_BG))
        self.setStyleSheet(
            f"StatusPanel {{ background-color: {bg}; border: 1px solid {fg}; border-radius: 8px; }}"
        )
        self._title_lbl.setText(f"{icon}  {status_label(status)}")
        self._title_lbl.setStyleSheet(
            f"font-size: 17px; font-weight: 700; color: {fg}; background: transparent; border: none;"
        )
        self._reason_lbl.setText(translate_runtime_message(reason_hr))
        self._reason_lbl.setStyleSheet(
            f"font-size: 13px; color: {fg}; background: transparent; border: none;"
        )

    def retranslate_ui(self) -> None:
        self.set_status(self._last_status, self._last_reason)


class ErrorBanner(QFrame):
    """Trajni banner greške koji ne nestaje automatski prije nego ga korisnik pročita ili zatvori."""

    dismissed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            f"ErrorBanner {{ background-color: {COLOR_DENIED_BG}; border: 1px solid {COLOR_DENIED}; border-radius: 8px; }}"
        )
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(10)

        self._msg_lbl = QLabel("", self)
        self._msg_lbl.setWordWrap(True)
        self._msg_lbl.setStyleSheet(f"color: {COLOR_DENIED}; font-weight: 600; background: transparent;")
        row.addWidget(self._msg_lbl, stretch=1)

        self._btn_close = QPushButton(t("Zatvori", "Close"), self)
        self._btn_close.clicked.connect(self._on_dismiss)
        row.addWidget(self._btn_close)
        self.hide()

    def retranslate_ui(self) -> None:
        self._btn_close.setText(t("Zatvori", "Close"))

    def show_error(self, message: str) -> None:
        self._msg_lbl.setText(f"⚠  {message}")
        self.show()

    def clear_error(self) -> None:
        self._msg_lbl.setText("")
        self.hide()

    def _on_dismiss(self) -> None:
        self.clear_error()
        self.dismissed.emit()


class EmptyStateWidget(QFrame):
    """Jasno prazno stanje ili stanje bez rezultata pretrage s preporučenom radnjom."""

    action_triggered = Signal()

    def __init__(
        self,
        title: str,
        description: str,
        action_label: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(8)

        self._title = QLabel(title, self)
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title.setWordWrap(True)
        self._title.setStyleSheet("font-size: 16px; font-weight: 700; background: transparent;")
        layout.addWidget(self._title)

        self._desc = QLabel(description, self)
        self._desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._desc.setWordWrap(True)
        self._desc.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; background: transparent;")
        layout.addWidget(self._desc)

        self._btn = QPushButton(action_label or "", self)
        self._btn.setObjectName("PrimaryButton")
        self._btn.clicked.connect(self.action_triggered.emit)
        self._btn.setVisible(bool(action_label))
        layout.addWidget(self._btn, alignment=Qt.AlignmentFlag.AlignCenter)

    def configure(self, title: str, description: str, action_label: str | None = None) -> None:
        self._title.setText(title)
        self._desc.setText(description)
        if action_label:
            self._btn.setText(action_label)
            self._btn.show()
        else:
            self._btn.hide()


class CollapsibleSection(QWidget):
    """Proširiva sekcija za napredne tehničke detalje (SDD §16.9)."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._title = title
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        self._toggle = QPushButton(f"▸  {title}", self)
        self._toggle.setCheckable(True)
        self._toggle.setChecked(False)
        self._toggle.setStyleSheet(
            f"QPushButton {{ text-align: left; border: 1px solid {COLOR_BORDER}; background: #F8FAFC; }}"
        )
        self._toggle.toggled.connect(self._on_toggled)
        root.addWidget(self._toggle)

        self._content = QFrame(self)
        self._content.setObjectName("Card")
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(12, 10, 12, 10)
        self._content.hide()
        root.addWidget(self._content)

    @property
    def content_layout(self) -> QVBoxLayout:
        return self._content_layout

    def set_title(self, title: str) -> None:
        self._title = title
        self._toggle.setText(f"{'▾' if self._toggle.isChecked() else '▸'}  {self._title}")

    def _on_toggled(self, checked: bool) -> None:
        self._toggle.setText(f"{'▾' if checked else '▸'}  {self._title}")
        self._content.setVisible(checked)
