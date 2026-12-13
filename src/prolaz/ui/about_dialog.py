"""Dijalog O aplikaciji i obavijesti o licencama trećih strana (UISET-006, SDD §22.7)."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from prolaz import APP_DISPLAY_NAME, __version__
from prolaz.paths import resource_path
from prolaz.ui.i18n import t


class AboutDialog(QDialog):
    """Prikazuje stvarnu verziju, simulacijski opseg i sadržaj THIRD_PARTY_NOTICES.md."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        app_title = t(APP_DISPLAY_NAME, "Prolaz · ALPR Lab")
        self.setWindowTitle(t(f"O aplikaciji — {APP_DISPLAY_NAME}", f"About — {app_title}"))
        self.resize(680, 520)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        hdr = QLabel(t(f"{APP_DISPLAY_NAME}  (verzija {__version__})", f"{app_title}  (version {__version__})"), self)
        hdr.setStyleSheet("font-size: 18px; font-weight: 700;")
        root.addWidget(hdr)

        scope_lbl = QLabel(
            t(
                "Seminarski projekt iz kolegija Kognitivna informatika.\n"
                "• Lokalna Python / PySide6 / ONNX Runtime (CPU) / SQLite aplikacija.\n"
                "• Rampa je isključivo softverski simulator — ne upravlja stvarnim električnim hardverom "
                "i nije anti-spoofing sigurnosni sustav.\n"
                "• Licenca omotača (MIT) ne prenosi se automatski na težine modela ni istraživačke skupove slika.",
                "Local offline ALPR and simulated access-control desktop application.\n"
                "• Built with PySide6, ONNX Runtime (CPU), SQLite, and Python.\n"
                "• The barrier is strictly a software simulator — it does not control physical hardware "
                "and is not an anti-spoofing security system.\n"
                "• Wrapper licenses (MIT) do not automatically apply to downloaded model weights or research datasets.",
            ),
            self,
        )
        scope_lbl.setWordWrap(True)
        root.addWidget(scope_lbl)

        notices_box = QPlainTextEdit(self)
        notices_box.setReadOnly(True)
        notices_path = resource_path("THIRD_PARTY_NOTICES.md")
        if notices_path.exists():
            notices_box.setPlainText(notices_path.read_text(encoding="utf-8"))
        else:
            notices_box.setPlainText(
                t(
                    "Datoteka THIRD_PARTY_NOTICES.md nije pronađena u paketu.",
                    "THIRD_PARTY_NOTICES.md not found in bundle.",
                )
            )
        root.addWidget(notices_box, stretch=1)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        btns.button(QDialogButtonBox.StandardButton.Close).setText(t("Zatvori", "Close"))
        btns.rejected.connect(self.reject)
        btns.accepted.connect(self.accept)
        root.addWidget(btns)
