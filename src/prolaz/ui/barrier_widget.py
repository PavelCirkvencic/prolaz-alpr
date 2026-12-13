"""Vizualni widget softverskog simulatora rampe s trajnom oznakom SIMULACIJA (UILIVE-008, UIBASE-007)."""

from __future__ import annotations

import math

from PySide6.QtCore import QEasingCurve, QPointF, QVariantAnimation
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from prolaz.domain.models import BarrierState
from prolaz.ui.i18n import barrier_state_label, t, translate_runtime_message
from prolaz.ui.theme import (
    COLOR_ALLOWED,
    COLOR_DENIED,
    COLOR_NEUTRAL,
    COLOR_WARNING,
    MOTION_SETTINGS,
)


class _BarrierArmCanvas(QWidget):
    """Jednostavan grafički prikaz kraka simulirane rampe (0° zatvorena, 82° otvorena)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(74)
        self._angle_deg: float = 0.0
        self._state: BarrierState = BarrierState.CLOSED
        self._anim = QVariantAnimation(self)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._anim.valueChanged.connect(self._on_anim_val)

    def _on_anim_val(self, val) -> None:
        self._angle_deg = float(val)
        self.update()

    def set_barrier_state(self, state: BarrierState, duration_ms: int = 750) -> None:
        self._state = state
        target = {
            BarrierState.CLOSED: 0.0,
            BarrierState.OPENING: 82.0,
            BarrierState.OPEN: 82.0,
            BarrierState.CLOSING: 0.0,
            BarrierState.FAULT: 28.0,
        }[state]

        self._anim.stop()
        if MOTION_SETTINGS.reduced_motion or state in {BarrierState.OPEN, BarrierState.CLOSED, BarrierState.FAULT}:
            self._angle_deg = target
            self.update()
        else:
            self._anim.setStartValue(self._angle_deg)
            self._anim.setEndValue(target)
            self._anim.setDuration(max(100, int(duration_ms)))
            self._anim.start()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        base_x = 28.0
        base_y = h - 18.0

        # Tlo
        p.setPen(QPen(QColor("#CBD5E1"), 2))
        p.drawLine(8, int(base_y + 10), w - 8, int(base_y + 10))

        # Stupić rampe
        color_map = {
            BarrierState.CLOSED: COLOR_NEUTRAL,
            BarrierState.OPENING: COLOR_WARNING,
            BarrierState.OPEN: COLOR_ALLOWED,
            BarrierState.CLOSING: COLOR_WARNING,
            BarrierState.FAULT: COLOR_DENIED,
        }
        accent = QColor(color_map[self._state])
        p.setBrush(accent)
        p.setPen(QPen(QColor("#1E293B"), 1.5))
        p.drawRoundedRect(int(base_x - 10), int(base_y - 26), 20, 36, 4, 4)

        # Krak rampe
        arm_len = max(60.0, min(w - 58.0, 210.0))
        rad = math.radians(self._angle_deg)
        end_x = base_x + arm_len * math.cos(rad)
        end_y = base_y - 16.0 - arm_len * math.sin(rad)

        p.setPen(QPen(accent, 7))
        p.drawLine(QPointF(base_x, base_y - 16.0), QPointF(end_x, end_y))

        # Zglob
        p.setBrush(QColor("#FFFFFF"))
        p.setPen(QPen(QColor("#1E293B"), 2))
        p.drawEllipse(QPointF(base_x, base_y - 16.0), 5.0, 5.0)
        p.end()


class BarrierSimulatorWidget(QFrame):
    """Prikazuje stvarno stanje simulatora rampe, trajnu oznaku SIMULACIJA i detalj ciklusa."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(6)

        hdr = QHBoxLayout()
        self._title_lbl = QLabel(t("Rampa", "Barrier"), self)
        self._title_lbl.setStyleSheet("font-weight: 700; font-size: 14px; background: transparent;")
        hdr.addWidget(self._title_lbl)
        hdr.addStretch(1)
        self._sim_badge = QLabel(t("SIMULACIJA", "SIMULATION"), self)
        self._sim_badge.setObjectName("SimBadge")
        hdr.addWidget(self._sim_badge)
        root.addLayout(hdr)

        self._canvas = _BarrierArmCanvas(self)
        root.addWidget(self._canvas)

        self._last_state: BarrierState = BarrierState.CLOSED
        self._last_detail: str = "Čeka odobrenu oznaku i potvrdu otvaranja."

        self._state_lbl = QLabel(barrier_state_label(BarrierState.CLOSED), self)
        self._state_lbl.setWordWrap(True)
        self._state_lbl.setStyleSheet("font-weight: 600; background: transparent;")
        root.addWidget(self._state_lbl)

        self._detail_lbl = QLabel(translate_runtime_message(self._last_detail), self)
        self._detail_lbl.setObjectName("MutedLabel")
        self._detail_lbl.setWordWrap(True)
        root.addWidget(self._detail_lbl)

    def update_state(self, state: BarrierState, detail_hr: str, *, duration_ms: int = 750) -> None:
        self._last_state = state
        self._last_detail = detail_hr
        self._canvas.set_barrier_state(state, duration_ms=duration_ms)
        self._state_lbl.setText(barrier_state_label(state))
        self._detail_lbl.setText(translate_runtime_message(detail_hr))

    def retranslate_ui(self) -> None:
        self._title_lbl.setText(t("Rampa", "Barrier"))
        self._sim_badge.setText(t("SIMULACIJA", "SIMULATION"))
        self._state_lbl.setText(barrier_state_label(self._last_state))
        self._detail_lbl.setText(translate_runtime_message(self._last_detail))
