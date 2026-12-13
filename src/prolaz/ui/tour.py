"""Interaktivni Spotlight Product Tour overlay za PySide6/Qt Widgets.

Zatamnjuje i blago zamućuje ostatak prozora osim jasno izrezanog aktivnog elementa,
prikazuje stiliziranu karticu u skladu s temom aplikacije, podržava navigaciju tipkovnicom
(Esc, strelice, Enter), auto-scroll i smanjene animacije (reduced_motion).
"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QObject,
    QPoint,
    QRectF,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeyEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from prolaz.ui.i18n import is_english, t
from prolaz.ui.theme import (
    COLOR_BORDER,
    COLOR_PRIMARY,
    COLOR_SURFACE,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    MOTION_SETTINGS,
)
from prolaz.ui.tour_steps import DEFAULT_TOUR_STEPS, TourStep


def _blur_pixmap(pixmap: QPixmap, *, ksize: int = 11) -> QPixmap:
    """Primjenjuje suptilno Gaussian zamućenje na snimku pozadine prozora (brzo i bez flicker-a)."""
    if pixmap.isNull():
        return pixmap
    qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = qimg.width(), qimg.height()
    if w <= 0 or h <= 0:
        return pixmap
    bpl = qimg.bytesPerLine()
    ptr = qimg.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=h * bpl).reshape((h, bpl))
    rgba = arr[:, : w * 4].reshape((h, w, 4)).copy()
    k = max(3, int(ksize) | 1)
    blurred = cv2.GaussianBlur(rgba, (k, k), 0)
    out_img = QImage(blurred.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
    out_img.setDevicePixelRatio(pixmap.devicePixelRatio())
    return QPixmap.fromImage(out_img)


def find_widget_by_tour_id(root: QWidget, tour_id: str) -> QWidget | None:
    """Pronalazi ciljani widget prema stabilnom svojstvu `tour_id` (nikada prema krhkoj strukturi)."""
    if root.property("tour_id") == tour_id:
        return root
    for child in root.findChildren(QWidget):
        if child.property("tour_id") == tour_id:
            return child
    return None


def _ensure_widget_scrolled_into_view(target: QWidget) -> None:
    """Ako je ciljani widget unutar QScrollArea, automatski skrola do njega prije prikaza oblačića."""
    parent = target.parentWidget()
    while parent is not None:
        if isinstance(parent, QScrollArea):
            parent.ensureWidgetVisible(target, 24, 24)
        parent = parent.parentWidget()


class _TourPopoverCard(QFrame):
    """Prilagođena kartica s objašnjenjem koraka koja prati vizualnu temu aplikacije."""

    next_clicked = Signal()
    prev_clicked = Signal()
    skip_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TourPopover")
        self.setFixedWidth(368)
        self.setStyleSheet(
            f"""
            QFrame#TourPopover {{
                background-color: {COLOR_SURFACE};
                border: 1px solid {COLOR_BORDER};
                border-radius: 12px;
            }}
            """
        )
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(28)
        shadow.setOffset(0, 8)
        shadow.setColor(QColor(15, 23, 42, 95))
        self.setGraphicsEffect(shadow)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setSpacing(10)

        top = QHBoxLayout()
        top.setSpacing(8)
        self._progress_lbl = QLabel("Korak 1 od 6", self)
        self._progress_lbl.setStyleSheet(
            f"background-color: #E7F0FD; color: {COLOR_PRIMARY}; border: none; "
            f"border-radius: 6px; padding: 3px 9px; font-size: 12px; font-weight: 700;"
        )
        top.addWidget(self._progress_lbl)
        top.addStretch(1)

        self._btn_close = QPushButton("✕", self)
        self._btn_close.setToolTip("Zatvori vodič (Esc)")
        self._btn_close.setFixedSize(28, 28)
        self._btn_close.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {COLOR_TEXT_SECONDARY}; "
            f"font-size: 14px; font-weight: 700; padding: 0; }}"
            f"QPushButton:hover {{ background: #F1F5F9; border-radius: 6px; color: {COLOR_TEXT_PRIMARY}; }}"
        )
        self._btn_close.clicked.connect(self.skip_clicked)
        top.addWidget(self._btn_close)
        lay.addLayout(top)

        self._title_lbl = QLabel("", self)
        self._title_lbl.setWordWrap(True)
        self._title_lbl.setStyleSheet(
            f"font-size: 16px; font-weight: 700; color: {COLOR_TEXT_PRIMARY}; background: transparent; border: none;"
        )
        lay.addWidget(self._title_lbl)

        self._body_lbl = QLabel("", self)
        self._body_lbl.setWordWrap(True)
        self._body_lbl.setStyleSheet(
            f"font-size: 13px; color: {COLOR_TEXT_SECONDARY}; background: transparent; border: none; line-height: 1.4;"
        )
        lay.addWidget(self._body_lbl)

        self._dots_lbl = QLabel("", self)
        self._dots_lbl.setStyleSheet(
            f"font-size: 11px; color: {COLOR_PRIMARY}; background: transparent; border: none; letter-spacing: 3px;"
        )
        lay.addWidget(self._dots_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._btn_skip = QPushButton("Preskoči", self)
        self._btn_skip.setFlat(True)
        self._btn_skip.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {COLOR_TEXT_SECONDARY}; "
            f"font-weight: 600; padding: 6px 8px; }}"
            f"QPushButton:hover {{ color: {COLOR_TEXT_PRIMARY}; }}"
        )
        self._btn_skip.clicked.connect(self.skip_clicked)
        btn_row.addWidget(self._btn_skip)

        btn_row.addStretch(1)

        self._btn_prev = QPushButton("Natrag", self)
        self._btn_prev.clicked.connect(self.prev_clicked)
        btn_row.addWidget(self._btn_prev)

        self._btn_next = QPushButton("Dalje →", self)
        self._btn_next.setObjectName("PrimaryButton")
        self._btn_next.clicked.connect(self.next_clicked)
        btn_row.addWidget(self._btn_next)
        lay.addLayout(btn_row)

        self._hint_lbl = QLabel(t("Tipke: ← / → za korake · Esc za izlaz", "Keys: ← / → for steps · Esc to exit"), self)
        self._hint_lbl.setStyleSheet(
            f"font-size: 11px; color: {COLOR_TEXT_SECONDARY}; background: transparent; border: none;"
        )
        lay.addWidget(self._hint_lbl)

    def update_step(self, index: int, total: int, title_text: str, body_text: str) -> None:
        self._progress_lbl.setText(t(f"Korak {index + 1} od {total}", f"Step {index + 1} of {total}"))
        self._btn_close.setToolTip(t("Zatvori vodič (Esc)", "Close guide (Esc)"))
        self._btn_skip.setText(t("Preskoči", "Skip"))
        self._btn_prev.setText(t("Natrag", "Back"))
        self._hint_lbl.setText(t("Tipke: ← / → za korake · Esc za izlaz", "Keys: ← / → for steps · Esc to exit"))
        self._title_lbl.setText(title_text)
        self._body_lbl.setText(body_text)
        dots = "".join("●" if i == index else "○" for i in range(total))
        self._dots_lbl.setText(dots)
        self._btn_prev.setVisible(index > 0)
        self._btn_next.setText(
            t("Završi ✓", "Finish ✓") if index == total - 1 else t("Dalje →", "Next →")
        )
        self.adjustSize()


class SpotlightTourOverlay(QWidget):
    """Spotlight + blagi blur overlay preko glavnog prozora bez ovisnosti o web/JS tehnologijama."""

    tour_finished = Signal(bool)  # True = dovršeno do kraja, False = preskočeno

    def __init__(
        self,
        main_window: QMainWindow,
        *,
        steps: tuple[TourStep, ...] = DEFAULT_TOUR_STEPS,
        section_switcher=None,
        sub_tab_switcher=None,
    ) -> None:
        super().__init__(main_window)
        self._main_window = main_window
        self._default_steps = list(steps)
        self._steps = list(steps)
        self._section_switcher = section_switcher
        self._sub_tab_switcher = sub_tab_switcher
        self._active_steps: list[TourStep] = []
        self._active_tour_id: str = "main"
        self._last_finished_tour_id: str = "main"
        self._restore_section_on_finish: bool = True
        self._current_idx: int = -1
        self._spotlight_rect = QRectF()
        self._blurred_backdrop: QPixmap | None = None
        self._previous_section: int | None = None
        self._anim: QVariantAnimation | None = None

        self.setObjectName("SpotlightTourOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.hide()

        self._popover = _TourPopoverCard(self)
        self._popover.next_clicked.connect(self.next_step)
        self._popover.prev_clicked.connect(self.prev_step)
        self._popover.skip_clicked.connect(lambda: self.finish(completed=False))

        main_window.installEventFilter(self)

    @property
    def is_active(self) -> bool:
        return self.isVisible() and self._current_idx >= 0

    @property
    def current_step_index(self) -> int:
        return self._current_idx

    @property
    def total_steps(self) -> int:
        return len(self._active_steps)

    @property
    def active_tour_id(self) -> str:
        return self._active_tour_id

    @property
    def last_finished_tour_id(self) -> str:
        return self._last_finished_tour_id

    @property
    def spotlight_rect(self) -> QRectF:
        return QRectF(self._spotlight_rect)

    @property
    def popover_geometry(self) -> QRectF:
        return QRectF(self._popover.geometry())

    def start(
        self,
        steps: tuple[TourStep, ...] | None = None,
        *,
        tour_id: str = "main",
        restore_section_on_finish: bool = True,
    ) -> bool:
        """Pokreće vodič od prvog valjanog koraka (preskače korake čiji cilj ne postoji)."""
        chosen_steps = list(steps) if steps is not None else list(self._default_steps)
        if not chosen_steps:
            return False
        if self._anim is not None:
            self._anim.stop()
            self._anim = None
        if hasattr(self._main_window, "current_section_index"):
            self._previous_section = self._main_window.current_section_index()
        self._steps = chosen_steps
        self._active_tour_id = tour_id
        self._restore_section_on_finish = bool(restore_section_on_finish)
        self._spotlight_rect = QRectF()
        self._active_steps = [
            s for s in self._steps if find_widget_by_tour_id(self._main_window, s.target_tour_id) is not None
        ]
        if not self._active_steps:
            return False

        self.setGeometry(self._main_window.rect())
        self.raise_()
        self._current_idx = 0
        self._apply_current_step(animate=False)
        self.show()
        self.setFocus(Qt.FocusReason.PopupFocusReason)
        return True

    def next_step(self) -> None:
        if not self.is_active:
            return
        if self._current_idx + 1 >= len(self._active_steps):
            self.finish(completed=True)
            return
        self._current_idx += 1
        self._apply_current_step(animate=not MOTION_SETTINGS.reduced_motion)

    def prev_step(self) -> None:
        if not self.is_active or self._current_idx <= 0:
            return
        self._current_idx -= 1
        self._apply_current_step(animate=not MOTION_SETTINGS.reduced_motion)

    def finish(self, *, completed: bool) -> None:
        if self._anim is not None:
            self._anim.stop()
            self._anim = None
        finished_id = self._active_tour_id
        self._last_finished_tour_id = finished_id
        self.hide()
        self._blurred_backdrop = None
        self._current_idx = -1
        # Vrati korisnika na prethodni zaslon samo kad je to zatraženo (npr. za glavni vodič)
        if self._restore_section_on_finish and self._section_switcher is not None:
            self._section_switcher(0 if self._previous_section is None else self._previous_section)
        elif finished_id == "events" and self._sub_tab_switcher is not None:
            self._sub_tab_switcher(2, 0)
        self.tour_finished.emit(completed)

    def _compute_target_rect(self, step: TourStep) -> QRectF | None:
        target = find_widget_by_tour_id(self._main_window, step.target_tour_id)
        if target is None or not target.isVisible():
            return None
        _ensure_widget_scrolled_into_view(target)
        top_left: QPoint = target.mapTo(self._main_window, QPoint(0, 0))
        rect = QRectF(
            float(top_left.x() - step.padding_px),
            float(top_left.y() - step.padding_px),
            float(target.width() + 2 * step.padding_px),
            float(target.height() + 2 * step.padding_px),
        )
        # Ograniči na vidljivu površinu prozora
        bounds = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        return rect.intersected(bounds)

    def _capture_blurred_backdrop(self) -> None:
        """Snima trenutačni prikaz glavnog prozora bez overlay-a i stvara suptilni blur efekt."""
        was_visible = self.isVisible()
        if was_visible:
            self.hide()
        snap = self._main_window.grab()
        self._blurred_backdrop = _blur_pixmap(snap, ksize=9)
        if was_visible:
            self.show()
            self.raise_()

    def _apply_current_step(self, *, animate: bool) -> None:
        if not (0 <= self._current_idx < len(self._active_steps)):
            return
        step = self._active_steps[self._current_idx]
        if self._section_switcher is not None:
            self._section_switcher(step.section_index)
        if step.sub_tab_index is not None and self._sub_tab_switcher is not None:
            self._sub_tab_switcher(step.section_index, step.sub_tab_index)

        # Ažuriraj layout nakon promjene sekcije pa snimi zamućenu pozadinu
        self.setGeometry(self._main_window.rect())
        self._main_window.layout().activate() if self._main_window.layout() else None

        target_rect = self._compute_target_rect(step)
        if target_rect is None or target_rect.isEmpty():
            # Ako je ciljani element skriven, preskoči korak bez rušenja
            if self._current_idx + 1 < len(self._active_steps):
                self._current_idx += 1
                self._apply_current_step(animate=False)
            else:
                self.finish(completed=True)
            return

        self._capture_blurred_backdrop()
        step_title = (step.title_en or step.title_hr) if is_english() else step.title_hr
        step_body = (step.body_en or step.body_hr) if is_english() else step.body_hr
        self._popover.update_step(
            self._current_idx,
            len(self._active_steps),
            step_title,
            step_body,
        )

        start_rect = QRectF(self._spotlight_rect) if (animate and not self._spotlight_rect.isEmpty()) else target_rect
        if animate and start_rect != target_rect:
            if self._anim is not None:
                self._anim.stop()
            anim = QVariantAnimation(self)
            anim.setDuration(220)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            anim.setStartValue(start_rect)
            anim.setEndValue(target_rect)
            anim.valueChanged.connect(self._on_anim_rect)
            self._anim = anim
            anim.start()
        else:
            self._spotlight_rect = target_rect

        self._position_popover(target_rect, preferred_side=step.preferred_side)
        self.update()
        self.setFocus(Qt.FocusReason.PopupFocusReason)

    def _on_anim_rect(self, value: QRectF) -> None:
        self._spotlight_rect = QRectF(value)
        self.update()

    def _position_popover(self, target: QRectF, *, preferred_side: str) -> None:
        """Pametno postavlja oblačić uz fokusirani element i strogo ga zadržava unutar viewporta."""
        self._popover.adjustSize()
        pw = self._popover.width()
        ph = self._popover.height()
        vw = self.width()
        vh = self.height()
        gap = 16
        margin = 16

        candidates = {
            "right": (target.right() + gap, target.center().y() - ph / 2),
            "left": (target.left() - gap - pw, target.center().y() - ph / 2),
            "bottom": (target.center().x() - pw / 2, target.bottom() + gap),
            "top": (target.center().x() - pw / 2, target.top() - gap - ph),
        }
        order = (
            [preferred_side, "right", "left", "bottom", "top"]
            if preferred_side in candidates
            else ["right", "left", "bottom", "top"]
        )

        chosen_x: float | None = None
        chosen_y: float | None = None
        for side in order:
            cx, cy = candidates[side]
            fits_x = margin <= cx and cx + pw <= vw - margin
            fits_y = margin <= cy and cy + ph <= vh - margin
            if fits_x and fits_y:
                chosen_x, chosen_y = cx, cy
                break

        if chosen_x is None or chosen_y is None:
            # Fallback: odaberi stranu s najviše slobodnog prostora i strogo ukloni izlazak iz viewporta
            cx, cy = candidates.get(preferred_side, candidates["bottom"])
            chosen_x = max(margin, min(cx, vw - pw - margin))
            chosen_y = max(margin, min(cy, vh - ph - margin))
            # Ako prekriva metu, probaj suprotnu stranu ili donji desni kut
            pop_rect = QRectF(chosen_x, chosen_y, pw, ph)
            if pop_rect.intersects(target):
                if target.left() > pw + 2 * margin:
                    chosen_x = max(margin, target.left() - gap - pw)
                elif vw - target.right() > pw + 2 * margin:
                    chosen_x = min(vw - pw - margin, target.right() + gap)
                elif vh - target.bottom() > ph + 2 * margin:
                    chosen_y = min(vh - ph - margin, target.bottom() + gap)
                elif target.top() > ph + 2 * margin:
                    chosen_y = max(margin, target.top() - gap - ph)

        final_x = int(max(margin, min(chosen_x, vw - pw - margin)))
        final_y = int(max(margin, min(chosen_y, vh - ph - margin)))
        self._popover.move(final_x, final_y)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        full_rect = QRectF(self.rect())
        overlay_path = QPainterPath()
        overlay_path.addRect(full_rect)
        if not self._spotlight_rect.isEmpty():
            cutout = QPainterPath()
            cutout.addRoundedRect(self._spotlight_rect, 10.0, 10.0)
            overlay_path = overlay_path.subtracted(cutout)

        # 1. Zamućena pozadina samo izvan spotlight izreza (aktivni element ostaje 100 % oštar!)
        if self._blurred_backdrop is not None and not self._blurred_backdrop.isNull():
            painter.save()
            painter.setClipPath(overlay_path)
            painter.drawPixmap(0, 0, self._blurred_backdrop)
            painter.restore()

        # 2. Tamni poluprozirni sloj rgba(15, 23, 42, 0.62) izvan izreza
        painter.fillPath(overlay_path, QColor(15, 23, 42, 160))

        # 3. Jasan fokusni obrub oko aktivnog elementa
        if not self._spotlight_rect.isEmpty():
            painter.setPen(QPen(QColor("#38BDF8"), 2.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(self._spotlight_rect, 10.0, 10.0)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.finish(completed=False)
            event.accept()
            return
        if key in (Qt.Key.Key_Right, Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.next_step()
            event.accept()
            return
        if key == Qt.Key.Key_Left:
            self.prev_step()
            event.accept()
            return
        super().keyPressEvent(event)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is self._main_window and self.is_active and event.type() == QEvent.Type.Resize:
            self.setGeometry(self._main_window.rect())
            QTimer.singleShot(0, lambda: self._apply_current_step(animate=False))
        return super().eventFilter(watched, event)
