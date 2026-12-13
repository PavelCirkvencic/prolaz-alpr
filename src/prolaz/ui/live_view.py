"""Glavni zaslon Uživo: 16:9 kamera, ROI uređivanje, pločica oznake, rampa i prolazak (UILIVE-001..014)."""

from __future__ import annotations

from pathlib import Path

import cv2
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from prolaz.controller import ProlazController
from prolaz.domain.models import (
    AccessStatus,
    BarrierState,
    Direction,
    FramePacket,
    PlateObservation,
)
from prolaz.ui.barrier_widget import BarrierSimulatorWidget
from prolaz.ui.components import CollapsibleSection, ErrorBanner, StatusPanel
from prolaz.ui.formatting import format_score_hr, format_utc_ms_local
from prolaz.ui.i18n import direction_label, status_label, t, translate_runtime_message
from prolaz.ui.image_utils import bgr_to_qimage
from prolaz.ui.table_models import ColumnSpec, RecordTableModel
from prolaz.ui.theme import (
    COLOR_ALLOWED,
    COLOR_PRIMARY,
    COLOR_SURFACE,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    COLOR_VIDEO_BG,
    system_mono_font,
)
from prolaz.ui.view_state import ViewState
from prolaz.vision.devices import enumerate_camera_devices
from prolaz.vision.geometry import DEFAULT_DEMO_ROI, DisplayTransform, NormalizedROI


class VideoCanvasWidget(QWidget):
    """Tamni 16:9 prikaz kadra s očuvanim omjerom, bbox/ROI crtežom i drag uređivanjem ROI-a (UILIVE-001, 002, 012)."""

    roi_changed = Signal(object)  # NormalizedROI

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 280)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

        self._qimage: QImage | None = None
        self._preview_frame_bgr = None
        self._frame_w: int = 0
        self._frame_h: int = 0
        self._observations: tuple[PlateObservation, ...] = ()
        self._status: AccessStatus = AccessStatus.NO_PLATE
        self._mirror_x: bool = False
        self._roi_enabled: bool = True
        self._roi: NormalizedROI | None = DEFAULT_DEMO_ROI
        self._source_badge_text: str | None = None
        self._placeholder_text: str = "Odaberite kameru i pokrenite prepoznavanje ili učitajte sliku."

        self._roi_edit_mode: bool = False
        self._drag_start: QPointF | None = None
        self._drag_current: QPointF | None = None

    def set_frame(
        self,
        frame: FramePacket,
        observations: tuple[PlateObservation, ...],
        *,
        mirror_x: bool,
    ) -> None:
        self._preview_frame_bgr = frame.image_bgr
        self._frame_w = frame.width
        self._frame_h = frame.height
        self._observations = observations
        self._mirror_x = mirror_x
        self._prepare_preview_image()
        self.update()

    def _prepare_preview_image(self) -> None:
        if self._preview_frame_bgr is None:
            return
        tf = self._current_transform()
        if tf is None:
            return
        dpr = self.devicePixelRatioF()
        target = (max(1, round(self._frame_w * tf.scale * dpr)),
                  max(1, round(self._frame_h * tf.scale * dpr)))
        image = self._preview_frame_bgr
        if (image.shape[1], image.shape[0]) != target:
            interpolation = cv2.INTER_AREA if target[0] < image.shape[1] else cv2.INTER_LINEAR
            image = cv2.resize(image, target, interpolation=interpolation)
        self._qimage = bgr_to_qimage(image, mirror_x=self._mirror_x)
        self._qimage.setDevicePixelRatio(dpr)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._prepare_preview_image()

    def set_observations(
        self,
        observations: tuple[PlateObservation, ...],
        status: AccessStatus | None = None,
    ) -> None:
        """Ažurira samo okvir detekcije bez prepisivanja novijeg 30 FPS video kadra."""
        self._observations = observations
        if status is not None:
            self._status = status
        self.update()

    def set_overlay_settings(
        self,
        *,
        mirror_x: bool,
        roi_enabled: bool,
        roi: NormalizedROI | None,
        source_badge_text: str | None = None,
        status: AccessStatus | None = None,
    ) -> None:
        mirror_changed = self._mirror_x != mirror_x
        self._mirror_x = mirror_x
        if mirror_changed:
            self._prepare_preview_image()
        self._roi_enabled = roi_enabled
        self._roi = roi
        self._source_badge_text = source_badge_text
        if status is not None:
            self._status = status
        self.update()

    def set_roi_edit_mode(self, enabled: bool) -> None:
        self._roi_edit_mode = bool(enabled)
        self._drag_start = None
        self._drag_current = None
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)
        self.update()

    def _current_transform(self) -> DisplayTransform | None:
        if self._frame_w <= 0 or self._frame_h <= 0:
            return None
        return DisplayTransform(
            frame_width=self._frame_w,
            frame_height=self._frame_h,
            canvas_width=self.width(),
            canvas_height=self.height(),
            mirror_x=self._mirror_x,
        )

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._roi_edit_mode and event.button() == Qt.MouseButton.LeftButton and self._frame_w > 0:
            self._drag_start = event.position()
            self._drag_current = event.position()
            self.update()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._roi_edit_mode and self._drag_start is not None:
            self._drag_current = event.position()
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._roi_edit_mode and self._drag_start is not None and self._drag_current is not None:
            tf = self._current_transform()
            if tf is not None:
                p1, p2 = self._drag_start, event.position()
                disp_box = (min(p1.x(), p2.x()), min(p1.y(), p2.y()), max(p1.x(), p2.x()), max(p1.y(), p2.y()))
                fx1, fy1, fx2, fy2 = tf.display_to_frame_bbox(disp_box)
                if (fx2 - fx1) >= 20 and (fy2 - fy1) >= 12:
                    try:
                        new_roi = NormalizedROI.from_frame_xyxy((fx1, fy1, fx2, fy2), self._frame_w, self._frame_h)
                        self._roi = new_roi
                        self.roi_changed.emit(new_roi)
                    except ValueError:
                        pass
            self._drag_start = None
            self._drag_current = None
            self._roi_edit_mode = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(COLOR_VIDEO_BG))

        if self._qimage is None or self._frame_w <= 0 or self._frame_h <= 0:
            p.setPen(QColor("#CBD5E1"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._placeholder_text)
            p.end()
            return

        tf = self._current_transform()
        assert tf is not None
        # Preview was scaled by OpenCV (which releases the GIL) to backing pixels.
        # Paint 1:1 instead of holding the Python GIL during Qt's raster scaling.
        p.drawImage(QPointF(tf.offset_x, tf.offset_y), self._qimage)

        # Aktivni ROI okvir (isprekidani plavi pravokutnik)
        if self._roi_enabled and self._roi is not None:
            rx1, ry1, rx2, ry2 = self._roi.to_frame_xyxy(self._frame_w, self._frame_h)
            dx1, dy1, dx2, dy2 = tf.frame_to_display_bbox((rx1, ry1, rx2, ry2))
            roi_pen = QPen(QColor("#60A5FA"), 2, Qt.PenStyle.DashLine)
            p.setPen(roi_pen)
            p.drawRect(QRectF(dx1, dy1, dx2 - dx1, dy2 - dy1))

        # Trenutne detekcije (nacrtane iz već dobivenih rezultata, NIKADA novim pozivom enginea!)
        for obs in self._observations:
            dx1, dy1, dx2, dy2 = tf.frame_to_display_bbox(obs.bbox_xyxy)
            if self._status == AccessStatus.ALLOWED and obs.valid_format:
                color = QColor("#22C55E")
            elif self._status in {AccessStatus.UNKNOWN, AccessStatus.BLOCKED, AccessStatus.EXPIRED} and obs.valid_format:
                color = QColor("#EF4444")
            elif obs.valid_format:
                color = QColor("#0EA5E9")
            else:
                color = QColor("#F59E0B")
            p.setPen(QPen(color, 3))
            p.drawRect(QRectF(dx1, dy1, dx2 - dx1, dy2 - dy1))
            label = obs.normalized_key or obs.raw_text or "?"
            pill_w = max(84.0, len(label) * 9.5 + 16)
            pill_y = max(0.0, dy1 - 24)
            p.fillRect(QRectF(dx1, pill_y, pill_w, 22), QColor(15, 23, 42, 220))
            p.setPen(QColor("#FFFFFF"))
            p.drawText(QPointF(dx1 + 7, pill_y + 15), label)

        # Drag pravokutnik pri uređivanju ROI-a
        if self._roi_edit_mode and self._drag_start is not None and self._drag_current is not None:
            r = QRectF(self._drag_start, self._drag_current).normalized()
            p.setPen(QPen(QColor("#38BDF8"), 2))
            p.setBrush(QColor(56, 189, 248, 40))
            p.drawRect(r)

        # Trajna oznaka kad izvor nije kamera uživo (SDD §16.5)
        if self._source_badge_text:
            badge_rect = QRectF(14, 14, 195, 28)
            p.fillRect(badge_rect, QColor(180, 35, 24, 220))
            p.setPen(QColor("#FFFFFF"))
            p.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, self._source_badge_text)

        p.end()


class LiveView(QWidget):
    """Glavni zaslon Uživo sa 16:9 kamerom, velikom pločicom oznake, statusom, rampom i nedavnim događajima."""

    request_add_permission = Signal(str, str)  # (predložena oznaka, aktivni profil) za UNKNOWN (UILIVE-010)
    status_notice = Signal(str)

    def __init__(self, controller: ProlazController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._controller = controller

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        self._error_banner = ErrorBanner(self)
        root.addWidget(self._error_banner)

        # Gornja traka kontrola izvora i smjera (UILIVE-003, UILIVE-004)
        ctrl_container = QWidget(self)
        ctrl_container.setProperty("tour_id", "live-controls-bar")
        ctrl_bar = QHBoxLayout(ctrl_container)
        ctrl_bar.setContentsMargins(0, 0, 0, 0)
        ctrl_bar.setSpacing(8)

        self._camera_cb = QComboBox(self)
        self._camera_raw_labels: list[str] = []
        for opt in enumerate_camera_devices(max_indices=3, probe_opencv=False):
            self._camera_raw_labels.append(opt.display_label)
            self._camera_cb.addItem(translate_runtime_message(opt.display_label), opt.index)
        ctrl_bar.addWidget(self._camera_cb, stretch=2)

        self._btn_start_cam = QPushButton(t("Pokreni kameru", "Start camera"), self)
        self._btn_start_cam.setObjectName("PrimaryButton")
        self._btn_start_cam.clicked.connect(self._on_start_camera)
        ctrl_bar.addWidget(self._btn_start_cam)

        self._btn_stop = QPushButton(t("Zaustavi", "Stop"), self)
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._controller.stop_source)
        ctrl_bar.addWidget(self._btn_stop)

        self._btn_open_img = QPushButton(t("Učitaj sliku…", "Open image…"), self)
        self._btn_open_img.clicked.connect(self._on_open_image)
        ctrl_bar.addWidget(self._btn_open_img)

        self._btn_open_vid = QPushButton(t("Učitaj video…", "Open video…"), self)
        self._btn_open_vid.clicked.connect(self._on_open_video)
        ctrl_bar.addWidget(self._btn_open_vid)

        ctrl_bar.addSpacing(10)

        # Jasni ULAZ | IZLAZ prekidač (UILIVE-004)
        self._dir_group = QButtonGroup(self)
        self._dir_group.setExclusive(True)
        self._btn_entry = QPushButton(t("ULAZ", "ENTRY"), self)
        self._btn_entry.setObjectName("DirectionToggle")
        self._btn_entry.setCheckable(True)
        self._btn_entry.setChecked(True)
        self._btn_exit = QPushButton(t("IZLAZ", "EXIT"), self)
        self._btn_exit.setObjectName("DirectionToggle")
        self._btn_exit.setCheckable(True)
        self._dir_group.addButton(self._btn_entry)
        self._dir_group.addButton(self._btn_exit)
        self._btn_entry.toggled.connect(lambda checked: self._controller.set_direction(Direction.ENTRY) if checked else None)
        self._btn_exit.toggled.connect(lambda checked: self._controller.set_direction(Direction.EXIT) if checked else None)
        ctrl_bar.addWidget(self._btn_entry)
        ctrl_bar.addWidget(self._btn_exit)

        root.addWidget(ctrl_container)

        # Glavni prilagodljivi splitter: lijevo video + nedavni događaji, desno kartica odluke i rampe
        main_split = QSplitter(Qt.Orientation.Horizontal, self)
        main_split.setChildrenCollapsible(False)

        # Lijevi stupac: video + ROI traka + kratki dnevnik
        left_panel = QWidget(self)
        left_lay = QVBoxLayout(left_panel)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.setSpacing(8)

        self._video = VideoCanvasWidget(self)
        self._video.setProperty("tour_id", "live-video-canvas")
        self._video.roi_changed.connect(self._on_roi_dragged)
        left_lay.addWidget(self._video, stretch=5)

        # Traka za ROI i zrcaljenje prikaza (UILIVE-012)
        roi_bar = QHBoxLayout()
        self._chk_roi = QCheckBox(t("Aktivni ROI (80 % × 65 %)", "Active ROI (80% × 65%)"), self)
        self._chk_roi.setChecked(True)
        self._chk_roi.toggled.connect(lambda on: self._controller.set_roi(on))
        roi_bar.addWidget(self._chk_roi)

        self._btn_edit_roi = QPushButton(t("Označi ROI mišem", "Draw ROI"), self)
        self._btn_edit_roi.clicked.connect(lambda: self._video.set_roi_edit_mode(True))
        roi_bar.addWidget(self._btn_edit_roi)

        self._btn_reset_roi = QPushButton(t("Resetiraj ROI", "Reset ROI"), self)
        self._btn_reset_roi.clicked.connect(lambda: self._controller.set_roi(True, DEFAULT_DEMO_ROI))
        roi_bar.addWidget(self._btn_reset_roi)

        roi_bar.addSpacing(8)
        self._prof_lbl = QLabel(t("Profil:", "Profile:"), self)
        self._prof_lbl.setObjectName("MutedLabel")
        roi_bar.addWidget(self._prof_lbl)
        self._live_profile_cb = QComboBox(self)
        self._live_profile_cb.setToolTip(
            "Profil formata oznake. Model čita ASCII; dijakritici se pri ručnom unosu preslikavaju. "
            "Prihvaćen format ne jamči točno očitanje svake tablice."
        )
        self._live_profile_cb.addItem(t("Opći latinični (ASCII)", "General Latin (ASCII)"), "LATIN_GENERAL")
        self._live_profile_cb.addItem(t("HR sva područja (34)", "HR all regions (34)"), "HR_ALL")
        self._live_profile_cb.addItem(t("HR demo (5 gradova)", "HR demo (5 cities)"), "HR_DEMO")
        idx_prof = self._live_profile_cb.findData(self._controller.state.profile)
        if idx_prof >= 0:
            self._live_profile_cb.setCurrentIndex(idx_prof)
        self._live_profile_cb.currentIndexChanged.connect(self._on_live_profile_changed)
        roi_bar.addWidget(self._live_profile_cb)

        roi_bar.addStretch(1)
        self._guidance_lbl = QLabel("", self)
        self._guidance_lbl.setStyleSheet(f"color: {COLOR_PRIMARY}; font-weight: 600;")
        roi_bar.addWidget(self._guidance_lbl)
        left_lay.addLayout(roi_bar)

        # Kratki stvarni dnevnik nedavnih događaja (UILIVE-011)
        self._rec_lbl = QLabel(t("Nedavni događaji (iz SQLite dnevnika)", "Recent events (SQLite log)"), self)
        self._rec_lbl.setStyleSheet("font-weight: 700; font-size: 13px;")
        left_lay.addWidget(self._rec_lbl)

        self._recent_model = RecordTableModel(
            [
                ColumnSpec(t("Vrijeme", "Time"), lambda r: format_utc_ms_local(r.occurred_at_ms, include_tz=False)),
                ColumnSpec(t("Oznaka", "Plate"), lambda r: r.plate_key or "—"),
                ColumnSpec(t("Smjer", "Direction"), lambda r: direction_label(r.direction)),
                ColumnSpec(t("Ishod", "Outcome"), lambda r: r.decision),
                ColumnSpec(t("Razlog", "Reason"), lambda r: r.reason),
            ],
            parent=self,
        )
        self._recent_table = QTableView(self)
        self._recent_table.setModel(self._recent_model)
        self._recent_table.setMaximumHeight(165)
        self._recent_table.verticalHeader().setVisible(False)
        self._recent_table.setAlternatingRowColors(True)
        self._recent_table.horizontalHeader().setStretchLastSection(True)
        self._recent_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        left_lay.addWidget(self._recent_table, stretch=2)

        main_split.addWidget(left_panel)

        # Desni stupac u ScrollArea da se nikad ništa ne reže ni na 1280×800!
        right_scroll = QScrollArea(self)
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setMinimumWidth(372)

        right_panel = QWidget(self)
        right_lay = QVBoxLayout(right_panel)
        right_lay.setContentsMargins(6, 0, 12, 0)
        right_lay.setSpacing(10)

        # Blok očitane oznake i statusa pristupa (označen stabilnim tour_id-om za Spotlight vodič)
        decision_block = QWidget(self)
        decision_block.setProperty("tour_id", "live-decision-block")
        decision_lay = QVBoxLayout(decision_block)
        decision_lay.setContentsMargins(0, 0, 0, 0)
        decision_lay.setSpacing(10)

        # Velika bijela pločica očitane oznake (SDD §16.3, UILIVE-005)
        plate_card = QFrame(decision_block)
        plate_card.setObjectName("Card")
        plate_lay = QVBoxLayout(plate_card)
        plate_lay.setContentsMargins(14, 12, 14, 12)
        plate_lay.setSpacing(6)

        self._plate_cap_lbl = QLabel(t("OČITANA OZNAKA", "DETECTED PLATE"), plate_card)
        self._plate_cap_lbl.setObjectName("MutedLabel")
        plate_lay.addWidget(self._plate_cap_lbl)

        self._plate_box = QLabel("— — —", plate_card)
        self._plate_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._plate_box.setFont(system_mono_font(34, bold=True))
        self._plate_box.setMinimumHeight(68)
        self._plate_box.setStyleSheet(
            f"background-color: {COLOR_SURFACE}; color: {COLOR_TEXT_PRIMARY}; "
            f"border: 2px solid #1E293B; border-radius: 8px; padding: 6px 10px;"
        )
        plate_lay.addWidget(self._plate_box)

        self._votes_lbl = QLabel(t("Potvrda kroz kadrove: 0 / 5", "Frame confirmation: 0 / 5"), plate_card)
        self._votes_lbl.setObjectName("MutedLabel")
        plate_lay.addWidget(self._votes_lbl)
        decision_lay.addWidget(plate_card)

        # Glavni status pristupa (UILIVE-006)
        self._status_panel = StatusPanel(decision_block)
        decision_lay.addWidget(self._status_panel)
        right_lay.addWidget(decision_block)

        # Prijedlog za dodavanje nepoznate stabilne oznake (UILIVE-010)
        self._btn_add_unknown = QPushButton(t("Dodaj dopuštenje za ovu oznaku…", "Add permission for this plate…"), self)
        self._btn_add_unknown.setObjectName("PrimaryButton")
        self._btn_add_unknown.hide()
        self._btn_add_unknown.clicked.connect(self._on_add_unknown_clicked)
        right_lay.addWidget(self._btn_add_unknown)

        # Odvojena kartica: Zadnji trajni događaj (ne miješa se s aktualnim NO_PLATE!)
        last_card = QFrame(self)
        last_card.setObjectName("Card")
        last_lay = QVBoxLayout(last_card)
        last_lay.setContentsMargins(12, 8, 12, 8)
        last_lay.setSpacing(2)
        self._last_title_lbl = QLabel(t("ZADNJA TRAJNA ODLUKA", "LAST PERSISTED DECISION"), self)
        self._last_title_lbl.setObjectName("MutedLabel")
        last_lay.addWidget(self._last_title_lbl)
        self._last_decision_lbl = QLabel(
            t("Još nema evidentirane odluke u ovoj sesiji.", "No recorded decision in this session yet."),
            self,
        )
        self._last_decision_lbl.setWordWrap(True)
        self._last_decision_lbl.setStyleSheet("font-weight: 600; background: transparent;")
        last_lay.addWidget(self._last_decision_lbl)
        right_lay.addWidget(last_card)

        # Simulator rampe + zasebna potvrda simuliranog prolaska (UILIVE-008, UILIVE-009)
        barrier_block = QWidget(self)
        barrier_block.setProperty("tour_id", "live-barrier-block")
        barrier_lay = QVBoxLayout(barrier_block)
        barrier_lay.setContentsMargins(0, 0, 0, 0)
        barrier_lay.setSpacing(10)

        self._barrier_widget = BarrierSimulatorWidget(barrier_block)
        barrier_lay.addWidget(self._barrier_widget)

        self._btn_passage = QPushButton("✓  Simuliraj prolazak", barrier_block)
        self._btn_passage.setObjectName("SuccessButton")
        self._btn_passage.setMinimumHeight(42)
        self._btn_passage.setEnabled(False)
        self._btn_passage.clicked.connect(self._on_confirm_passage)
        barrier_lay.addWidget(self._btn_passage)
        right_lay.addWidget(barrier_block)

        # Eksplicitno ručno otvaranje i simulacija kvara (UILIVE-014)
        man_row = QHBoxLayout()
        self._btn_manual_open = QPushButton("Ručno otvori", self)
        self._btn_manual_open.setToolTip("Eksplicitno ručno otvaranje simulirane rampe (MANUAL_OVERRIDE)")
        self._btn_manual_open.clicked.connect(self._on_manual_override)
        self._btn_reset_barrier = QPushButton("Resetiraj rampu", self)
        self._btn_reset_barrier.clicked.connect(self._controller.reset_barrier_simulation)
        man_row.addWidget(self._btn_manual_open)
        man_row.addWidget(self._btn_reset_barrier)
        right_lay.addLayout(man_row)

        # Proširivi "Detalji modela" (SDD §16.9, UILIVE-005)
        self._details = CollapsibleSection("Detalji modela i kvalitete", self)
        self._details_lbl = QLabel("Sirovi OCR: —\nRezultat modela: Nedostupno\nVrijeme obrade: —", self)
        self._details_lbl.setWordWrap(True)
        self._details_lbl.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 12px; background: transparent;")
        self._details.content_layout.addWidget(self._details_lbl)
        right_lay.addWidget(self._details)

        right_lay.addStretch(1)
        right_scroll.setWidget(right_panel)
        main_split.addWidget(right_scroll)
        main_split.setStretchFactor(0, 3)
        main_split.setStretchFactor(1, 2)
        main_split.setSizes([720, 390])
        root.addWidget(main_split, stretch=1)

        # Povezivanje signala kontrolera
        self._controller.frame_for_display.connect(self._on_frame_display)
        self._controller.observations_updated.connect(self._on_observations_updated)
        self._controller.view_state_changed.connect(self.apply_view_state)
        self._controller.data_changed.connect(self._refresh_recent_events)

        self.apply_view_state(self._controller.state)
        self._refresh_recent_events()

    def _on_start_camera(self) -> None:
        idx = self._camera_cb.currentData()
        self._controller.start_camera(device_index=0 if idx is None else int(idx))

    def _on_open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Odaberite sliku tablice",
            str(Path.cwd()),
            "Slike (*.png *.jpg *.jpeg *.bmp *.webp);;Sve datoteke (*)",
        )
        if path:
            self._controller.open_image_file(path)

    def _on_open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Odaberite videozapis",
            str(Path.cwd()),
            "Videozapisi (*.mp4 *.mov *.avi *.mkv);;Sve datoteke (*)",
        )
        if path:
            self._controller.open_video_file(path)

    def _on_roi_dragged(self, roi: NormalizedROI) -> None:
        self._chk_roi.setChecked(True)
        self._controller.set_roi(True, roi)
        self.status_notice.emit("Zona interesa (ROI) je ažurirana i prikupljeni glasovi su resetirani.")

    def _on_frame_display(self, frame: FramePacket, observations: tuple[PlateObservation, ...]) -> None:
        self._video.set_frame(frame, observations, mirror_x=self._controller.state.mirror_preview)

    def _on_observations_updated(
        self,
        observations: tuple[PlateObservation, ...],
        status: AccessStatus,
    ) -> None:
        self._video.set_observations(observations, status)

    def _on_live_profile_changed(self) -> None:
        prof = str(self._live_profile_cb.currentData() or "LATIN_GENERAL")
        self._controller.set_profile(prof)
        self.status_notice.emit(f"Aktivni profil prepoznavanja promijenjen u {prof}.")

    def _on_confirm_passage(self) -> None:
        self._controller.confirm_simulated_passage()

    def _on_add_unknown_clicked(self) -> None:
        plate = self._controller.state.current_plate_text
        if plate:
            self.request_add_permission.emit(plate, self._controller.state.profile)

    def _on_manual_override(self) -> None:
        reason, ok = QInputDialog.getText(
            self,
            "Ručno otvaranje (simulacija)",
            "Unesite obvezan razlog ručnog otvaranja (bilježi se kao MANUAL_OVERRIDE, izvan ALPR metrika):",
        )
        if not ok:
            return
        try:
            dec = self._controller.manual_override_open(reason=reason, plate_key=self._controller.state.current_plate_text)
            self.status_notice.emit(dec.reason_hr)
        except Exception as exc:
            self._error_banner.show_error(str(exc))

    def _refresh_recent_events(self) -> None:
        try:
            events = self._controller.list_events(limit=10)
            self._recent_model.set_rows(events)
        except Exception:
            pass

    def apply_view_state(self, st: ViewState) -> None:
        self._btn_start_cam.setEnabled(not st.source_running)
        self._camera_cb.setEnabled(not st.source_running)
        self._btn_stop.setEnabled(st.source_running)

        # Sinkroniziraj brzi odabir profila i ROI checkbox bez rekurzivnog signala
        prof_idx = self._live_profile_cb.findData(st.profile)
        if prof_idx >= 0 and self._live_profile_cb.currentIndex() != prof_idx:
            self._live_profile_cb.blockSignals(True)
            self._live_profile_cb.setCurrentIndex(prof_idx)
            self._live_profile_cb.blockSignals(False)
        if self._chk_roi.isChecked() != st.roi_enabled:
            self._chk_roi.blockSignals(True)
            self._chk_roi.setChecked(st.roi_enabled)
            self._chk_roi.blockSignals(False)

        # Onemogući promjenu smjera dok traje aktivan ciklus rampe (UILIVE-004)
        cycle_busy = st.barrier_state in {BarrierState.OPENING, BarrierState.OPEN, BarrierState.CLOSING}
        self._btn_entry.setEnabled(not cycle_busy)
        self._btn_exit.setEnabled(not cycle_busy)
        for button, direction in ((self._btn_entry, Direction.ENTRY), (self._btn_exit, Direction.EXIT)):
            button.blockSignals(True)
            button.setChecked(st.direction == direction)
            button.blockSignals(False)

        badge: str | None = None
        if st.source_type == "video":
            badge = t("IZVOR: VIDEOZAPIS", "SOURCE: VIDEO FILE")
        elif st.source_type == "image":
            badge = t("IZVOR: POJEDINAČNA SLIKA", "SOURCE: SINGLE IMAGE")
        self._video.set_overlay_settings(
            mirror_x=st.mirror_preview,
            roi_enabled=st.roi_enabled,
            roi=st.roi_normalized,
            source_badge_text=badge,
            status=st.current_status,
        )

        # Pločica oznake i glasovi
        self._plate_box.setText(st.current_plate_text or "— — —")
        if st.current_status == AccessStatus.ALLOWED and st.current_plate_text:
            plate_border = "#16A34A"
            plate_bg = "#F0FDF4"
        elif st.current_status in {AccessStatus.UNKNOWN, AccessStatus.BLOCKED, AccessStatus.EXPIRED} and st.current_plate_text:
            plate_border = "#DC2626"
            plate_bg = "#FEF2F2"
        elif st.current_status == AccessStatus.STABILIZING and st.current_plate_text:
            plate_border = "#0284C7"
            plate_bg = "#F0F9FF"
        elif st.current_status == AccessStatus.UNREADABLE and st.current_plate_text:
            plate_border = "#D97706"
            plate_bg = "#FFFBEB"
        else:
            plate_border = "#1E293B"
            plate_bg = COLOR_SURFACE
        self._plate_box.setStyleSheet(
            f"background-color: {plate_bg}; color: {COLOR_TEXT_PRIMARY}; "
            f"border: 2px solid {plate_border}; border-radius: 8px; padding: 6px 10px; "
            f"font-size: 30px; font-weight: 800; letter-spacing: 3px;"
        )
        if st.source_type == "image":
            self._votes_lbl.setText(
                t("Pojedinačna slika (bez vremenske potvrde)", "Single image (no multi-frame consensus)")
            )
        else:
            self._votes_lbl.setText(
                t(
                    f"Potvrda kroz kadrove: {st.current_votes} / {max(st.current_min_votes, st.current_window_size)} "
                    f"(potrebno ≥{st.current_min_votes})",
                    f"Frame confirmation: {st.current_votes} / {max(st.current_min_votes, st.current_window_size)} "
                    f"(required ≥{st.current_min_votes})",
                )
            )

        self._status_panel.set_status(st.current_status, st.current_reason_hr)
        self._guidance_lbl.setText(
            f"{t('Savjet', 'Tip')}: {translate_runtime_message(st.current_quality_guidance_hr)}"
            if st.current_quality_guidance_hr
            else ""
        )

        # Ponudi ručno dodavanje dopuštenja samo za stabilni UNKNOWN (nikad automatski!)
        show_add = (
            st.current_status == AccessStatus.UNKNOWN
            and bool(st.current_plate_text)
        )
        self._btn_add_unknown.setVisible(show_add)
        if show_add:
            self._btn_add_unknown.setText(
                t(
                    f"Dodaj dopuštenje za „{st.current_plate_text}”…",
                    f'Add permission for "{st.current_plate_text}"…',
                )
            )

        # Zadnja trajna odluka odvojena od trenutnog NO_PLATE stanja
        if st.last_decision is not None:
            ld = st.last_decision
            dir_txt = direction_label(ld.direction)
            tag = "MANUAL" if ld.is_manual_override else status_label(ld.status)
            self._last_decision_lbl.setText(
                f"{ld.plate_key or t('(ručno)', '(manual)')} · {dir_txt} · {tag}\n"
                f"{format_utc_ms_local(ld.occurred_at_ms)} ({ld.reason_code})"
            )
            if ld.status == AccessStatus.ALLOWED and not ld.is_manual_override:
                self._last_decision_lbl.setStyleSheet(f"font-weight: 600; color: {COLOR_ALLOWED}; background: transparent;")
            else:
                self._last_decision_lbl.setStyleSheet(f"font-weight: 600; color: {COLOR_TEXT_PRIMARY}; background: transparent;")
        else:
            self._last_decision_lbl.setText(
                t("Još nema evidentirane odluke u ovoj sesiji.", "No recorded decision in this session yet.")
            )

        # Rampa i zasebni gumb "Simuliraj prolazak"
        self._barrier_widget.update_state(st.barrier_state, st.barrier_banner_hr)
        self._btn_passage.setEnabled(st.can_confirm_passage)
        if st.can_confirm_passage and st.active_command_direction is not None:
            dir_cap = (
                t("ULAZ", "ENTRY")
                if st.active_command_direction == Direction.ENTRY
                else t("IZLAZ", "EXIT")
            )
            pl_txt = f" ({st.active_command_plate})" if st.active_command_plate else ""
            self._btn_passage.setText(
                t(
                    f"✓  Simuliraj prolazak — {dir_cap}{pl_txt}",
                    f"✓  Simulate passage — {dir_cap}{pl_txt}",
                )
            )
        else:
            self._btn_passage.setText(t("✓  Simuliraj prolazak", "✓  Simulate passage"))

        # Detalji modela (skriveni iza proširivanja)
        infer_txt = f"{st.last_infer_ms:.1f} ms" if st.last_infer_ms is not None else "—"
        self._details_lbl.setText(
            t(
                f"Sirovi OCR tekst: {st.current_raw_text or '—'}\n"
                f"Rezultat modela (nije kalibrirana vjerojatnost): {format_score_hr(st.current_ocr_score)}\n"
                f"Profil / prostor: {st.profile} / {st.namespace}\n"
                f"Zadnja obrada kadra: {infer_txt} | preskočeni kadrovi: {st.dropped_frames}",
                f"Raw OCR text: {st.current_raw_text or '—'}\n"
                f"Model score (uncalibrated): {format_score_hr(st.current_ocr_score)}\n"
                f"Profile / namespace: {st.profile} / {st.namespace}\n"
                f"Last inference time: {infer_txt} | dropped frames: {st.dropped_frames}",
            )
        )

        if st.system_error_reason:
            self._error_banner.show_error(translate_runtime_message(st.system_error_reason))
        else:
            self._error_banner.clear_error()

    def retranslate_ui(self) -> None:
        """Osvježava sve statičke i dinamičke tekstove zaslona Uživo na aktivnom jeziku."""
        for idx, raw_lbl in enumerate(self._camera_raw_labels):
            if idx < self._camera_cb.count():
                self._camera_cb.setItemText(idx, translate_runtime_message(raw_lbl))
        self._btn_start_cam.setText(t("Pokreni kameru", "Start camera"))
        self._btn_stop.setText(t("Zaustavi", "Stop"))
        self._btn_open_img.setText(t("Učitaj sliku…", "Open image…"))
        self._btn_open_vid.setText(t("Učitaj video…", "Open video…"))
        self._btn_entry.setText(t("ULAZ", "ENTRY"))
        self._btn_exit.setText(t("IZLAZ", "EXIT"))
        self._chk_roi.setText(t("Aktivni ROI (80 % × 65 %)", "Active ROI (80% × 65%)"))
        self._btn_edit_roi.setText(t("Označi ROI mišem", "Draw ROI"))
        self._btn_reset_roi.setText(t("Resetiraj ROI", "Reset ROI"))
        self._prof_lbl.setText(t("Profil:", "Profile:"))
        profile_labels = {
            "LATIN_GENERAL": t("Opći latinični (ASCII)", "General Latin (ASCII)"),
            "HR_ALL": t("HR sva područja (34)", "HR all regions (34)"),
            "HR_DEMO": t("HR demo (5 gradova)", "HR demo (5 cities)"),
        }
        for i in range(self._live_profile_cb.count()):
            code = str(self._live_profile_cb.itemData(i))
            if code in profile_labels:
                self._live_profile_cb.setItemText(i, profile_labels[code])
        self._rec_lbl.setText(t("Nedavni događaji (iz SQLite dnevnika)", "Recent events (SQLite log)"))
        self._recent_model.set_headers(
            [t("Vrijeme", "Time"), t("Oznaka", "Plate"), t("Smjer", "Direction"), t("Ishod", "Outcome"), t("Razlog", "Reason")]
        )
        self._plate_cap_lbl.setText(t("OČITANA OZNAKA", "DETECTED PLATE"))
        self._last_title_lbl.setText(t("ZADNJA TRAJNA ODLUKA", "LAST PERSISTED DECISION"))
        self._btn_manual_open.setText(t("Ručno otvori", "Manual open"))
        self._btn_reset_barrier.setText(t("Resetiraj rampu", "Reset barrier"))
        self._details.set_title(t("Detalji modela i kvalitete", "Model && quality details"))
        self._video._placeholder_text = t(
            "Odaberite kameru i pokrenite prepoznavanje ili učitajte sliku.",
            "Select a camera and start recognition, or open an image.",
        )
        self._video.update()
        self._status_panel.retranslate_ui()
        self._barrier_widget.retranslate_ui()
        self._error_banner.retranslate_ui()
        self.apply_view_state(self._controller.state)
