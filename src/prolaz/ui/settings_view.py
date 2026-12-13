"""Zaslon Postavke i dijagnostika: kamera, modeli, pohrana, override i dijagnostika (UISET-001..006)."""

from __future__ import annotations

import json
import math
import os
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from prolaz.controller import ProlazController
from prolaz.diagnostics import collect_diagnostics
from prolaz.paths import model_cache_dir, resource_path, writable_data_dir, writable_log_dir
from prolaz.ui.about_dialog import AboutDialog
from prolaz.ui.components import ErrorBanner
from prolaz.ui.i18n import t
from prolaz.ui.theme import MOTION_SETTINGS
from prolaz.vision.model_store import load_lock_file


def save_user_overrides_toml(
    overrides_path: Path,
    *,
    mirror_preview: bool,
    vision_profile: str,
    save_evidence_crops: bool,
    save_full_video: bool,
    plate_profile: str | None = None,
) -> Path:
    """Sprema korisničke UI postavke odvojeno od config/defaults.toml i zamrznutih pokusa (UISET-004)."""
    from prolaz.vision.model_registry import MODEL_PROFILES  # noqa: PLC0415

    prof = MODEL_PROFILES[vision_profile]
    overrides_path.parent.mkdir(parents=True, exist_ok=True)
    data = tomllib.loads(overrides_path.read_text(encoding="utf-8")) if overrides_path.exists() else {}
    data.setdefault("camera", {})["mirror_preview"] = mirror_preview
    data.setdefault("vision", {}).update({
        "profile": prof.profile_name,
        "detector_model": prof.detector_model,
        "ocr_model": prof.ocr_model,
    })
    data.setdefault("storage", {}).update({
        "save_evidence_crops": save_evidence_crops,
        "save_full_video": save_full_video,
    })
    if plate_profile:
        data.setdefault("access", {}).update({"profile": plate_profile, "namespace": plate_profile})

    def scalar(value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, str):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, (int, float)) and math.isfinite(value):
            return str(value)
        if isinstance(value, list):
            return "[" + ", ".join(scalar(v) for v in value) + "]"
        raise ValueError(f"Nepodržana vrijednost korisničkih postavki: {type(value).__name__}")

    lines = ["# Korisničke postavke; postojeći override parametri su očuvani."]
    for section, entries in data.items():
        if not isinstance(entries, dict):
            raise ValueError(f"Nevaljana sekcija postavki: {section}")
        lines.append(f"\n[{json.dumps(section)}]")
        lines.extend(f"{json.dumps(key)} = {scalar(value)}" for key, value in entries.items())
    text = "\n".join(lines) + "\n"
    tomllib.loads(text)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=overrides_path.parent,
                                         prefix=".prefs-", suffix=".toml", delete=False) as handle:
            temp_name = handle.name
            handle.write(text)
        os.replace(temp_name, overrides_path)
    finally:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
    return overrides_path


class SettingsAndDiagnosticsView(QWidget):
    """Zaslon postavki kamere, profila modela, pohrane, backupa i dijagnostike bez vanjskih servisa."""

    status_notice = Signal(str)
    replay_tour_requested = Signal()

    def __init__(
        self,
        controller: ProlazController,
        *,
        overrides_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._overrides_path = overrides_path or (writable_data_dir() / "user_overrides.toml")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        content = QWidget(self)
        root = QVBoxLayout(content)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(14)

        hdr = QHBoxLayout()
        self._title_lbl = QLabel(t("Postavke i dijagnostika", "Settings & Diagnostics"), self)
        self._title_lbl.setObjectName("SectionTitle")
        hdr.addWidget(self._title_lbl)
        hdr.addStretch(1)
        self._btn_replay_tour = QPushButton(t("?  Pokreni uvodni vodič ponovno", "?  Replay intro guide"), self)
        self._btn_replay_tour.clicked.connect(self.replay_tour_requested)
        hdr.addWidget(self._btn_replay_tour)
        self._btn_about = QPushButton(t("O aplikaciji i licence…", "About && licenses…"), self)
        self._btn_about.clicked.connect(self._on_open_about)
        hdr.addWidget(self._btn_about)
        root.addLayout(hdr)

        self._error_banner = ErrorBanner(self)
        root.addWidget(self._error_banner)

        # 1. Kamera i prikaz (UISET-001)
        self._cam_box = QGroupBox(t("Kamera i prikaz", "Camera && Display"), self)
        cam_form = QFormLayout(self._cam_box)
        self._req_actual_lbl = QLabel("—", self)
        self._req_actual_lbl.setWordWrap(True)
        cam_form.addRow("Traženo / stvarno:", self._req_actual_lbl)

        self._chk_mirror = QCheckBox("Zrcali prikaz kamere (inferencija UVIJEK koristi izvorni nezrcaljeni BGR kadar)", self)
        self._chk_mirror.setChecked(controller.state.mirror_preview)
        self._chk_mirror.toggled.connect(controller.set_mirror_preview)
        cam_form.addRow("Prikaz:", self._chk_mirror)

        self._chk_reduced_motion = QCheckBox("Smanji animacije (trenutna promjena stanja rampe)", self)
        self._chk_reduced_motion.setChecked(MOTION_SETTINGS.reduced_motion)
        self._chk_reduced_motion.toggled.connect(self._on_reduced_motion_toggled)
        cam_form.addRow("Pristupačnost:", self._chk_reduced_motion)
        root.addWidget(self._cam_box)

        # 2. Modeli i profili (UISET-002)
        self._mod_box = QGroupBox(t("Lokalni ALPR modeli i profili (ONNX CPU)", "Local ALPR Models && Profiles (ONNX CPU)"), self)
        mod_form = QFormLayout(self._mod_box)
        self._profile_cb = QComboBox(self)
        self._profile_cb.addItem("balanced — YOLOv9-t 384 + CCT-S v2 global", "balanced")
        self._profile_cb.addItem("fast — YOLOv9-t 384 + CCT-XS v2 global", "fast")
        idx_p = self._profile_cb.findData(controller.config.vision.profile)
        if idx_p >= 0:
            self._profile_cb.setCurrentIndex(idx_p)
        mod_form.addRow("Profil modela:", self._profile_cb)

        self._plate_profile_cb = QComboBox(self)
        self._plate_profile_cb.addItem(
            "LATIN_GENERAL — opći ASCII OCR ključ (dijakritici se preslikavaju)",
            "LATIN_GENERAL",
        )
        self._plate_profile_cb.addItem(
            "HR_ALL — HR prefiksi, s ASCII preslikavanjem dijakritika",
            "HR_ALL",
        )
        self._plate_profile_cb.addItem("HR_DEMO (ZG/ST/RI/OS/PU demonstracijski podskup)", "HR_DEMO")
        idx_pp = self._plate_profile_cb.findData(controller.state.profile)
        if idx_pp >= 0:
            self._plate_profile_cb.setCurrentIndex(idx_pp)
        self._plate_profile_cb.currentIndexChanged.connect(
            lambda: controller.set_profile(str(self._plate_profile_cb.currentData()))
        )
        mod_form.addRow("Profil normalizacije:", self._plate_profile_cb)

        self._models_info_lbl = QLabel("", self)
        self._models_info_lbl.setWordWrap(True)
        mod_form.addRow("Status lokalnih težina:", self._models_info_lbl)
        root.addWidget(self._mod_box)

        # 3. Pohrana, putanje i backup (UISET-003, UISET-004)
        self._stor_box = QGroupBox(
            t("Pohrana, korisničke putanje i sigurnosna kopija", "Storage, User Paths && Backup"), self
        )
        stor_form = QFormLayout(self._stor_box)
        self._paths_lbl = QLabel(
            f"Baza: {controller.domain.database.path}\n"
            f"Korisničke postavke: {self._overrides_path}\n"
            f"Logovi: {writable_log_dir()}\n"
            f"Lokalni cache modela: {model_cache_dir()}\n"
            "(Promjenjivi podaci nikada se ne pišu unutar .app paketa.)",
            self,
        )
        self._paths_lbl.setWordWrap(True)
        stor_form.addRow("Putanje:", self._paths_lbl)

        self._chk_save_crops = QCheckBox("Spremaj male izreze dokaza odluka (zadano isključeno)", self)
        self._chk_save_crops.setChecked(controller.config.storage.save_evidence_crops)
        self._chk_save_video = QCheckBox("Snimanje cijelog videa nije uključeno u ovu izvedbu", self)
        self._chk_save_video.setChecked(False)
        self._chk_save_video.setEnabled(False)
        self._chk_save_video.setToolTip("Za snimanje evaluacijskih scena koristite scripts/capture_dataset.py.")
        stor_form.addRow("Privatnost:", self._chk_save_crops)
        stor_form.addRow("", self._chk_save_video)

        btn_row = QHBoxLayout()
        self._btn_save_prefs = QPushButton("Spremi korisničke postavke", self)
        self._btn_save_prefs.setObjectName("PrimaryButton")
        self._btn_save_prefs.clicked.connect(self._on_save_overrides)
        self._btn_backup = QPushButton("Izradi SQLite sigurnosnu kopiju…", self)
        self._btn_backup.clicked.connect(self._on_backup_db)
        btn_row.addWidget(self._btn_save_prefs)
        btn_row.addWidget(self._btn_backup)
        btn_row.addStretch(1)
        stor_form.addRow("Radnje:", btn_row)
        root.addWidget(self._stor_box)

        # 4. Dijagnostika sustava (UISET-005)
        self._diag_box = QGroupBox(
            t(
                "Dijagnostika sustava (bez slika i bez slanja vanjskim servisima)",
                "System Diagnostics (no images, no external telemetry)",
            ),
            self,
        )
        diag_lay = QVBoxLayout(self._diag_box)
        self._diag_text = QPlainTextEdit(self)
        self._diag_text.setReadOnly(True)
        self._diag_text.setMinimumHeight(180)
        diag_lay.addWidget(self._diag_text)

        diag_btns = QHBoxLayout()
        self._btn_refresh_diag = QPushButton("Osvježi dijagnostiku", self)
        self._btn_refresh_diag.clicked.connect(self.refresh_diagnostics)
        self._btn_copy_diag = QPushButton("Kopiraj dijagnostiku", self)
        self._btn_copy_diag.clicked.connect(self._on_copy_diagnostics)
        diag_btns.addWidget(self._btn_refresh_diag)
        diag_btns.addWidget(self._btn_copy_diag)
        diag_btns.addStretch(1)
        diag_lay.addLayout(diag_btns)
        root.addWidget(self._diag_box)

        scroll.setWidget(content)
        outer.addWidget(scroll)

        self._controller.view_state_changed.connect(self._on_view_state_changed)
        self.refresh_diagnostics()

    def _on_view_state_changed(self, st) -> None:
        self._refresh_camera_summary()
        idx_pp = self._plate_profile_cb.findData(st.profile)
        if idx_pp >= 0 and self._plate_profile_cb.currentIndex() != idx_pp:
            self._plate_profile_cb.blockSignals(True)
            self._plate_profile_cb.setCurrentIndex(idx_pp)
            self._plate_profile_cb.blockSignals(False)

    def _on_reduced_motion_toggled(self, checked: bool) -> None:
        MOTION_SETTINGS.reduced_motion = bool(checked)
        self.status_notice.emit(
            "Smanjene animacije uključene." if checked else "Standardne animacije rampe uključene."
        )

    def _refresh_camera_summary(self) -> None:
        meta = self._controller.last_source_metadata
        if meta is None:
            self._req_actual_lbl.setText(
                f"Traženo: {self._controller.config.camera.requested_width}×{self._controller.config.camera.requested_height} "
                f"@ {self._controller.config.camera.requested_fps} FPS | Stvarno: izvor još nije otvoren"
            )
        else:
            self._req_actual_lbl.setText(
                f"Izvor: {meta.source_id} ({meta.backend_name}) | "
                f"Traženo: {meta.requested_width}×{meta.requested_height} @ {meta.requested_fps} FPS | "
                f"Stvarno: {meta.actual_width}×{meta.actual_height} @ {meta.actual_fps} FPS"
            )

    def _on_save_overrides(self) -> None:
        try:
            saved = save_user_overrides_toml(
                self._overrides_path,
                mirror_preview=self._chk_mirror.isChecked(),
                vision_profile=str(self._profile_cb.currentData()),
                save_evidence_crops=self._chk_save_crops.isChecked(),
                save_full_video=self._chk_save_video.isChecked(),
                plate_profile=str(self._plate_profile_cb.currentData()),
            )
            self.status_notice.emit(
                f"Postavke spremljene u {saved.name}. Novi model i postavke pohrane primjenjuju se nakon ponovnog pokretanja."
            )
            self._error_banner.clear_error()
        except Exception as exc:
            self._error_banner.show_error(f"Spremanje postavki nije uspjelo: {exc}")

    def _on_backup_db(self) -> None:
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Spremi sigurnosnu kopiju SQLite baze",
            str(Path.home() / "prolaz_backup.sqlite3"),
            "SQLite baza (*.sqlite3)",
        )
        if not dest:
            return
        try:
            out = self._controller.domain.database.backup_to(dest)
            self.status_notice.emit(f"Dosljedna SQLite sigurnosna kopija spremljena u: {out}")
        except Exception as exc:
            self._error_banner.show_error(f"Sigurnosna kopija nije uspjela: {exc}")

    def build_diagnostics_payload(self) -> dict[str, Any]:
        diag = collect_diagnostics(data_dir=self._controller.domain.database.path.parent)
        lock_info: dict[str, Any] = {}
        try:
            lock_data = load_lock_file(resource_path("model_assets/models.lock.json"))
            lock_info = {
                aid: {
                    "sha256": a.get("sha256"),
                    "size_bytes": a.get("size_bytes"),
                    "weights_license": a.get("weights_license"),
                }
                for aid, a in lock_data.get("artifacts", {}).items()
            }
        except Exception as exc:
            lock_info = {"error": str(exc)}

        st = self._controller.state
        return {
            "diagnostics": diag,
            "active_state": {
                "source_label": st.source_label,
                "actual_resolution": st.actual_resolution,
                "model_label": st.model_label,
                "model_ready": st.model_ready,
                "barrier_state": st.barrier_state.value,
                "system_error_reason": st.system_error_reason,
                "profile": st.profile,
                "namespace": st.namespace,
            },
            "locked_models": lock_info,
            "note": "Izvještaj ne sadrži slike ni osobne kadrove kamere.",
        }

    def refresh_diagnostics(self) -> None:
        self._refresh_camera_summary()
        payload = self.build_diagnostics_payload()
        self._diag_text.setPlainText(json.dumps(payload, ensure_ascii=False, indent=2))
        locked = payload.get("locked_models", {})
        lines = []
        for aid, info in locked.items():
            if isinstance(info, dict) and info.get("sha256"):
                lines.append(f"• {aid}: sha256={str(info['sha256'])[:16]}… ({info.get('size_bytes')} B, težine: {info.get('weights_license')})")
        self._models_info_lbl.setText("\n".join(lines) if lines else "Modeli još nisu lokalno zaključani.")

    def _on_copy_diagnostics(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self._diag_text.toPlainText())
            self.status_notice.emit("Dijagnostika (bez slika) kopirana u međuspremnik.")

    def _on_open_about(self) -> None:
        dlg = AboutDialog(self)
        dlg.exec()

    def retranslate_ui(self) -> None:
        self._title_lbl.setText(t("Postavke i dijagnostika", "Settings & Diagnostics"))
        self._btn_replay_tour.setText(t("?  Pokreni uvodni vodič ponovno", "?  Replay intro guide"))
        self._btn_about.setText(t("O aplikaciji i licence…", "About && licenses…"))
        self._cam_box.setTitle(t("Kamera i prikaz", "Camera && Display"))
        self._chk_mirror.setText(
            t(
                "Zrcali prikaz kamere (inferencija UVIJEK koristi izvorni nezrcaljeni BGR kadar)",
                "Mirror camera preview (inference ALWAYS uses the original unmirrored BGR frame)",
            )
        )
        self._chk_reduced_motion.setText(
            t(
                "Smanji animacije (trenutna promjena stanja rampe)",
                "Reduce motion (instant barrier state transitions)",
            )
        )
        self._mod_box.setTitle(
            t("Lokalni ALPR modeli i profili (ONNX CPU)", "Local ALPR Models && Profiles (ONNX CPU)")
        )
        self._plate_profile_cb.setItemText(
            0,
            t(
                "LATIN_GENERAL — opći ASCII OCR ključ (dijakritici se preslikavaju)",
                "LATIN_GENERAL — general ASCII OCR key (Latin diacritics folded)",
            ),
        )
        self._plate_profile_cb.setItemText(
            1,
            t(
                "HR_ALL — HR prefiksi, s ASCII preslikavanjem dijakritika",
                "HR_ALL — Croatian prefixes with ASCII diacritic folding",
            ),
        )
        self._plate_profile_cb.setItemText(
            2,
            t("HR_DEMO (ZG/ST/RI/OS/PU demonstracijski podskup)", "HR_DEMO (ZG/ST/RI/OS/PU demo subset)"),
        )
        self._stor_box.setTitle(
            t("Pohrana, korisničke putanje i sigurnosna kopija", "Storage, User Paths && Backup")
        )
        self._chk_save_crops.setText(
            t(
                "Spremaj male izreze dokaza odluka (zadano isključeno)",
                "Save small decision evidence crops (off by default)",
            )
        )
        self._chk_save_video.setText(
            t(
                "Snimanje cijelog videa nije uključeno u ovu izvedbu",
                "Full video recording is not enabled in this build",
            )
        )
        self._btn_save_prefs.setText(t("Spremi korisničke postavke", "Save preferences"))
        self._btn_backup.setText(t("Izradi SQLite sigurnosnu kopiju…", "Create SQLite backup…"))
        self._diag_box.setTitle(
            t(
                "Dijagnostika sustava (bez slika i bez slanja vanjskim servisima)",
                "System Diagnostics (no images, no external telemetry)",
            )
        )
        self._btn_refresh_diag.setText(t("Osvježi dijagnostiku", "Refresh diagnostics"))
        self._btn_copy_diag.setText(t("Kopiraj dijagnostiku", "Copy diagnostics"))
        self._error_banner.retranslate_ui()
        self._refresh_camera_summary()
