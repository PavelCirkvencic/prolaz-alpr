"""Grafički pregled i pokretanje evaluacije bez blokiranja UI-a i pregled pogrešaka (UIEVAL-001..006)."""

from __future__ import annotations

import datetime
import json
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

import cv2
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from prolaz.config import AppConfig
from prolaz.evaluation.manifest import resolve_safe_dataset_path
from prolaz.evaluation.runner import Evaluator
from prolaz.evaluation.validation import ValidationReport, validate_manifest
from prolaz.ui.components import ErrorBanner
from prolaz.ui.i18n import t
from prolaz.ui.image_utils import bgr_to_qimage
from prolaz.ui.table_models import ColumnSpec, RecordTableModel
from prolaz.ui.theme import COLOR_ALLOWED, COLOR_DENIED, COLOR_WARNING
from prolaz.vision.geometry import DisplayTransform


class _EvaluationWorker(QThread):
    """Pozadinski radnik evaluacije s napretkom i sigurnim prekidom (UIEVAL-002)."""

    progress_changed = Signal(int, int, str)
    finished_run = Signal(str)  # output_dir
    failed_run = Signal(str)

    def __init__(
        self,
        *,
        manifest_path: Path,
        dataset_root: Path,
        output_dir: Path,
        mode: str,
        config: AppConfig,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._manifest = manifest_path
        self._root = dataset_root
        self._out = output_dir
        self._mode = mode
        self._config = config
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:  # noqa: D401
        try:
            # Odgođeni uvoz ONNX enginea i matplotliba u pozadinskoj niti (ne blokira pokretanje GUI-a)
            from prolaz.evaluation.plotting import (  # noqa: PLC0415
                generate_error_contact_sheet,
                plot_latency_distribution,
                plot_quality_by_condition,
            )
            from prolaz.vision.fastalpr_adapter import LocalFastAlprEngine  # noqa: PLC0415

            engine = LocalFastAlprEngine(
                detector_model=self._config.vision.detector_model,
                ocr_model=self._config.vision.ocr_model,
                provider=self._config.vision.provider,
                detection_threshold=self._config.vision.detection_threshold,
                ocr_score_threshold=self._config.vision.ocr_score_threshold,
                char_min_score_threshold=self._config.vision.char_min_score_threshold,
                crop_margin_ratio=self._config.vision.crop_margin_ratio,
                onnx_intra_op_threads=self._config.vision.onnx_intra_op_threads,
                onnx_inter_op_threads=self._config.vision.onnx_inter_op_threads,
            )
            ev = Evaluator(engine, self._config)
            outcome = ev.run(
                manifest_path=self._manifest,
                dataset_root=self._root,
                output_dir=self._out,
                mode=self._mode,
                stop_check=self._cancel_event.is_set,
                progress_callback=lambda cur, tot, sid: self.progress_changed.emit(cur, tot, sid),
            )
            # Generiraj kontaktni list pogrešaka i grafove za dovršeni/djelomični run
            generate_error_contact_sheet(
                outcome.output_files["predictions_jsonl"],
                dataset_root=self._root,
                output_path=self._out / "errors_contact_sheet.png",
            )
            warm_totals = [
                json.loads(ln)["total_ms"]
                for ln in outcome.output_files["predictions_jsonl"].read_text(encoding="utf-8").splitlines()
                if ln.strip() and not json.loads(ln).get("is_cold_start") and json.loads(ln).get("total_ms") is not None
            ]
            if warm_totals:
                plot_latency_distribution(
                    {f"{self._config.vision.profile} ({self._mode})": warm_totals},
                    output_png=self._out / "latency.png",
                    output_svg=self._out / "latency.svg",
                )
            try:
                plot_quality_by_condition(
                    outcome.metrics,
                    output_png=self._out / "quality_by_condition.png",
                    output_svg=self._out / "quality_by_condition.svg",
                )
            except ValueError:
                pass

            self.finished_run.emit(str(self._out))
        except Exception as exc:
            self.failed_run.emit(str(exc))


class EvaluationView(QWidget):
    """Zaslon Evaluacija: validacija manifesta, pokretanje u pozadini i pregled spremljenih rezultata."""

    status_notice = Signal(str)

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = config
        self._worker: _EvaluationWorker | None = None
        self._loaded_run_dir: Path | None = None
        self._loaded_dataset_root: Path | None = None
        self._loaded_predictions: list[dict[str, Any]] = []
        self._loaded_run_json: dict[str, Any] | None = None
        self._loaded_metrics: dict[str, Any] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        self._title_lbl = QLabel(t("Evaluacija", "Evaluation"), self)
        self._title_lbl.setObjectName("SectionTitle")
        hdr.addWidget(self._title_lbl)
        hdr.addStretch(1)
        self._btn_open_run = QPushButton(t("Otvori spremljeni pokus…", "Open saved run…"), self)
        self._btn_open_run.clicked.connect(self._on_open_saved_run)
        hdr.addWidget(self._btn_open_run)
        root.addLayout(hdr)

        self._error_banner = ErrorBanner(self)
        root.addWidget(self._error_banner)

        # Izbor manifesta i pokretanje (UIEVAL-001, UIEVAL-002)
        setup_card = QFrame(self)
        setup_card.setObjectName("Card")
        setup_lay = QVBoxLayout(setup_card)
        setup_lay.setContentsMargins(12, 10, 12, 10)
        setup_lay.setSpacing(8)

        manifest_block = QWidget(setup_card)
        manifest_block.setProperty("tour_id", "eval-manifest-block")
        manifest_lay = QVBoxLayout(manifest_block)
        manifest_lay.setContentsMargins(0, 0, 0, 0)
        manifest_lay.setSpacing(6)

        row1 = QHBoxLayout()
        self._manifest_edit = QLineEdit(self)
        self._manifest_edit.setPlaceholderText("Putanja do JSONL manifesta…")
        self._btn_browse_manifest = QPushButton("Manifest…", self)
        self._btn_browse_manifest.clicked.connect(self._on_browse_manifest)
        self._root_edit = QLineEdit(self)
        self._root_edit.setPlaceholderText("Dataset root mapa…")
        self._btn_browse_root = QPushButton("Mapa slika…", self)
        self._btn_browse_root.clicked.connect(self._on_browse_root)
        self._btn_check = QPushButton("Provjeri manifest", self)
        self._btn_check.clicked.connect(self._on_validate_manifest)
        row1.addWidget(self._manifest_edit, stretch=2)
        row1.addWidget(self._btn_browse_manifest)
        row1.addWidget(self._root_edit, stretch=2)
        row1.addWidget(self._btn_browse_root)
        row1.addWidget(self._btn_check)
        manifest_lay.addLayout(row1)

        self._manifest_summary = QLabel("Odaberite manifest i mapu slika za sažetak porijekla, brojeva i provjeru.", self)
        self._manifest_summary.setObjectName("MutedLabel")
        self._manifest_summary.setWordWrap(True)
        manifest_lay.addWidget(self._manifest_summary)
        setup_lay.addWidget(manifest_block)

        run_block = QWidget(setup_card)
        run_block.setProperty("tour_id", "eval-run-controls")
        row2 = QHBoxLayout(run_block)
        row2.setContentsMargins(0, 0, 0, 0)
        self._mode_cb = QComboBox(self)
        self._mode_cb.addItem("Cijeli kadar (image_e2e)", "image_e2e")
        self._mode_cb.addItem("OCR-oracle (GT izrez — samo dijagnostika OCR-a)", "ocr_oracle")
        row2.addWidget(self._mode_cb)

        self._btn_run = QPushButton("Pokreni evaluaciju", self)
        self._btn_run.setObjectName("PrimaryButton")
        self._btn_run.clicked.connect(self._on_run_eval)
        row2.addWidget(self._btn_run)

        self._btn_cancel = QPushButton("Prekini", self)
        self._btn_cancel.setObjectName("DangerButton")
        self._btn_cancel.setEnabled(False)
        self._btn_cancel.clicked.connect(self._on_cancel_eval)
        row2.addWidget(self._btn_cancel)

        self._progress = QProgressBar(self)
        self._progress.setFormat("Obrađeno: %v / %m")
        self._progress.setValue(0)
        row2.addWidget(self._progress, stretch=1)
        setup_lay.addWidget(run_block)
        root.addWidget(setup_card)

        # Sažetak učitanog pokusa + badge za incomplete / oracle (UIEVAL-003, UIEVAL-006)
        metrics_block = QWidget(self)
        metrics_block.setProperty("tour_id", "eval-metrics-block")
        metrics_lay = QVBoxLayout(metrics_block)
        metrics_lay.setContentsMargins(0, 0, 0, 0)
        metrics_lay.setSpacing(6)

        res_hdr = QHBoxLayout()
        self._run_status_lbl = QLabel("Nije učitan nijedan evaluacijski pokus.", self)
        self._run_status_lbl.setWordWrap(True)
        self._run_status_lbl.setStyleSheet("font-weight: 700;")
        res_hdr.addWidget(self._run_status_lbl, stretch=1)

        self._btn_export_csv = QPushButton("Spremi kopiju CSV…", self)
        self._btn_export_csv.setEnabled(False)
        self._btn_export_csv.clicked.connect(self._on_export_csv_copy)
        res_hdr.addWidget(self._btn_export_csv)
        metrics_lay.addLayout(res_hdr)

        self._metrics_summary = QLabel("", self)
        self._metrics_summary.setWordWrap(True)
        self._metrics_summary.setStyleSheet("background: #FFFFFF; border: 1px solid #D6DEE5; border-radius: 8px; padding: 10px;")
        metrics_lay.addWidget(self._metrics_summary)
        root.addWidget(metrics_block)

        # Splitter: lijevo tablica uzoraka/pogrešaka, desno vizualni pregled odabranog uzorka (UIEVAL-004)
        split = QSplitter(Qt.Orientation.Horizontal, self)
        split.setProperty("tour_id", "eval-inspect-split")
        self._pred_model = RecordTableModel(
            [
                ColumnSpec("Sample ID", lambda r: r["sample_id"]),
                ColumnSpec("Porijeklo", lambda r: r["origin_type"]),
                ColumnSpec("Uvjet", lambda r: r["primary_condition"]),
                ColumnSpec("Status", lambda r: r["status"]),
                ColumnSpec("GT", lambda r: ", ".join((g.get("text_key") or g.get("text_raw") or "?") for g in r.get("gt_plates", [])) or "NEG"),
                ColumnSpec("Predikcija", lambda r: ", ".join((p.get("normalized_key") or p.get("raw_text") or "?") for p in r.get("predictions", [])) or "—"),
                ColumnSpec("ms", lambda r: f"{r['total_ms']:.1f}" if r.get("total_ms") is not None else "—"),
            ],
            parent=self,
        )
        self._pred_table = QTableView(self)
        self._pred_table.setModel(self._pred_model)
        self._pred_table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self._pred_table.setSelectionMode(QTableView.SelectionMode.SingleSelection)
        self._pred_table.setAlternatingRowColors(True)
        self._pred_table.verticalHeader().setVisible(False)
        self._pred_table.horizontalHeader().setStretchLastSection(True)
        self._pred_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._pred_table.selectionModel().selectionChanged.connect(self._on_sample_selected)
        split.addWidget(self._pred_table)

        inspect_card = QFrame(self)
        inspect_card.setObjectName("Card")
        inspect_lay = QVBoxLayout(inspect_card)
        inspect_lay.setContentsMargins(10, 10, 10, 10)
        self._sample_img_lbl = QLabel("Odaberite uzorak za prikaz originalne slike, GT okvira (zeleno) i predikcije (crveno).", self)
        self._sample_img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._sample_img_lbl.setMinimumSize(320, 200)
        self._sample_img_lbl.setStyleSheet("background: #11161C; color: #CBD5E1; border-radius: 6px;")
        inspect_lay.addWidget(self._sample_img_lbl, stretch=1)

        self._sample_detail_lbl = QLabel("", self)
        self._sample_detail_lbl.setWordWrap(True)
        self._sample_detail_lbl.setStyleSheet("background: transparent; font-size: 12px;")
        inspect_lay.addWidget(self._sample_detail_lbl)
        split.addWidget(inspect_card)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        root.addWidget(split, stretch=1)

    def _on_browse_manifest(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Odaberite JSONL manifest", str(Path.cwd()), "JSONL (*.jsonl)")
        if p:
            self._manifest_edit.setText(p)
            if not self._root_edit.text().strip():
                self._root_edit.setText(str(Path(p).parent))
            self._on_validate_manifest()

    def _on_browse_root(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Odaberite mapu slika (dataset_root)", str(Path.cwd()))
        if d:
            self._root_edit.setText(d)

    def _on_validate_manifest(self) -> ValidationReport | None:
        m = self._manifest_edit.text().strip()
        r = self._root_edit.text().strip()
        if not m or not r:
            self._error_banner.show_error("Unesite putanju manifesta i dataset_root mape.")
            return None
        rep = validate_manifest(m, dataset_root=r)
        if rep.valid:
            self._error_banner.clear_error()
            self._manifest_summary.setText(
                f"✓ Valjan manifest: {rep.sample_count} slika ({rep.group_count} grupa, {rep.negative_count} negativnih) | "
                f"Porijekla: {rep.by_origin} | Uvjeti: {rep.by_primary_condition} | Licence: {rep.license_refs}"
            )
        else:
            self._error_banner.show_error(f"Manifest sadrži {len(rep.issues)} grešaka (prva: {rep.issues[0].message}).")
            self._manifest_summary.setText(f"✕ Nevaljan manifest ({len(rep.issues)} grešaka).")
        return rep

    def _on_run_eval(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._error_banner.show_error("Evaluacija je već u tijeku — pričekajte završetak ili je prekinite.")
            return
        rep = self._on_validate_manifest()
        if rep is None or not rep.valid:
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Odaberite izlaznu mapu pokusa", str(Path.cwd() / "reports"))
        if not out_dir:
            return

        self._loaded_dataset_root = Path(self._root_edit.text().strip()).resolve()
        self._progress.setMaximum(max(1, rep.sample_count))
        self._progress.setValue(0)
        self._btn_run.setEnabled(False)
        self._btn_cancel.setEnabled(True)

        self._worker = _EvaluationWorker(
            manifest_path=Path(self._manifest_edit.text().strip()),
            dataset_root=self._loaded_dataset_root,
            output_dir=Path(out_dir) / (
                "run_" + datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
                + "_" + uuid.uuid4().hex[:8]
            ),
            mode=str(self._mode_cb.currentData()),
            config=self._config,
            parent=self,
        )
        self._worker.progress_changed.connect(self._on_progress)
        self._worker.finished_run.connect(self._on_run_finished)
        self._worker.failed_run.connect(self._on_run_failed)
        self._worker.start()

    def _on_cancel_eval(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._btn_cancel.setEnabled(False)

    def prepare_close(self) -> bool:
        """Zatraži prekid i zadrži vlasništvo QThread-a do njegova završetka."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._btn_cancel.setEnabled(False)
            return False
        return True

    def _on_progress(self, cur: int, tot: int, _sid: str) -> None:
        self._progress.setMaximum(max(1, tot))
        self._progress.setValue(cur)

    def _on_run_finished(self, out_dir: str) -> None:
        self._btn_run.setEnabled(True)
        self._btn_cancel.setEnabled(False)
        self.load_saved_run(Path(out_dir), dataset_root=self._loaded_dataset_root)

    def _on_run_failed(self, err: str) -> None:
        self._btn_run.setEnabled(True)
        self._btn_cancel.setEnabled(False)
        self._error_banner.show_error(f"Evaluacija nije uspjela: {err}")

    def _on_open_saved_run(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Otvori spremljenu mapu evaluacijskog pokusa", str(Path.cwd() / "reports"))
        if d:
            self.load_saved_run(Path(d))

    def load_saved_run(self, run_dir: Path, *, dataset_root: Path | None = None) -> None:
        """Učitava već spremljene rezultate bez inicijalizacije modela ili kamere (UIEVAL-005)."""
        self._loaded_run_dir = None
        self._loaded_dataset_root = None
        self._loaded_predictions = []
        self._pred_model.set_rows([])
        self._btn_export_csv.setEnabled(False)
        self._metrics_summary.clear()
        self._run_status_lbl.setText("Pokus nije učitan.")
        try:
            self._load_saved_run(run_dir, dataset_root=dataset_root)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            self._loaded_run_dir = None
            self._loaded_predictions = []
            self._btn_export_csv.setEnabled(False)
            self._error_banner.show_error(f"Nevaljana struktura spremljenog pokusa: {exc}")

    def _load_saved_run(self, run_dir: Path, *, dataset_root: Path | None = None) -> None:
        try:
            run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            preds = [
                json.loads(ln)
                for ln in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
        except Exception as exc:
            self._error_banner.show_error(f"Nije moguće učitati spremljeni pokus iz '{run_dir}': {exc}")
            return

        self._error_banner.clear_error()
        self._loaded_run_dir = run_dir
        self._loaded_predictions = preds
        self._loaded_run_json = run_json
        self._loaded_metrics = metrics
        if dataset_root is not None:
            self._loaded_dataset_root = dataset_root
        elif run_json.get("dataset_root"):
            self._loaded_dataset_root = Path(run_json["dataset_root"])
        elif run_json.get("manifest_path"):
            self._loaded_dataset_root = Path(run_json["manifest_path"]).parent

        self._render_loaded_run_summary()
        self._pred_model.set_rows(preds)
        self._btn_export_csv.setEnabled((run_dir / "metrics_by_condition.csv").exists())

    def _render_loaded_run_summary(self) -> None:
        if self._loaded_run_dir is None or self._loaded_run_json is None or self._loaded_metrics is None:
            self._run_status_lbl.setText(t("Nije učitan nijedan evaluacijski pokus.", "No evaluation run loaded."))
            return
        run_dir = self._loaded_run_dir
        run_json = self._loaded_run_json
        metrics = self._loaded_metrics
        incomplete = bool(run_json.get("incomplete", False))
        is_oracle = bool(run_json.get("is_oracle_mode", False))
        counts = run_json.get("counts", {})

        if incomplete:
            self._run_status_lbl.setText(
                t(
                    f"⚠ NEPOTPUN POKUS (incomplete=true) · Obrađeno {counts.get('processed')}/{counts.get('expected')} · {run_dir.name}",
                    f"⚠ INCOMPLETE RUN (incomplete=true) · Processed {counts.get('processed')}/{counts.get('expected')} · {run_dir.name}",
                )
            )
            self._run_status_lbl.setStyleSheet(f"font-weight: 700; color: {COLOR_WARNING};")
        else:
            mode_title = (
                t("OCR-ORACLE (samo gornja granica OCR-a nad GT izrezom)", "OCR-ORACLE (OCR upper bound on GT crops)")
                if is_oracle
                else t("IMAGE E2E (cijeli sustav)", "IMAGE E2E (full system)")
            )
            self._run_status_lbl.setText(
                t(
                    f"✓ {mode_title} · Obrađeno {counts.get('processed')}/{counts.get('expected')} (grešaka: {counts.get('errors', 0)}) · {run_dir.name}",
                    f"✓ {mode_title} · Processed {counts.get('processed')}/{counts.get('expected')} (errors: {counts.get('errors', 0)}) · {run_dir.name}",
                )
            )
            self._run_status_lbl.setStyleSheet(f"font-weight: 700; color: {COLOR_ALLOWED if not is_oracle else COLOR_WARNING};")

        ov = metrics["overall_all_samples"]
        det = ov["detection_primary"]
        e2e = ov["e2e_plate_accuracy"]
        ocr = ov["ocr_exact_match_on_matched_detections"]
        cer = ov["micro_cer"]
        cov = ov["coverage_and_abstention"]
        lat = metrics["latency"]["warm"]["total"]

        def _fmt_pct(v: float | None) -> str:
            return f"{v * 100:.1f} %" if v is not None else "N/A"

        e2e_label = (
            t("OCR-oracle EM", "OCR-oracle EM")
            if is_oracle
            else t("E2E točnost (EM)", "E2E exact match (EM)")
        )
        self._metrics_summary.setText(
            t(
                f"{e2e_label}: {e2e['exact_matches']}/{e2e['total_gt_plates']} ({_fmt_pct(e2e['rate'])})  |  "
                f"Detekcija @{det['iou_threshold']:.2f}: P={_fmt_pct(det['precision'])}, R={_fmt_pct(det['recall'])} (TP={det['tp']}, FP={det['fp']}, FN={det['fn']})  |  "
                f"OCR na pridruženima: {ocr['exact_matches']}/{ocr['matched_gt_plates']} ({_fmt_pct(ocr['rate'])}; neotkriveno={ocr['unmatched_gt_plates']})\n"
                f"Mikro CER: {cer['cer'] if cer['cer'] is not None else 'N/A'}  |  "
                f"Pokrivenost (Coverage): {_fmt_pct(cov['coverage'])}  |  Odustajanje: {_fmt_pct(cov['abstention_rate'])}  |  "
                f"Warm latencija p50/p95: {lat['p50_ms'] or 'N/A'} / {lat['p95_ms'] or 'N/A'} ms (n={lat['n']})",
                f"{e2e_label}: {e2e['exact_matches']}/{e2e['total_gt_plates']} ({_fmt_pct(e2e['rate'])})  |  "
                f"Detection @{det['iou_threshold']:.2f}: P={_fmt_pct(det['precision'])}, R={_fmt_pct(det['recall'])} (TP={det['tp']}, FP={det['fp']}, FN={det['fn']})  |  "
                f"OCR on matched: {ocr['exact_matches']}/{ocr['matched_gt_plates']} ({_fmt_pct(ocr['rate'])}; unmatched={ocr['unmatched_gt_plates']})\n"
                f"Micro CER: {cer['cer'] if cer['cer'] is not None else 'N/A'}  |  "
                f"Coverage: {_fmt_pct(cov['coverage'])}  |  Abstention: {_fmt_pct(cov['abstention_rate'])}  |  "
                f"Warm latency p50/p95: {lat['p50_ms'] or 'N/A'} / {lat['p95_ms'] or 'N/A'} ms (n={lat['n']})",
            )
        )

    def retranslate_ui(self) -> None:
        self._title_lbl.setText(t("Evaluacija", "Evaluation"))
        self._btn_open_run.setText(t("Otvori spremljeni pokus…", "Open saved run…"))
        self._manifest_edit.setPlaceholderText(t("Putanja do JSONL manifesta…", "Path to JSONL manifest…"))
        self._btn_browse_manifest.setText(t("Manifest…", "Manifest…"))
        self._root_edit.setPlaceholderText(t("Dataset root mapa…", "Dataset root folder…"))
        self._btn_browse_root.setText(t("Mapa slika…", "Images folder…"))
        self._btn_check.setText(t("Provjeri manifest", "Validate manifest"))
        if not self._manifest_edit.text().strip():
            self._manifest_summary.setText(
                t(
                    "Odaberite manifest i mapu slika za sažetak porijekla, brojeva i provjeru.",
                    "Select a manifest and dataset folder to preview provenance, sample counts, and validation.",
                )
            )
        self._mode_cb.setItemText(0, t("Cijeli kadar (image_e2e)", "Full frame (image_e2e)"))
        self._mode_cb.setItemText(
            1,
            t("OCR-oracle (GT izrez — samo dijagnostika OCR-a)", "OCR-oracle (GT crop — OCR diagnostics only)"),
        )
        self._btn_run.setText(t("Pokreni evaluaciju", "Run evaluation"))
        self._btn_cancel.setText(t("Prekini", "Cancel"))
        self._progress.setFormat(t("Obrađeno: %v / %m", "Processed: %v / %m"))
        self._btn_export_csv.setText(t("Spremi kopiju CSV…", "Save CSV copy…"))
        self._pred_model.set_headers(
            [
                "Sample ID",
                t("Porijeklo", "Origin"),
                t("Uvjet", "Condition"),
                "Status",
                "GT",
                t("Predikcija", "Prediction"),
                "ms",
            ]
        )
        self._render_loaded_run_summary()
        if self._pred_table.selectionModel().selectedRows():
            self._on_sample_selected()
        elif self._sample_img_lbl.pixmap().isNull():
            self._sample_img_lbl.setText(
                t(
                    "Odaberite uzorak za prikaz originalne slike, GT okvira (zeleno) i predikcije (crveno).",
                    "Select a sample to view the original image, GT box (green), and prediction (red).",
                )
            )
        self._error_banner.retranslate_ui()

    def _on_sample_selected(self) -> None:
        idxs = self._pred_table.selectionModel().selectedRows()
        if not idxs:
            return
        rec = self._pred_model.row_at(idxs[0].row())
        if not rec:
            return

        gt_txt = ", ".join((g.get("text_key") or g.get("text_raw") or "?") for g in rec.get("gt_plates", [])) or t("NEGATIVNA", "NEGATIVE")
        pred_txt = ", ".join((p.get("normalized_key") or p.get("raw_text") or "?") for p in rec.get("predictions", [])) or "—"
        self._sample_detail_lbl.setText(
            t(
                f"Uzorak: {rec['sample_id']} ({rec['origin_type']}, uvjeti: {', '.join(rec.get('conditions', []))})\n"
                f"GT: {gt_txt}  |  Predikcija: {pred_txt}  |  Status: {rec['status']}\n"
                f"Greška: {rec.get('error_message') or '—'}",
                f"Sample: {rec['sample_id']} ({rec['origin_type']}, conditions: {', '.join(rec.get('conditions', []))})\n"
                f"GT: {gt_txt}  |  Prediction: {pred_txt}  |  Status: {rec['status']}\n"
                f"Error: {rec.get('error_message') or '—'}",
            )
        )

        # Prikaži originalnu sliku + GT/pred okvire bez novog zaključivanja (UIEVAL-004)
        if self._loaded_dataset_root is None:
            self._sample_img_lbl.setText("Dataset root nije poznat za prikaz slike.")
            return
        try:
            img_p = resolve_safe_dataset_path(self._loaded_dataset_root, rec["relative_path"])
            bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        except Exception:
            bgr = None
        if bgr is None:
            self._sample_img_lbl.setText(f"Slika nije dostupna na disku: {rec['relative_path']}")
            return

        qimg = bgr_to_qimage(bgr, mirror_x=False)
        pix = QPixmap.fromImage(qimg).scaled(
            max(300, self._sample_img_lbl.width() - 8),
            max(180, self._sample_img_lbl.height() - 8),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        tf = DisplayTransform(bgr.shape[1], bgr.shape[0], pix.width(), pix.height(), mirror_x=False)
        painter = QPainter(pix)
        painter.setPen(QPen(QColor("#22C55E"), 2))
        for g in rec.get("gt_plates", []):
            x1, y1, x2, y2 = tf.frame_to_display_bbox(tuple(g["bbox_xyxy"]))
            painter.drawRect(int(x1), int(y1), int(x2 - x1), int(y2 - y1))
        painter.setPen(QPen(QColor(COLOR_DENIED), 2))
        for p in rec.get("predictions", []):
            x1, y1, x2, y2 = tf.frame_to_display_bbox(tuple(p["bbox_xyxy"]))
            painter.drawRect(int(x1), int(y1), int(x2 - x1), int(y2 - y1))
        painter.end()
        self._sample_img_lbl.setPixmap(pix)

    def _on_export_csv_copy(self) -> None:
        if self._loaded_run_dir is None:
            return
        src = self._loaded_run_dir / "metrics_by_condition.csv"
        if not src.exists():
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Spremi kopiju CSV metrika", str(Path.home() / "metrics_by_condition.csv"), "CSV (*.csv)")
        if dest:
            shutil.copy2(src, dest)
            self.status_notice.emit(f"CSV metrike spremljene u: {dest}")
