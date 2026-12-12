#!/usr/bin/env python3
"""Alat za ručno vizualno anotiranje bbox-a i čitljivosti snimljenog kadra (PHONE-006).

Prikazuje izdvojeni kadar i poznati tekst iz templates mape, bez korištenja OCR predikcije kao dokaza.
Spremi redak u JSONL manifest s origin_type='screen_capture' i ručno potvrđenim readable=true/false.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2

from prolaz.domain.normalization import normalize_plate
from prolaz.evaluation.manifest import (
    MANIFEST_SCHEMA_VERSION,
    ManifestSample,
    PlateAnnotation,
    read_manifest_jsonl,
    write_manifest_jsonl,
)


def build_screen_capture_sample(
    *,
    image_path: Path,
    dataset_root: Path,
    sample_id: str,
    group_id: str,
    split: str,
    condition: str,
    expected_text: str,
    bbox_xyxy: tuple[int, int, int, int],
    readable: bool,
    occluded_fraction: float = 0.0,
    profile: str = "HR_DEMO",
    annotation_reviewed: bool = True,
) -> ManifestSample:
    """Gradi valjani ManifestSample s origin_type='screen_capture' bez OCR predikcije."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Slika se ne može učitati: {image_path}")
    h, w = img.shape[:2]
    rel = str(image_path.resolve().relative_to(dataset_root.resolve())).replace("\\", "/")
    sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
    norm = normalize_plate(expected_text, profile=profile)
    if not norm.valid or norm.normalized_key is None:
        raise ValueError(f"Tekst predloška '{expected_text}' nije valjan za profil {profile}.")

    x1, y1, x2, y2 = bbox_xyxy
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"Nevaljan bbox {bbox_xyxy} za sliku dimenzija {w}x{h}.")

    plate = PlateAnnotation(
        text_raw=expected_text,
        text_key=norm.normalized_key,
        bbox_xyxy=(int(x1), int(y1), int(x2), int(y2)),
        readable=bool(readable),
        occluded_fraction=float(occluded_fraction),
    )
    return ManifestSample(
        schema_version=MANIFEST_SCHEMA_VERSION,
        sample_id=sample_id,
        relative_path=rel,
        image_sha256=sha,
        source="phone_screen_capture",
        origin_type="screen_capture",
        split=split,
        group_id=group_id,
        profile=profile,
        conditions=(condition,),
        primary_condition=condition,
        width=w,
        height=h,
        plates=(plate,),
        license_ref="PROJECT_INTERNAL_CAPTURE",
        annotation_reviewed=bool(annotation_reviewed),
    )


def upsert_manifest_sample(manifest_path: Path, sample: ManifestSample) -> None:
    existing = read_manifest_jsonl(manifest_path) if manifest_path.exists() else []
    updated = [s for s in existing if s.sample_id != sample.sample_id]
    updated.append(sample)
    updated.sort(key=lambda s: s.sample_id)
    write_manifest_jsonl(updated, manifest_path)


def _interactive_bbox_picker(image_path: Path, expected_text: str) -> tuple[tuple[int, int, int, int], bool]:
    """Interaktivni PySide6 prozor za crtanje bbox-a mišem bez OCR predikcije."""
    from PySide6.QtCore import QPointF, QRectF, Qt  # noqa: PLC0415
    from PySide6.QtGui import QColor, QPainter, QPen  # noqa: PLC0415
    from PySide6.QtWidgets import (  # noqa: PLC0415
        QApplication,
        QCheckBox,
        QDialog,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    from prolaz.ui.image_utils import bgr_to_qimage  # noqa: PLC0415
    from prolaz.vision.geometry import compute_display_transform  # noqa: PLC0415

    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Nije moguće učitati sliku: {image_path}")
    h, w = img_bgr.shape[:2]
    qimg = bgr_to_qimage(img_bgr, mirror_x=False)

    _app = QApplication.instance() or QApplication([])

    class _PickerCanvas(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setMinimumSize(800, 480)
            self.start: QPointF | None = None
            self.end: QPointF | None = None
            self.bbox_xyxy: tuple[int, int, int, int] | None = None

        def _tf(self):
            return compute_display_transform(w, h, self.width(), self.height(), mirror_x=False)

        def mousePressEvent(self, ev) -> None:  # noqa: N802
            if ev.button() == Qt.MouseButton.LeftButton:
                self.start = ev.position()
                self.end = ev.position()
                self.update()

        def mouseMoveEvent(self, ev) -> None:  # noqa: N802
            if self.start is not None:
                self.end = ev.position()
                self.update()

        def mouseReleaseEvent(self, ev) -> None:  # noqa: N802
            if self.start is not None:
                self.end = ev.position()
                tf = self._tf()
                x1, y1 = tf.widget_to_image(self.start.x(), self.start.y())
                x2, y2 = tf.widget_to_image(self.end.x(), self.end.y())
                ix1, ix2 = max(0, int(min(x1, x2))), min(w, int(max(x1, x2)))
                iy1, iy2 = max(0, int(min(y1, y2))), min(h, int(max(y1, y2)))
                if ix2 > ix1 + 4 and iy2 > iy1 + 4:
                    self.bbox_xyxy = (ix1, iy1, ix2, iy2)
                self.start = None
                self.end = None
                self.update()

        def paintEvent(self, _ev) -> None:  # noqa: N802
            p = QPainter(self)
            p.fillRect(self.rect(), QColor("#11161C"))
            tf = self._tf()
            p.drawImage(QRectF(tf.offset_x, tf.offset_y, tf.draw_w, tf.draw_h), qimg)
            if self.bbox_xyxy is not None:
                rx1, ry1, rx2, ry2 = tf.image_bbox_to_widget(self.bbox_xyxy)
                p.setPen(QPen(QColor("#10B981"), 3))
                p.drawRect(QRectF(rx1, ry1, rx2 - rx1, ry2 - ry1))
            elif self.start is not None and self.end is not None:
                p.setPen(QPen(QColor("#38BDF8"), 2, Qt.PenStyle.DashLine))
                p.drawRect(QRectF(self.start, self.end).normalized())

    dlg = QDialog()
    dlg.setWindowTitle(f"Anotacija snimke — očekivani tekst: {expected_text}")
    lay = QVBoxLayout(dlg)
    lay.addWidget(QLabel(f"Poznati tekst iz predloška (NE iz OCR-a): {expected_text} — označite bbox tablice mišem."))
    canvas = _PickerCanvas()
    lay.addWidget(canvas, stretch=1)
    chk_readable = QCheckBox("Oznaka je ljudskom oku čitljiva na ovom kadru (readable=true)")
    chk_readable.setChecked(True)
    lay.addWidget(chk_readable)
    row = QHBoxLayout()
    btn_ok = QPushButton("Spremi anotaciju")
    btn_cancel = QPushButton("Odustani")
    btn_ok.clicked.connect(dlg.accept)
    btn_cancel.clicked.connect(dlg.reject)
    row.addStretch(1)
    row.addWidget(btn_cancel)
    row.addWidget(btn_ok)
    lay.addLayout(row)

    if dlg.exec() != QDialog.DialogCode.Accepted or canvas.bbox_xyxy is None:
        raise RuntimeError("Anotacija je otkazana ili bbox nije označen.")
    return canvas.bbox_xyxy, chk_readable.isChecked()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ručno anotiranje bbox-a i čitljivosti ekran-kamera snimke.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--group-id", required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--expected-text", required=True)
    parser.add_argument("--bbox", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--unreadable", action="store_true", help="Označi readable=false (ljudski nečitljivo).")
    parser.add_argument("--occluded-fraction", type=float, default=0.0)
    args = parser.parse_args(argv)

    if args.bbox is not None:
        bbox = tuple(args.bbox)
        readable = not args.unreadable
    else:
        bbox, readable = _interactive_bbox_picker(args.image, args.expected_text)

    sample = build_screen_capture_sample(
        image_path=args.image,
        dataset_root=args.dataset_root,
        sample_id=args.sample_id,
        group_id=args.group_id,
        split=args.split,
        condition=args.condition,
        expected_text=args.expected_text,
        bbox_xyxy=bbox,
        readable=readable,
        occluded_fraction=args.occluded_fraction,
    )
    upsert_manifest_sample(args.manifest, sample)
    print(json.dumps({"saved": sample.sample_id, "manifest": str(args.manifest), "readable": readable}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
