#!/usr/bin/env python3
"""Deterministički generator PNG predložaka registarskih tablica za prikaz na mobitelu (PHONE-002, PHONE-003).

Koristi PySide6 QPainter i lokalni sistemski font bez pristupa mreži, bez čitanja baze dopuštenja
i bez lažnog službenog državnog grba ili holograma.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QImage, QPainter, QPen

from prolaz.domain.normalization import normalize_plate

PLATE_WIDTH_PX = 1280
PLATE_HEIGHT_PX = 320


def render_plate_png(text: str, output_path: Path, *, width: int = PLATE_WIDTH_PX, height: int = PLATE_HEIGHT_PX) -> dict:
    """Deterministički crta bijelu jednorednu ploču s tamnim rubom i čitljivim lokalnim fontom."""
    app = QGuiApplication.instance()
    if app is None:
        app = QGuiApplication([])

    img = QImage(width, height, QImage.Format.Format_RGB32)
    img.fill(QColor("#F8FAFC"))

    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    # Vanjski rub simulirane tablice (neutralni laboratorij, bez lažnog državnog grba/holograma)
    margin = 18
    outer_rect = QRect(margin, margin, width - 2 * margin, height - 2 * margin)
    painter.setBrush(QColor("#FFFFFF"))
    painter.setPen(QPen(QColor("#111827"), 10))
    painter.drawRoundedRect(outer_rect, 20, 20)

    # Plava lijeva traka bez službenog znaka/holograma (jednostavna vizualna proporcija europske ploče)
    band_w = int(width * 0.085)
    band_rect = QRect(margin + 5, margin + 5, band_w, height - 2 * margin - 10)
    painter.setBrush(QColor("#1D4ED8"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(band_rect, 12, 12)

    # Oznaka laboratorija na plavoj traci (jasno da nije službeni dokument)
    font_small = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    font_small.setPixelSize(34)
    font_small.setWeight(QFont.Weight.Bold)
    painter.setFont(font_small)
    painter.setPen(QColor("#FFFFFF"))
    painter.drawText(band_rect, Qt.AlignmentFlag.AlignCenter, "HR")

    # Glavni tekst tablice
    text_rect = QRect(margin + band_w + 20, margin + 10, width - 2 * margin - band_w - 36, height - 2 * margin - 20)
    font = QFont("Helvetica Neue", 150, QFont.Weight.Bold)
    if not font.exactMatch():
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
        font.setWeight(QFont.Weight.Bold)
    font.setPixelSize(156)
    font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 108)
    painter.setFont(font)
    painter.setPen(QColor("#0F172A"))
    painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, text)
    painter.end()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not img.save(str(output_path), "PNG"):
        raise RuntimeError(f"Neuspješno spremanje PNG slike: {output_path}")

    raw_bytes = output_path.read_bytes()
    return {
        "path": str(output_path),
        "width": width,
        "height": height,
        "size_bytes": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "font_family": font.family(),
    }


def generate_all(config_path: Path, demo_dir: Path, templates_dir: Path) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    profile = cfg.get("profile", "HR_DEMO")

    # Provjeri strogu odvojenost normaliziranih ključeva između demo/dev/test
    seen_keys: dict[str, str] = {}
    records: list[dict] = []

    for split_name in ("demo", "dev", "test"):
        items = cfg.get(split_name, [])
        for idx, item in enumerate(items, start=1):
            norm = normalize_plate(item["display_text"], profile=profile)
            if not norm.valid or norm.normalized_key != item["plate_key"]:
                raise ValueError(
                    f"Neusklađen ključ za {item['id']}: {item['display_text']} -> {norm.normalized_key} != {item['plate_key']}"
                )
            if norm.normalized_key in seen_keys:
                raise ValueError(
                    f"Preklapanje normaliziranog ključa {norm.normalized_key} između {seen_keys[norm.normalized_key]} i {split_name}/{item['id']}."
                )
            seen_keys[norm.normalized_key] = f"{split_name}/{item['id']}"

            if split_name == "demo":
                out_path = demo_dir / f"plate_demo_{idx:02d}.png"
            else:
                out_path = templates_dir / split_name / f"plate_{split_name}_{idx:02d}.png"

            meta = render_plate_png(item["display_text"], out_path)
            records.append(
                {
                    "id": item["id"],
                    "split": split_name,
                    "filename": out_path.name,
                    "relative_path": str(out_path),
                    "display_text": item["display_text"],
                    "plate_key": item["plate_key"],
                    "expected_role": item["expected_role"],
                    "origin_type": "rendered_template",
                    "is_vehicle_photo": False,
                    "license": "PROJECT_INTERNAL_GENERATED",
                    **{k: v for k, v in meta.items() if k != "path"},
                }
            )

    manifest = {
        "schema_version": 1,
        "origin_type": "rendered_template",
        "is_vehicle_photo": False,
        "note": "Deterministički generirani PNG predlošci za prikaz na mobitelu. Nisu fotografije stvarnih vozila i ne smiju se miješati s real_photo skupom.",
        "counts": {
            "demo": len(cfg.get("demo", [])),
            "dev": len(cfg.get("dev", [])),
            "test": len(cfg.get("test", [])),
        },
        "items": records,
    }
    demo_dir.mkdir(parents=True, exist_ok=True)
    templates_dir.mkdir(parents=True, exist_ok=True)
    (demo_dir / "manifest.json").write_text(
        json.dumps([r for r in records if r["split"] == "demo"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (templates_dir / "templates_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generira determinističke PNG predloške registarskih tablica.")
    parser.add_argument("--config", type=Path, default=Path("config/demo_plates.json"))
    parser.add_argument("--demo-dir", type=Path, default=Path("assets/demo_plates"))
    parser.add_argument("--templates-dir", type=Path, default=Path("datasets/phone_templates"))
    parser.add_argument("--single-text", help="Generiraj samo jedan PNG za zadani tekst.")
    parser.add_argument("--single-out", type=Path, help="Izlazna putanja za --single-text.")
    args = parser.parse_args(argv)

    if args.single_text:
        if not args.single_out:
            parser.error("--single-out je obvezan uz --single-text.")
        info = render_plate_png(args.single_text, args.single_out)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    manifest = generate_all(args.config, args.demo_dir, args.templates_dir)
    print(f"Generirano PNG predložaka: {manifest['counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
