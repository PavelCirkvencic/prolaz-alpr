#!/usr/bin/env python3
"""Generator kontaktnog lista za vizualnu provjeru anotacija (DATAIO-009).

Napomena: Kontaktni list služi kao pomagalo za ručni pregled; njegovo generiranje SAMO PO SEBI
nije dokaz provedenog vizualnog pregleda (`annotation_reviewed`). Poštujte ograničenja
redistribucije izvornih slika (ne objavljivati kontaktne listove zaštićenih skupova u javnom Gitu).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from prolaz.evaluation.manifest import (
    ManifestSample,
    read_manifest_jsonl,
    resolve_safe_dataset_path,
)


def make_contact_sheet(
    samples: list[ManifestSample],
    *,
    dataset_root: Path,
    output_path: Path,
    cols: int = 4,
    thumb_w: int = 320,
    thumb_h: int = 200,
    caption_h: int = 68,
) -> Path:
    """Crta kontaktni list s ID-em, GT tekstom, nacrtanim bboxom, uvjetima i porijeklom."""
    if not samples:
        raise ValueError("Nema uzoraka za kontaktni list.")
    cols = max(1, int(cols))
    rows = math.ceil(len(samples) / cols)
    pad = 12
    header_h = 44

    cell_w = thumb_w + pad
    cell_h = thumb_h + caption_h + pad
    sheet_w = cols * cell_w + pad
    sheet_h = header_h + rows * cell_h + pad

    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 27, 32))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    draw.text(
        (pad, 12),
        f"Kontaktni list ({len(samples)} uzoraka) — NAPOMENA: generirani list nije dokaz ručnog pregleda (annotation_reviewed).",
        fill=(235, 240, 245),
        font=font,
    )

    for idx, sample in enumerate(samples):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * cell_w
        y0 = header_h + pad + r * cell_h

        img_path = resolve_safe_dataset_path(dataset_root, sample.relative_path)
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            tile = Image.new("RGB", (thumb_w, thumb_h), (90, 25, 25))
            td = ImageDraw.Draw(tile)
            td.text((10, thumb_h // 2), "GREŠKA DEKODIRANJA", fill=(255, 220, 220), font=font)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            orig_h, orig_w = rgb.shape[:2]
            scale = min(thumb_w / orig_w, thumb_h / orig_h)
            nw, nh = max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))
            ox, oy = (thumb_w - nw) // 2, (thumb_h - nh) // 2
            resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            tile = Image.new("RGB", (thumb_w, thumb_h), (12, 14, 18))
            tile.paste(Image.fromarray(resized), (ox, oy))
            td = ImageDraw.Draw(tile)
            for pl in sample.plates:
                bx1, by1, bx2, by2 = pl.bbox_xyxy
                dx1 = ox + int(round(bx1 * scale))
                dy1 = oy + int(round(by1 * scale))
                dx2 = ox + int(round(bx2 * scale))
                dy2 = oy + int(round(by2 * scale))
                color = (34, 197, 94) if pl.readable else (245, 158, 11)
                td.rectangle([dx1, dy1, dx2, dy2], outline=color, width=2)

        sheet.paste(tile, (x0, y0))
        gt_txt = (
            ", ".join((p.text_key or p.text_raw or "?") for p in sample.plates)
            if sample.plates
            else "NEGATIVNA (bez tablice)"
        )
        cond_txt = ",".join(sample.conditions[:3])
        rev_tag = "REV:DA" if sample.annotation_reviewed else "REV:NE"
        draw.text((x0 + 2, y0 + thumb_h + 4), f"{sample.sample_id} [{rev_tag}]", fill=(248, 250, 252), font=font)
        draw.text((x0 + 2, y0 + thumb_h + 20), f"GT: {gt_txt[:38]}", fill=(134, 239, 172), font=font)
        draw.text((x0 + 2, y0 + thumb_h + 36), f"{sample.origin_type} | {cond_txt[:30]}", fill=(148, 163, 184), font=font)
        draw.text((x0 + 2, y0 + thumb_h + 50), f"src: {sample.source[:22]} | grp: {sample.group_id[:16]}", fill=(100, 116, 139), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Izradi kontaktni list iz JSONL manifesta.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cols", type=int, default=4)
    args = parser.parse_args(argv)

    samples = read_manifest_jsonl(args.manifest, dataset_root=args.dataset_root)
    out = make_contact_sheet(samples, dataset_root=args.dataset_root, output_path=args.output, cols=args.cols)
    print(f"Kontaktni list spremljen: {out} ({len(samples)} uzoraka).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
