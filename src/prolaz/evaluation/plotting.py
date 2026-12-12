"""Generiranje kontaktnog lista stvarnih pogrešaka i matplotlib grafikona (EVAL-022..024)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")  # Headless backend — siguran bez GUI prozora i unutar testova
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

from prolaz.evaluation.manifest import resolve_safe_dataset_path
from prolaz.vision.geometry import compute_iou


def generate_error_contact_sheet(
    predictions_jsonl: Path | str,
    *,
    dataset_root: Path | str,
    output_path: Path | str,
    max_items: int = 24,
    cols: int = 4,
    iou_threshold: float = 0.50,
) -> tuple[Path, int]:
    """Crta kontaktni list STVARNIH pogrešaka iz predictions.jsonl (EVAL-022).

    Uključuje samo stvarne pogreške: ERROR, promašene GT tablice (FN), pogrešan tekst (EM=False),
    odustajanja (ABSTAINED) i lažne detekcije na negativnim slikama (FP).
    """
    preds_path = Path(predictions_jsonl).expanduser().resolve()
    root = Path(dataset_root).expanduser().resolve()
    out_path = Path(output_path).expanduser().resolve()

    error_items: list[dict[str, Any]] = []
    for line in preds_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        gts = rec.get("gt_plates", [])
        preds = rec.get("predictions", [])

        reason: str | None = None
        best_iou: float | None = None
        pred_txt = preds[0].get("normalized_key") or preds[0].get("raw_text") if preds else None
        gt_txt = gts[0].get("text_key") or gts[0].get("text_raw") if gts else None

        if rec.get("status") == "ERROR":
            reason = f"ERROR: {rec.get('error_message', 'nečitljiva slika')}"
        elif not gts and preds:
            reason = f"LAŽNA DETEKCIJA (negativna): {pred_txt}"
        elif gts and not preds:
            reason = "PROMAŠAJ DETEKCIJE (FN)"
        elif gts and preds:
            best_iou = max(compute_iou(tuple(preds[0]["bbox_xyxy"]), tuple(g["bbox_xyxy"])) for g in gts)
            if best_iou < iou_threshold:
                reason = f"NISKI IoU ({best_iou:.2f})"
            elif not preds[0].get("accepted"):
                reason = f"ODUSTAJANJE (score={preds[0].get('ocr_score')})"
            elif pred_txt != gt_txt:
                reason = f"KRIVI OCR ({pred_txt} != {gt_txt})"

        if reason is not None:
            error_items.append(
                {
                    "record": rec,
                    "reason": reason,
                    "best_iou": best_iou,
                    "gt_txt": gt_txt or "NEGATIVNA",
                    "pred_txt": pred_txt or "—",
                }
            )

    selected = error_items[:max_items]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()

    if not selected:
        empty = Image.new("RGB", (720, 120), (24, 27, 32))
        d = ImageDraw.Draw(empty)
        d.text(
            (20, 48),
            "Nema zabilježenih pogrešaka u ovom skupu predikcija (0/n pogrešaka).",
            fill=(203, 213, 225),
            font=font,
        )
        empty.save(out_path)
        return out_path, 0

    thumb_w, thumb_h, cap_h, pad, header_h = 320, 200, 82, 12, 42
    cols = max(1, min(cols, len(selected)))
    rows = math.ceil(len(selected) / cols)
    sheet = Image.new("RGB", (cols * (thumb_w + pad) + pad, header_h + rows * (thumb_h + cap_h + pad) + pad), (24, 27, 32))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (pad, 12),
        f"Galerija stvarnih pogrešaka ({len(selected)} od {len(error_items)} uočenih pogrešaka)",
        fill=(248, 250, 252),
        font=font,
    )

    for idx, item in enumerate(selected):
        rec = item["record"]
        r, c = divmod(idx, cols)
        x0 = pad + c * (thumb_w + pad)
        y0 = header_h + pad + r * (thumb_h + cap_h + pad)

        tile = Image.new("RGB", (thumb_w, thumb_h), (15, 18, 22))
        try:
            img_p = resolve_safe_dataset_path(root, rec["relative_path"])
            bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        except Exception:
            bgr = None

        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            oh, ow = rgb.shape[:2]
            scale = min(thumb_w / ow, thumb_h / oh)
            nw, nh = max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))
            ox, oy = (thumb_w - nw) // 2, (thumb_h - nh) // 2
            tile.paste(Image.fromarray(cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)), (ox, oy))
            td = ImageDraw.Draw(tile)
            for g in rec.get("gt_plates", []):
                bx1, by1, bx2, by2 = g["bbox_xyxy"]
                td.rectangle([ox + bx1 * scale, oy + by1 * scale, ox + bx2 * scale, oy + by2 * scale], outline=(34, 197, 94), width=2)
            for p in rec.get("predictions", []):
                bx1, by1, bx2, by2 = p["bbox_xyxy"]
                td.rectangle([ox + bx1 * scale, oy + by1 * scale, ox + bx2 * scale, oy + by2 * scale], outline=(239, 68, 68), width=2)
        else:
            td = ImageDraw.Draw(tile)
            td.text((12, thumb_h // 2), "SLIKA NIJE ČITLJIVA", fill=(248, 113, 113), font=font)

        sheet.paste(tile, (x0, y0))
        iou_str = f"IoU={item['best_iou']:.2f}" if item["best_iou"] is not None else "IoU=—"
        draw.text((x0 + 2, y0 + thumb_h + 4), f"{rec['sample_id']} | {rec['source'][:18]}", fill=(248, 250, 252), font=font)
        draw.text((x0 + 2, y0 + thumb_h + 20), f"GT: {item['gt_txt']}  |  Pred: {item['pred_txt']}", fill=(251, 191, 36), font=font)
        draw.text((x0 + 2, y0 + thumb_h + 36), f"{item['reason'][:42]}", fill=(248, 113, 113), font=font)
        draw.text((x0 + 2, y0 + thumb_h + 52), f"{iou_str} | {rec['origin_type']} | {rec['primary_condition']}", fill=(148, 163, 184), font=font)

    sheet.save(out_path)
    return out_path, len(error_items)


def plot_latency_distribution(
    series_by_label: dict[str, list[float]],
    *,
    output_png: Path | str,
    output_svg: Path | str | None = None,
    title: str = "Raspodjela latencije obrade kadra (topli prolazi)",
    warm_only_note: str = "Prikazana su samo zagrijana (warm) vremena; hladni start je odvojen.",
) -> dict[str, Path]:
    """Crta samostalan matplotlib boxplot latencija u milisekundama s brojem uzoraka n (EVAL-023)."""
    labels = [k for k, v in series_by_label.items() if v]
    data = [series_by_label[k] for k in labels]
    if not data:
        raise ValueError("Nema valjanih uzoraka latencije za crtanje grafa.")

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    bp = ax.boxplot(data, tick_labels=[f"{lbl}\n(n={len(vals)})" for lbl, vals in zip(labels, data, strict=True)], patch_artist=True)
    for box in bp["boxes"]:
        box.set(facecolor="#2563eb", alpha=0.35, edgecolor="#1d4ed8", linewidth=1.4)
    for med in bp["medians"]:
        med.set(color="#0f172a", linewidth=2.0)

    ax.set_ylabel("Vrijeme obrade (ms)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.text(0.5, 0.01, warm_only_note, ha="center", fontsize=8.5, color="#475569")
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    saved: dict[str, Path] = {}
    png_path = Path(output_png).expanduser().resolve()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=150)
    saved["png"] = png_path

    if output_svg is not None:
        svg_path = Path(output_svg).expanduser().resolve()
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(svg_path)
        saved["svg"] = svg_path

    plt.close(fig)
    return saved


def plot_quality_by_condition(
    metrics: dict[str, Any],
    *,
    output_png: Path | str,
    output_svg: Path | str | None = None,
    use_overlapping_tags: bool = False,
    title: str = "E2E točnost (Exact Match) po porijeklu i uvjetu",
) -> dict[str, Path]:
    """Crta stupčasti graf E2E EM k/n odvojeno po porijeklu i uvjetu uz 95% Wilsonov interval (EVAL-024)."""
    if use_overlapping_tags:
        source_map = metrics.get("by_condition_tag_overlapping", {}).get("groups", {})
        footer = "Napomena: oznake uvjeta se preklapaju — nazivnici skupina se NE zbrajaju u ukupan broj slika."
    else:
        source_map = metrics.get("by_primary_condition_non_overlapping", {})
        footer = "Prikazano odvojeno po (porijeklo :: primarni uvjet); sintetske i stvarne slike nisu stopljene."

    rows: list[tuple[str, float, float, float, str]] = []
    for key, sub in sorted(source_map.items()):
        e2e = sub["e2e_plate_accuracy"]
        n = int(e2e["total_gt_plates"])
        k = int(e2e["exact_matches"])
        if n <= 0:
            continue
        w = e2e["wilson_95"]
        p = float(w["proportion"]) * 100.0
        lo = float(w["lower"]) * 100.0
        hi = float(w["upper"]) * 100.0
        rows.append((key.replace("::", "\n"), p, max(0.0, p - lo), max(0.0, hi - p), f"{k}/{n}"))

    if not rows:
        raise ValueError("Nema uvjeta s barem jednim GT uzorkom za crtanje grafa kvalitete.")

    fig, ax = plt.subplots(figsize=(max(7.5, len(rows) * 1.35), 5.0), dpi=150)
    x = list(range(len(rows)))
    vals = [r[1] for r in rows]
    err_lo = [r[2] for r in rows]
    err_hi = [r[3] for r in rows]
    lbls = [r[0] for r in rows]
    counts = [r[4] for r in rows]

    colors = [
        "#16a34a" if lbl.startswith("real_photo") else ("#2563eb" if lbl.startswith("screen_capture") else "#d97706")
        for lbl in lbls
    ]
    bars = ax.bar(x, vals, yerr=[err_lo, err_hi], capsize=4, color=colors, alpha=0.82, edgecolor="#1e293b")
    for bar, cnt, v in zip(bars, counts, vals, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(103.0, v + 3.5),
            f"{cnt}\n({v:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("E2E Exact Match (%) + 95% Wilson CI")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.text(0.5, 0.01, footer, ha="center", fontsize=8.0, color="#475569")
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    saved: dict[str, Path] = {}
    png_path = Path(output_png).expanduser().resolve()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=150)
    saved["png"] = png_path

    if output_svg is not None:
        svg_path = Path(output_svg).expanduser().resolve()
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(svg_path)
        saved["svg"] = svg_path

    plt.close(fig)
    return saved
