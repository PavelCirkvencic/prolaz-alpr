"""Spremanje potpune mape evaluacijskog pokusa (EVAL-019, SDD §20.10)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from prolaz.evaluation.models import SampleEvaluationRecord


def save_evaluation_bundle(
    output_dir: Path | str,
    *,
    run_info: dict[str, Any],
    records: list[SampleEvaluationRecord],
    metrics: dict[str, Any],
) -> dict[str, Path]:
    """Sprema run.json, predictions.jsonl, metrics.json i metrics_by_condition.csv u output_dir."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    run_path = out / "run.json"
    preds_path = out / "predictions.jsonl"
    metrics_path = out / "metrics.json"
    csv_path = out / "metrics_by_condition.csv"

    run_path.write_text(json.dumps(run_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with preds_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # CSV po (origin_type, primary_condition) + preklapajuće oznake jasno označene
    fieldnames = [
        "grouping_kind",
        "origin_type",
        "condition",
        "overlapping_tags",
        "image_count",
        "group_count",
        "error_image_count",
        "tp_50",
        "fp_50",
        "fn_50",
        "precision_50",
        "recall_50",
        "f1_50",
        "e2e_exact_matches",
        "e2e_total_gt",
        "e2e_rate",
        "wilson_lower",
        "wilson_upper",
        "ocr_matched_exact",
        "ocr_matched_total",
        "ocr_matched_rate",
        "micro_cer",
        "coverage",
        "selective_accuracy",
        "abstention_rate",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()

        def _emit_row(kind: str, origin: str, cond: str, overlapping: bool, m: dict[str, Any]) -> None:
            dp = m["detection_primary"]
            e2e = m["e2e_plate_accuracy"]
            ocr = m["ocr_exact_match_on_matched_detections"]
            cer = m["micro_cer"]
            cov = m["coverage_and_abstention"]
            writer.writerow(
                {
                    "grouping_kind": kind,
                    "origin_type": origin,
                    "condition": cond,
                    "overlapping_tags": overlapping,
                    "image_count": m["image_count"],
                    "group_count": m["group_count"],
                    "error_image_count": m["error_image_count"],
                    "tp_50": dp["tp"],
                    "fp_50": dp["fp"],
                    "fn_50": dp["fn"],
                    "precision_50": dp["precision"],
                    "recall_50": dp["recall"],
                    "f1_50": dp["f1"],
                    "e2e_exact_matches": e2e["exact_matches"],
                    "e2e_total_gt": e2e["total_gt_plates"],
                    "e2e_rate": e2e["rate"],
                    "wilson_lower": e2e["wilson_95"]["lower"],
                    "wilson_upper": e2e["wilson_95"]["upper"],
                    "ocr_matched_exact": ocr["exact_matches"],
                    "ocr_matched_total": ocr["matched_gt_plates"],
                    "ocr_matched_rate": ocr["rate"],
                    "micro_cer": cer["cer"],
                    "coverage": cov["coverage"],
                    "selective_accuracy": cov["selective_accuracy"],
                    "abstention_rate": cov["abstention_rate"],
                }
            )

        for orig, sub in metrics.get("by_origin_type", {}).items():
            _emit_row("origin_all", orig, "ALL", False, sub["all"])
            _emit_row("origin_readable", orig, "READABLE_ONLY", False, sub["readable_only"])

        for key, sub in metrics.get("by_primary_condition_non_overlapping", {}).items():
            orig, cond = key.split("::", 1) if "::" in key else ("unknown", key)
            _emit_row("primary_condition", orig, cond, False, sub)

        for key, sub in metrics.get("by_condition_tag_overlapping", {}).get("groups", {}).items():
            orig, cond = key.split("::", 1) if "::" in key else ("unknown", key)
            _emit_row("condition_tag", orig, cond, True, sub)

    return {
        "run_json": run_path,
        "predictions_jsonl": preds_path,
        "metrics_json": metrics_path,
        "metrics_by_condition_csv": csv_path,
    }
