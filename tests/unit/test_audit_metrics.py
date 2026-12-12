"""Provjere rubnih slučajeva metrika pronađenih tijekom funkcionalnog audita."""

from __future__ import annotations

import itertools
import random

import pytest

from prolaz.evaluation import metrics
from prolaz.evaluation.models import PredictedPlate, SampleEvaluationRecord


def _record(mode="image_e2e"):
    boxes = [(0, 0, 40, 20), (100, 0, 140, 20)]
    texts = ["ZG1234AB", "ST4821KM"]
    return SampleEvaluationRecord(
        sample_id="mixed", relative_path="mixed.png", source="audit_fixture",
        origin_type="synthetic", split="dev", group_id="mixed", profile="HR_DEMO",
        primary_condition="audit", conditions=("audit",), mode=mode, status="OK",
        gt_plates=tuple({"text_key": text, "bbox_xyxy": box, "readable": i == 1}
                        for i, (text, box) in enumerate(zip(texts, boxes, strict=True))),
        predictions=tuple(PredictedPlate(box, 0.9, text, text, 0.95, (0.95,) * 8, True, True)
                          for text, box in zip(texts, boxes, strict=True)),
        detect_ms=1, ocr_ms=1, total_ms=2,
    )


@pytest.mark.parametrize("mode", ["image_e2e", "ocr_oracle"])
def test_readable_subset_keeps_oracle_indices_and_detection_denominator(mode):
    result = metrics.compute_full_evaluation_metrics([_record(mode)], mode=mode)
    readable = result["overall_readable_only"]
    assert readable["e2e_plate_accuracy"]["exact_matches"] == 1
    assert readable["e2e_plate_accuracy"]["total_gt_plates"] == 1
    assert readable["detection_primary"]["tp"] == 1
    assert readable["detection_primary"]["fp"] == 0


def test_zero_precision_and_recall_have_zero_f1():
    from dataclasses import replace

    record = _record()
    record = replace(record, predictions=(replace(record.predictions[0], bbox_xyxy=(500, 500, 540, 520)),))
    result = metrics.compute_detection_metrics([record])
    assert result["precision"] == 0
    assert result["recall"] == 0
    assert result["f1"] == 0


def test_matching_matches_exhaustive_optimum_for_small_matrices(monkeypatch):
    rng = random.Random(20261212)
    for rows, cols in [(2, 3), (3, 2), (4, 4), (5, 3)]:
        matrix = [[rng.choice([0.0, 0.4, 0.5, 0.7, 0.9, 1.0]) for _ in range(cols)] for _ in range(rows)]
        monkeypatch.setattr(metrics, "compute_iou", lambda p, g, values=matrix: values[p[0]][g[0]])
        pairs, _, _ = metrics.match_predictions_to_gt(
            [(i, 0, 1, 1) for i in range(rows)], [(j, 0, 1, 1) for j in range(cols)],
        )
        best = (-1, -1.0)
        for assignment in itertools.product(range(-1, cols), repeat=rows):
            matched = [j for j in assignment if j >= 0]
            if len(matched) != len(set(matched)):
                continue
            if any(j >= 0 and matrix[i][j] < 0.5 for i, j in enumerate(assignment)):
                continue
            score = (len(matched), sum(matrix[i][j] for i, j in enumerate(assignment) if j >= 0))
            best = max(best, score)
        assert len(pairs) == best[0]
        assert sum(p.iou for p in pairs) == pytest.approx(best[1])


def test_twelve_overlapping_detections_do_not_require_factorial_search():
    box = (0, 0, 40, 20)
    pairs, missed_p, missed_g = metrics.match_predictions_to_gt([box] * 12, [box] * 12)
    assert len(pairs) == 12
    assert not missed_p and not missed_g
