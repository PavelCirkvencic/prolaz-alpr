"""Jedinični testovi evaluacijskih metrika s ručno provjerenim vrijednostima (EVAL-002..009, 012, 018)."""

from __future__ import annotations

import pytest

from prolaz.evaluation.metrics import (
    compute_detection_metrics,
    compute_episode_access_metrics,
    compute_full_evaluation_metrics,
    levenshtein_distance,
    match_predictions_to_gt,
)
from prolaz.evaluation.models import EpisodeEvaluationRecord, PredictedPlate, SampleEvaluationRecord


def _pred(
    bbox: tuple[int, int, int, int],
    key: str | None,
    *,
    score: float | None = 0.95,
    accepted: bool = True,
    raw: str | None = None,
) -> PredictedPlate:
    return PredictedPlate(
        bbox_xyxy=bbox,
        detection_score=0.90,
        raw_text=raw if raw is not None else key,
        normalized_key=key,
        ocr_score=score,
        char_scores=(score,) * len(key) if (score is not None and key) else None,
        valid_format=key is not None,
        accepted=accepted,
    )


def _rec(
    sid: str,
    gts: list[dict],
    preds: list[PredictedPlate],
    *,
    origin: str = "real_photo",
    cond: str = "good_light",
    tags: tuple[str, ...] | None = None,
    group: str | None = None,
    status: str = "OK",
    total_ms: float | None = 80.0,
    cold: bool = False,
) -> SampleEvaluationRecord:
    return SampleEvaluationRecord(
        sample_id=sid,
        relative_path=f"{sid}.png",
        source="manual_fixture",
        origin_type=origin,
        split="dev",
        group_id=group or f"grp_{sid}",
        profile="HR_DEMO",
        primary_condition=cond,
        conditions=tags or (cond,),
        mode="image_e2e",
        status=status,
        gt_plates=tuple(gts),
        predictions=tuple(preds),
        detect_ms=50.0 if total_ms is not None else None,
        ocr_ms=30.0 if total_ms is not None else None,
        total_ms=total_ms,
        is_cold_start=cold,
    )


def test_levenshtein_and_unclamped_cer_greater_than_one() -> None:
    assert levenshtein_distance("ABCDEF", "A") == 5
    # Ručni slučaj iz EVAL-006: pred="ABCDEF", GT="A" -> CER = 5 / 1 = 5.0 (NE smije biti clampano na 1.0!)
    rec = _rec(
        "cer1",
        [{"text_raw": "A", "text_key": "A", "bbox_xyxy": [10, 10, 110, 60], "readable": True}],
        [_pred((10, 10, 110, 60), "ABCDEF", accepted=True)],
    )
    m = compute_full_evaluation_metrics([rec], mode="image_e2e")
    cer = m["overall_all_samples"]["micro_cer"]
    assert cer["total_edit_distance"] == 5
    assert cer["total_gt_chars"] == 1
    assert cer["cer"] == pytest.approx(5.0)


def test_hand_calculated_detection_e2e_ocr_and_coverage_metrics() -> None:
    box = (10, 10, 110, 60)
    # 5 uzoraka s ručno izračunatim ishodima:
    # s1: točan bbox + točan tekst + duplikatna lažna predikcija na istoj slici (TP=1, FP=1, EM=1, accepted=1)
    # s2: točan bbox + 1 krivi znak (ZG1234AC vs ZG1234AB) (TP=1, EM=0, accepted=1, edit=1/8)
    # s3: promašaj detekcije (0 predikcija) (FN=1, EM=0, abstained=1, edit=8/8)
    # s4: točan bbox + točan tekst ali odustajanje (accepted=False) (TP=1, OCR_matched=1, E2E=0, abstained=1)
    # s5: negativna slika (0 GT) s 1 lažnom detekcijom (FP=1, neg_false_detections=1)
    records = [
        _rec(
            "s1",
            [{"text_raw": "ZG1234AB", "text_key": "ZG1234AB", "bbox_xyxy": list(box), "readable": True}],
            [_pred(box, "ZG1234AB", accepted=True), _pred((200, 10, 300, 60), "RI731MN", accepted=True)],
            total_ms=70.0,
        ),
        _rec(
            "s2",
            [{"text_raw": "ZG1234AB", "text_key": "ZG1234AB", "bbox_xyxy": list(box), "readable": True}],
            [_pred(box, "ZG1234AC", accepted=True)],
            total_ms=80.0,
        ),
        _rec(
            "s3",
            [{"text_raw": "ST4821KM", "text_key": "ST4821KM", "bbox_xyxy": list(box), "readable": True}],
            [],
            status="NO_DETECTION",
            total_ms=60.0,
        ),
        _rec(
            "s4",
            [{"text_raw": "RI731MN", "text_key": "RI731MN", "bbox_xyxy": list(box), "readable": True}],
            [_pred(box, "RI731MN", score=0.70, accepted=False)],
            status="ABSTAINED",
            total_ms=90.0,
        ),
        _rec(
            "s5",
            [],
            [_pred(box, "PU619AB", accepted=True)],
            total_ms=120.0,
            cold=True,
        ),
    ]

    # Geometrijsko pridruživanje: 1-na-1, bez utjecaja teksta
    matched, unm_p, unm_g = match_predictions_to_gt([box, box], [box], iou_threshold=0.50)
    assert len(matched) == 1 and len(unm_p) == 1 and len(unm_g) == 0

    m = compute_full_evaluation_metrics(records, mode="image_e2e")
    ov = m["overall_all_samples"]

    # Detekcija @ 0.50: TP=3 (s1, s2, s4), FP=2 (extra u s1 + neg u s5), FN=1 (s3)
    det = ov["detection_primary"]
    assert det["tp"] == 3 and det["fp"] == 2 and det["fn"] == 1
    assert det["precision"] == pytest.approx(3 / 5)
    assert det["recall"] == pytest.approx(3 / 4)
    assert det["negative_image_count"] == 1
    assert det["negative_false_detections"] == 1

    # E2E: samo s1 je (matched AND accepted AND exact) -> 1/4 = 0.25
    e2e = ov["e2e_plate_accuracy"]
    assert e2e["exact_matches"] == 1 and e2e["total_gt_plates"] == 4
    assert e2e["rate"] == pytest.approx(0.25)

    # OCR na pridruženima: s1 i s4 imaju točan tekst među 3 pridružene detekcije (s1, s2, s4) -> 2/3, uz 1 unmatched GT!
    ocr = ov["ocr_exact_match_on_matched_detections"]
    assert ocr["exact_matches"] == 2 and ocr["matched_gt_plates"] == 3 and ocr["unmatched_gt_plates"] == 1
    assert ocr["rate"] == pytest.approx(2 / 3, abs=1e-5)

    # Coverage / selective accuracy / abstention: accepted=2 (s1, s2), correct=1 (s1), abstained=2 (s3, s4)
    cov = ov["coverage_and_abstention"]
    assert cov["coverage"] == pytest.approx(2 / 4)
    assert cov["selective_accuracy"] == pytest.approx(1 / 2)
    assert cov["abstention_rate"] == pytest.approx(2 / 4)

    # Mikro CER: s1(0/8) + s2(1/8) + s3(8/8) + s4(0/7) = 9 / 31
    cer = ov["micro_cer"]
    assert cer["total_edit_distance"] == 9 and cer["total_gt_chars"] == 31
    assert cer["cer"] == pytest.approx(9 / 31, abs=1e-5)

    # Cold/warm latencije odvojene: warm ima 4 uzorka (60,70,80,90 -> p50=75), cold ima 1 uzorak (120)
    lat = m["latency"]
    assert lat["warm"]["total"]["n"] == 4
    assert lat["warm"]["total"]["p50_ms"] == pytest.approx(75.0)
    assert lat["cold"]["total"]["n"] == 1
    assert lat["cold"]["total"]["p50_ms"] == pytest.approx(120.0)

    # Zero denominator daje None (N/A), ne 1.0
    det_empty = compute_detection_metrics([], iou_threshold=0.50)
    assert det_empty["precision"] is None and det_empty["recall"] is None and det_empty["f1"] is None


def test_episode_access_metrics_counts_and_manual_exclusion() -> None:
    eps = [
        # 1. Ispravno dopuštena epizoda
        EpisodeEvaluationRecord("e1", "temporal_consensus", "g1", "screen_capture", "ENTRY", "ZG1234AB", True, "ALLOWED", "ZG1234AB", "ALLOWED", 1, False, 480.0, False, 6),
        # 2. Dopuštena epizoda bez odluke (timeout) -> operational miss, timeout_count+=1
        EpisodeEvaluationRecord("e2", "temporal_consensus", "g2", "screen_capture", "ENTRY", "ST4821KM", True, "ALLOWED", None, "NO_DECISION", 0, False, None, True, 8),
        # 3. Dopuštena epizoda s pogrešnom oznakom + duplikat naredbe -> wrong_plate_allow=1, duplicate_commands=1
        EpisodeEvaluationRecord("e3", "temporal_consensus", "g3", "screen_capture", "ENTRY", "ST4821KM", True, "ALLOWED", "ZG1234AB", "ALLOWED", 2, False, 520.0, False, 6),
        # 4. Nedopuštena epizoda koja je dobila OPEN -> false_allow=1
        EpisodeEvaluationRecord("e4", "temporal_consensus", "g4", "screen_capture", "ENTRY", "RI731MN", False, "BLOCKED", "ZG1234AB", "ALLOWED", 1, False, 500.0, False, 6),
        # 5. Nedopuštena epizoda ispravno odbijena
        EpisodeEvaluationRecord("e5", "temporal_consensus", "g5", "screen_capture", "ENTRY", "OS8402TK", False, "UNKNOWN", "OS8402TK", "UNKNOWN", 0, False, 450.0, False, 6),
        # 6. Manual override -> mora biti isključen iz automatskih metrika!
        EpisodeEvaluationRecord("e6", "temporal_consensus", "g6", "screen_capture", "ENTRY", "PU619AB", True, "ALLOWED", "PU619AB", "ALLOWED", 1, True, 100.0, False, 1),
    ]
    res = compute_episode_access_metrics(eps)
    assert res["automatic_episodes"] == 5
    assert res["manual_override_episodes_excluded"] == 1
    assert res["correct_allow"] == 1
    assert res["false_allow"] == 1
    assert res["wrong_plate_allow"] == 1
    assert res["no_decision_allowed"] == 1
    assert res["duplicate_commands"] == 1
    assert res["timeout_count"] == 1
    assert res["false_allow_rate"] == pytest.approx(1 / 2)
    assert res["operational_miss_rate"] == pytest.approx(2 / 3, abs=1e-5)
    assert res["time_to_decision_latency"]["n"] == 4  # timeout (e2) i manual (e6) nisu unutra!
