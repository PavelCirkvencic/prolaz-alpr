"""Matematičke evaluacijske metrike: IoU matching, detekcija, E2E, OCR, CER, coverage, epizode i latencije (EVAL-002..009, 018)."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any

from prolaz.domain.normalization import normalize_plate
from prolaz.evaluation.models import EpisodeEvaluationRecord, PredictedPlate, SampleEvaluationRecord
from prolaz.evaluation.statistics import group_bootstrap_ci, wilson_interval
from prolaz.vision.geometry import compute_iou

PERCENTILE_METHOD = "linear_interpolation_inclusive"


def levenshtein_distance(a: str, b: str) -> int:
    """Egzaktna Levenshteinova udaljenost između dva niza (EVAL-006)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


@dataclass(frozen=True)
class MatchedPair:
    pred_index: int
    gt_index: int
    iou: float


def match_predictions_to_gt(
    pred_bboxes: list[tuple[int, int, int, int]],
    gt_bboxes: list[tuple[int, int, int, int]],
    *,
    iou_threshold: float = 0.50,
) -> tuple[list[MatchedPair], list[int], list[int]]:
    """Jednoznačno 1-na-1 geometrijsko pridruživanje po IoU (EVAL-002).

    - OCR tekst NIKADA ne sudjeluje u pridruživanju.
    - Maksimalizira broj valjanih parova (IoU >= threshold), a među jednakim kardinalitetima
      maksimalizira zbroj IoU vrijednosti uz determinističko razrješenje po indeksima.
    - Vraća `(matched_pairs, unmatched_pred_indices, unmatched_gt_indices)`.
    """
    n_p = len(pred_bboxes)
    n_g = len(gt_bboxes)
    if n_p == 0 or n_g == 0:
        return [], list(range(n_p)), list(range(n_g))

    edges: list[list[tuple[int, float]]] = [[] for _ in range(n_p)]
    for pi, pb in enumerate(pred_bboxes):
        for gi, gb in enumerate(gt_bboxes):
            iou = compute_iou(pb, gb)
            if iou >= iou_threshold:
                edges[pi].append((gi, iou))
        edges[pi].sort(key=lambda item: (-item[1], item[0]))

    # Pravokutni Hungarian algoritam, O(n_p * (n_g+n_p)^2).
    # Bonus veći od ukupnog mogućeg IoU-a prvo maksimalizira kardinalitet,
    # zatim IoU. Dummy stupci dopuštaju nepridruženu predikciju.
    bonus = min(n_p, n_g) + 1.0
    weights = [{gi: iou for gi, iou in row} for row in edges]
    n_cols = n_g + n_p
    u = [0.0] * (n_p + 1)
    v = [0.0] * (n_cols + 1)
    col_row = [0] * (n_cols + 1)
    previous = [0] * (n_cols + 1)
    for row in range(1, n_p + 1):
        col_row[0] = row
        col = 0
        minimum = [float("inf")] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[col] = True
            active_row = col_row[col]
            delta, next_col = float("inf"), 0
            for candidate in range(1, n_cols + 1):
                if used[candidate]:
                    continue
                iou = weights[active_row - 1].get(candidate - 1)
                cost = -(bonus + iou) if iou is not None else 0.0
                reduced = cost - u[active_row] - v[candidate]
                if reduced < minimum[candidate]:
                    minimum[candidate] = reduced
                    previous[candidate] = col
                if minimum[candidate] < delta:
                    delta, next_col = minimum[candidate], candidate
            for candidate in range(n_cols + 1):
                if used[candidate]:
                    u[col_row[candidate]] += delta
                    v[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            col = next_col
            if col_row[col] == 0:
                break
        while col:
            old_col = previous[col]
            col_row[col] = col_row[old_col]
            col = old_col
    matched = [
        MatchedPair(col_row[gi + 1] - 1, gi, weights[col_row[gi + 1] - 1][gi])
        for gi in range(n_g)
        if col_row[gi + 1] and gi in weights[col_row[gi + 1] - 1]
    ]

    matched_p = {m.pred_index for m in matched}
    matched_g = {m.gt_index for m in matched}
    unmatched_p = [i for i in range(n_p) if i not in matched_p]
    unmatched_g = [i for i in range(n_g) if i not in matched_g]
    return matched, unmatched_p, unmatched_g


def _safe_ratio(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round(num / den, 6)


def _gt_normalized_key(gt_plate: dict[str, Any], profile: str) -> str | None:
    if gt_plate.get("text_key"):
        return str(gt_plate["text_key"])
    raw = gt_plate.get("text_raw")
    if raw is None:
        return None
    norm = normalize_plate(str(raw), profile=profile)
    return norm.normalized_key if norm.valid else None


def _pred_normalized_key(pred: PredictedPlate, profile: str) -> str | None:
    if pred.normalized_key is not None:
        return pred.normalized_key
    if pred.raw_text is None:
        return None
    norm = normalize_plate(pred.raw_text, profile=profile)
    return norm.normalized_key if norm.valid else None


def compute_detection_metrics(
    records: list[SampleEvaluationRecord],
    *,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Izračunava TP/FP/FN, Precision, Recall, F1 i lažne detekcije na negativnim slikama (EVAL-003)."""
    tp = 0
    fp = 0
    fn = 0
    neg_images = 0
    neg_false_detections = 0
    neg_images_with_fp = 0

    for rec in records:
        gt_boxes = [tuple(int(v) for v in g["bbox_xyxy"]) for g in rec.gt_plates]
        pred_boxes = [p.bbox_xyxy for p in rec.predictions]

        if len(gt_boxes) == 0:
            neg_images += 1
            if len(pred_boxes) > 0:
                neg_false_detections += len(pred_boxes)
                neg_images_with_fp += 1

        if rec.status == "ERROR":
            # Greška dekodiranja slike: svi GT pravokutnici u toj slici ostaju FN (ne ispadaju iz nazivnika!)
            fn += len(gt_boxes)
            continue

        matched, unm_p, unm_g = match_predictions_to_gt(
            pred_boxes, gt_boxes, iou_threshold=iou_threshold
        )
        tp += len(matched)
        fp += len(unm_p)
        fn += len(unm_g)

    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1: float | None = None
    if precision is not None and recall is not None:
        f1 = round(2.0 * precision * recall / (precision + recall), 6) if precision + recall else 0.0

    return {
        "iou_threshold": iou_threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "negative_image_count": neg_images,
        "negative_false_detections": neg_false_detections,
        "negative_images_with_fp": neg_images_with_fp,
        "note": "Fiksni prag IoU (nije AP/mAP); nulti nazivnik vraća null (N/A).",
    }


def _compute_slice_metrics(
    records: list[SampleEvaluationRecord],
    *,
    iou_threshold: float = 0.50,
    secondary_iou_threshold: float = 0.75,
    readable_only: bool = False,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Računa sve metrike (detekcija, E2E, OCR-on-matched, CER, coverage/abstention, Wilson/bootstrap) za podskup."""
    if readable_only:
        readable_records = []
        for rec in records:
            indices = [i for i, g in enumerate(rec.gt_plates) if g.get("readable", True)]
            if rec.gt_plates and not indices:
                continue
            if rec.mode == "ocr_oracle":
                predictions = tuple(rec.predictions[i] for i in indices if i < len(rec.predictions))
            else:
                pairs, _, _ = match_predictions_to_gt(
                    [p.bbox_xyxy for p in rec.predictions],
                    [tuple(g["bbox_xyxy"]) for g in rec.gt_plates],
                    iou_threshold=iou_threshold,
                )
                ignored = {m.pred_index for m in pairs if m.gt_index not in indices}
                predictions = tuple(p for i, p in enumerate(rec.predictions) if i not in ignored)
            readable_records.append(replace(
                rec, gt_plates=tuple(rec.gt_plates[i] for i in indices), predictions=predictions,
            ))
        records = readable_records
    det_primary = compute_detection_metrics(records, iou_threshold=iou_threshold)
    det_secondary = compute_detection_metrics(records, iou_threshold=secondary_iou_threshold)

    total_gt_plates = 0
    matched_gt_plates = 0
    unmatched_gt_plates = 0
    e2e_exact_matches = 0
    matched_ocr_exact_matches = 0

    accepted_count = 0
    accepted_correct = 0
    abstained_count = 0

    cer_edit_sum = 0
    cer_gt_len_sum = 0
    cer_plate_count = 0

    error_images = 0
    grouped_e2e_outcomes: dict[str, list[float]] = defaultdict(list)

    for rec in records:
        if rec.status == "ERROR":
            error_images += 1

        gts = [
            g
            for g in rec.gt_plates
            if (not readable_only) or bool(g.get("readable", True))
        ]
        if not gts:
            continue

        gt_boxes = [tuple(int(v) for v in g["bbox_xyxy"]) for g in gts]
        pred_boxes = [p.bbox_xyxy for p in rec.predictions]

        if rec.status == "ERROR":
            matched_pairs: list[MatchedPair] = []
        elif rec.mode == "ocr_oracle":
            # U ocr_oracle režimu predikcija i odgovara GT-u i (bez detekcijskog matchera)
            matched_pairs = [
                MatchedPair(pred_index=i, gt_index=i, iou=1.0)
                for i in range(min(len(pred_boxes), len(gt_boxes)))
            ]
        else:
            matched_pairs, _, _ = match_predictions_to_gt(
                pred_boxes, gt_boxes, iou_threshold=iou_threshold
            )

        pair_by_gt = {m.gt_index: m for m in matched_pairs}

        for gi, gt in enumerate(gts):
            total_gt_plates += 1
            gt_key = _gt_normalized_key(gt, rec.profile)
            pair = pair_by_gt.get(gi)

            if pair is None:
                unmatched_gt_plates += 1
                abstained_count += 1
                grouped_e2e_outcomes[rec.group_id].append(0.0)
                if gt_key:
                    cer_edit_sum += levenshtein_distance("", gt_key)
                    cer_gt_len_sum += len(gt_key)
                    cer_plate_count += 1
                continue

            matched_gt_plates += 1
            pred = rec.predictions[pair.pred_index]
            pred_key = _pred_normalized_key(pred, rec.profile)

            is_exact_raw = (gt_key is not None) and (pred_key == gt_key)
            if is_exact_raw:
                matched_ocr_exact_matches += 1

            # Coverage / selective accuracy / abstention (EVAL-007)
            if pred.accepted and pred_key is not None:
                accepted_count += 1
                if is_exact_raw:
                    accepted_correct += 1
                    e2e_exact_matches += 1
                    grouped_e2e_outcomes[rec.group_id].append(1.0)
                else:
                    grouped_e2e_outcomes[rec.group_id].append(0.0)
            else:
                abstained_count += 1
                grouped_e2e_outcomes[rec.group_id].append(0.0)

            # Mikro CER: ne-prihvaćena / nedostajuća predikcija tretira se kao prazan niz ako nema teksta
            if gt_key:
                pred_for_cer = pred_key if pred_key is not None else (pred.raw_text or "")
                cer_edit_sum += levenshtein_distance(pred_for_cer, gt_key)
                cer_gt_len_sum += len(gt_key)
                cer_plate_count += 1

    e2e_acc = _safe_ratio(e2e_exact_matches, total_gt_plates)
    ocr_on_matched = _safe_ratio(matched_ocr_exact_matches, matched_gt_plates)
    micro_cer = round(cer_edit_sum / cer_gt_len_sum, 6) if cer_gt_len_sum > 0 else None
    coverage = _safe_ratio(accepted_count, total_gt_plates)
    selective_acc = _safe_ratio(accepted_correct, accepted_count)
    abstention_rate = _safe_ratio(abstained_count, total_gt_plates)

    groups_all = {r.group_id for r in records}
    wilson = wilson_interval(e2e_exact_matches, total_gt_plates)
    boot = group_bootstrap_ci(grouped_e2e_outcomes, seed=seed)

    return {
        "image_count": len(records),
        "group_count": len(groups_all),
        "error_image_count": error_images,
        "readable_only": readable_only,
        "detection_primary": det_primary,
        "detection_secondary": det_secondary,
        "e2e_plate_accuracy": {
            "exact_matches": e2e_exact_matches,
            "total_gt_plates": total_gt_plates,
            "rate": e2e_acc,
            "wilson_95": wilson.to_dict(),
            "group_bootstrap_95": boot.to_dict(),
        },
        "ocr_exact_match_on_matched_detections": {
            "exact_matches": matched_ocr_exact_matches,
            "matched_gt_plates": matched_gt_plates,
            "unmatched_gt_plates": unmatched_gt_plates,
            "rate": ocr_on_matched,
            "note": "Računato samo nad geometrijski pridruženim detekcijama — NIJE ukupna E2E točnost.",
        },
        "micro_cer": {
            "total_edit_distance": cer_edit_sum,
            "total_gt_chars": cer_gt_len_sum,
            "plate_count": cer_plate_count,
            "cer": micro_cer,
            "note": "Mikro CER = sum(Levenshtein) / sum(len(GT)); može biti > 1.0 bez clampanja.",
        },
        "coverage_and_abstention": {
            "accepted": accepted_count,
            "accepted_correct": accepted_correct,
            "abstained": abstained_count,
            "total_gt_plates": total_gt_plates,
            "coverage": coverage,
            "selective_accuracy": selective_acc,
            "abstention_rate": abstention_rate,
        },
    }


def _percentile_linear(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 3)
    pos = (q / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    val = s[lo] if lo == hi else s[lo] + (pos - lo) * (s[hi] - s[lo])
    return round(val, 3)


def summarize_latencies(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "n": 0,
            "p50_ms": None,
            "p95_ms": None,
            "mean_ms": None,
            "min_ms": None,
            "max_ms": None,
            "percentile_method": PERCENTILE_METHOD,
        }
    return {
        "n": len(values),
        "p50_ms": _percentile_linear(values, 50.0),
        "p95_ms": _percentile_linear(values, 95.0),
        "mean_ms": round(sum(values) / len(values), 3),
        "min_ms": round(min(values), 3),
        "max_ms": round(max(values), 3),
        "percentile_method": PERCENTILE_METHOD,
    }


def compute_latency_metrics(records: list[SampleEvaluationRecord]) -> dict[str, Any]:
    """Odvojeno računa cold/warm, detect/OCR/total latencije i broj error/timeout uzoraka (EVAL-009)."""
    cold = [r for r in records if r.is_cold_start and r.status != "ERROR"]
    warm = [r for r in records if (not r.is_cold_start) and r.status != "ERROR"]
    errors = sum(1 for r in records if r.status == "ERROR")

    def _bundle(subset: list[SampleEvaluationRecord]) -> dict[str, Any]:
        return {
            "detect": summarize_latencies([r.detect_ms for r in subset if r.detect_ms is not None]),
            "ocr": summarize_latencies([r.ocr_ms for r in subset if r.ocr_ms is not None]),
            "total": summarize_latencies([r.total_ms for r in subset if r.total_ms is not None]),
        }

    return {
        "percentile_method": PERCENTILE_METHOD,
        "warm": _bundle(warm),
        "cold": _bundle(cold),
        "error_count": errors,
        "total_records": len(records),
    }


def compute_full_evaluation_metrics(
    records: list[SampleEvaluationRecord],
    *,
    mode: str,
    primary_iou_threshold: float = 0.50,
    secondary_iou_threshold: float = 0.75,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Potpuna hijerarhijska evaluacija s odvojenim porijeklima, uvjetima i čitljivosti (EVAL-008)."""
    by_origin: dict[str, list[SampleEvaluationRecord]] = defaultdict(list)
    by_primary_cond: dict[str, list[SampleEvaluationRecord]] = defaultdict(list)
    by_tag: dict[str, list[SampleEvaluationRecord]] = defaultdict(list)

    for r in records:
        by_origin[r.origin_type].append(r)
        by_primary_cond[f"{r.origin_type}::{r.primary_condition}"].append(r)
        for tag in set(r.conditions):
            by_tag[f"{r.origin_type}::{tag}"].append(r)

    return {
        "mode": mode,
        "is_oracle_mode": mode == "ocr_oracle",
        "overall_all_samples": _compute_slice_metrics(
            records,
            iou_threshold=primary_iou_threshold,
            secondary_iou_threshold=secondary_iou_threshold,
            readable_only=False,
            seed=seed,
        ),
        "overall_readable_only": _compute_slice_metrics(
            records,
            iou_threshold=primary_iou_threshold,
            secondary_iou_threshold=secondary_iou_threshold,
            readable_only=True,
            seed=seed,
        ),
        "by_origin_type": {
            orig: {
                "all": _compute_slice_metrics(
                    sub,
                    iou_threshold=primary_iou_threshold,
                    secondary_iou_threshold=secondary_iou_threshold,
                    readable_only=False,
                    seed=seed,
                ),
                "readable_only": _compute_slice_metrics(
                    sub,
                    iou_threshold=primary_iou_threshold,
                    secondary_iou_threshold=secondary_iou_threshold,
                    readable_only=True,
                    seed=seed,
                ),
            }
            for orig, sub in sorted(by_origin.items())
        },
        "by_primary_condition_non_overlapping": {
            k: _compute_slice_metrics(
                sub,
                iou_threshold=primary_iou_threshold,
                secondary_iou_threshold=secondary_iou_threshold,
                readable_only=False,
                seed=seed,
            )
            for k, sub in sorted(by_primary_cond.items())
        },
        "by_condition_tag_overlapping": {
            "overlapping_tags_note": (
                "Pojedina slika može imati više oznaka uvjeta; nazivnici ovih skupina se preklapaju "
                "i NE zbrajaju se u ukupan broj slika."
            ),
            "groups": {
                k: _compute_slice_metrics(
                    sub,
                    iou_threshold=primary_iou_threshold,
                    secondary_iou_threshold=secondary_iou_threshold,
                    readable_only=False,
                    seed=seed,
                )
                for k, sub in sorted(by_tag.items())
            },
        },
        "latency": compute_latency_metrics(records),
    }


def compute_episode_access_metrics(
    episodes: list[EpisodeEvaluationRecord],
) -> dict[str, Any]:
    """Izračunava epizodne pogreške kontrole pristupa (EVAL-018, SDD §20.6).

    Jedinica je EPIZODA, ne kadar.
    - `manual_override_used=True` isključuje epizodu iz automatskih ALPR uspjeha i broji je zasebno.
    - `no_decision` za dopuštenu epizodu ulazi u `operational_miss` (ne u `false_allow`).
    - Timeout epizode ne ulaze u medijan/p95 latencije kao 0 ms; broje se u `timeout_count`.
    """
    auto_eps = [e for e in episodes if not e.manual_override_used]
    manual_eps = [e for e in episodes if e.manual_override_used]

    allowed_gt_count = 0
    disallowed_gt_count = 0

    correct_allow = 0
    false_allow = 0
    wrong_plate_allow = 0
    false_deny = 0
    no_decision_allowed = 0
    no_decision_disallowed = 0
    duplicate_commands = 0
    timeout_count = 0
    decision_latencies: list[float] = []

    for ep in auto_eps:
        if ep.open_commands_emitted > 1:
            duplicate_commands += ep.open_commands_emitted - 1
        if ep.timed_out or ep.decided_status == "NO_DECISION":
            timeout_count += 1
        elif ep.time_to_decision_ms is not None:
            decision_latencies.append(ep.time_to_decision_ms)

        emitted_open = ep.open_commands_emitted > 0

        if ep.expected_allowed:
            allowed_gt_count += 1
            if emitted_open:
                if ep.gt_plate_key is not None and ep.decided_plate_key == ep.gt_plate_key:
                    correct_allow += 1
                else:
                    wrong_plate_allow += 1
            elif ep.decided_status == "NO_DECISION" or ep.timed_out:
                no_decision_allowed += 1
            else:
                false_deny += 1
        else:
            disallowed_gt_count += 1
            if emitted_open:
                false_allow += 1
            elif ep.decided_status == "NO_DECISION" or ep.timed_out:
                no_decision_disallowed += 1

    operational_misses = false_deny + no_decision_allowed + wrong_plate_allow
    return {
        "total_episodes": len(episodes),
        "automatic_episodes": len(auto_eps),
        "manual_override_episodes_excluded": len(manual_eps),
        "allowed_episodes": allowed_gt_count,
        "disallowed_episodes": disallowed_gt_count,
        "correct_allow": correct_allow,
        "false_allow": false_allow,
        "wrong_plate_allow": wrong_plate_allow,
        "false_deny": false_deny,
        "no_decision_allowed": no_decision_allowed,
        "no_decision_disallowed": no_decision_disallowed,
        "no_decision_total": no_decision_allowed + no_decision_disallowed,
        "duplicate_commands": duplicate_commands,
        "false_allow_rate": _safe_ratio(false_allow, disallowed_gt_count),
        "operational_miss_rate": _safe_ratio(operational_misses, allowed_gt_count),
        "timeout_count": timeout_count,
        "time_to_decision_latency": summarize_latencies(decision_latencies),
        "note": (
            "Jedinica je epizoda; 0 false_allow na malom uzorku nije dokaz nulte stope u primjeni. "
            "Timeout nije nulta latencija."
        ),
    }
