"""Reproducibilni evaluacijski runner za image_e2e i ocr_oracle bez rampe/dopuštenja (EVAL-014, 015, 021)."""

from __future__ import annotations

import datetime
import hashlib
import platform
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from prolaz import __version__
from prolaz.config import AppConfig
from prolaz.domain.models import FramePacket
from prolaz.evaluation.manifest import (
    ManifestSample,
    read_manifest_jsonl,
    resolve_safe_dataset_path,
)
from prolaz.evaluation.metrics import compute_full_evaluation_metrics
from prolaz.evaluation.models import PredictedPlate, SampleEvaluationRecord
from prolaz.evaluation.results import save_evaluation_bundle
from prolaz.run_metadata import compute_config_hash, detect_git_commit
from prolaz.vision.engine import AlprEngine
from prolaz.vision.geometry import clip_bbox_xyxy


@dataclass(frozen=True)
class EvaluationRunOutcome:
    run_info: dict[str, Any]
    metrics: dict[str, Any]
    output_files: dict[str, Path]
    incomplete: bool


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _warp_corners_crop(img_bgr: np.ndarray, corners_xy: tuple[tuple[float, float], ...]) -> np.ndarray | None:
    """Perspektivni izrez isključivo iz GT kutova u ocr_oracle režimu (SDD §10.3)."""
    pts = np.array(corners_xy, dtype=np.float32)
    if pts.shape != (4, 2):
        return None
    w_top = float(np.linalg.norm(pts[1] - pts[0]))
    w_bot = float(np.linalg.norm(pts[2] - pts[3]))
    h_left = float(np.linalg.norm(pts[3] - pts[0]))
    h_right = float(np.linalg.norm(pts[2] - pts[1]))
    out_w = max(16, int(round(max(w_top, w_bot))))
    out_h = max(8, int(round(max(h_left, h_right))))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(img_bgr, mat, (out_w, out_h))


def _is_prediction_accepted(
    *,
    valid_format: bool,
    normalized_key: str | None,
    ocr_score: float | None,
    char_scores: tuple[float, ...] | None,
    config: AppConfig,
) -> bool:
    if not valid_format or not normalized_key:
        return False
    if ocr_score is None or ocr_score < config.vision.ocr_score_threshold:
        return False
    if config.vision.char_min_score_threshold is not None and char_scores is not None:
        if not char_scores or min(char_scores) < config.vision.char_min_score_threshold:
            return False
    return True


class Evaluator:
    """Offline evaluator nad manifestom slika (NIKADA ne prima PermissionRepository ni BarrierAdapter)."""

    def __init__(self, engine: AlprEngine, config: AppConfig) -> None:
        self._engine = engine
        self._config = config

    def run(
        self,
        *,
        manifest_path: Path | str,
        dataset_root: Path | str,
        output_dir: Path | str,
        mode: str = "image_e2e",
        use_gt_corners_in_oracle: bool = False,
        warmup_first: bool = True,
        stop_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> EvaluationRunOutcome:
        """Izvodi evaluaciju svih uzoraka iz manifesta uz sigurno očuvanje djelomičnih rezultata pri prekidu."""
        if mode not in {"image_e2e", "ocr_oracle"}:
            raise ValueError(f"Nepodržan evaluacijski režim: '{mode}' (očekivano image_e2e ili ocr_oracle).")

        mpath = Path(manifest_path).expanduser().resolve()
        root = Path(dataset_root).expanduser().resolve()
        out_dir = Path(output_dir).expanduser().resolve()
        if any((out_dir / name).exists() for name in (
            "run.json", "predictions.jsonl", "metrics.json", "metrics_by_condition.csv"
        )):
            raise ValueError("Izlazna mapa već sadrži pokus. Odaberite novu mapu radi očuvanja rezultata.")

        samples: list[ManifestSample] = read_manifest_jsonl(mpath, dataset_root=root)
        manifest_sha = _sha256_file(mpath)
        started_iso = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds").replace("+00:00", "Z")

        warmup_info = self._engine.warmup() if warmup_first else None
        engine_meta = self._engine.metadata()

        records: list[SampleEvaluationRecord] = []
        interrupted = False
        error_count = 0

        try:
            for idx, sample in enumerate(samples, start=1):
                if stop_check is not None and stop_check():
                    interrupted = True
                    break

                is_cold = (idx == 1) and (not warmup_first)
                rec = self._evaluate_one_sample(
                    sample,
                    index=idx,
                    dataset_root=root,
                    mode=mode,
                    use_gt_corners_in_oracle=use_gt_corners_in_oracle,
                    is_cold_start=is_cold,
                )
                if rec.status == "ERROR":
                    error_count += 1
                records.append(rec)
                if progress_callback is not None:
                    progress_callback(idx, len(samples), sample.sample_id)
        except KeyboardInterrupt:
            interrupted = True

        incomplete = interrupted or (len(records) < len(samples))
        finished_iso = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds").replace("+00:00", "Z")

        metrics = compute_full_evaluation_metrics(
            records,
            mode=mode,
            primary_iou_threshold=self._config.evaluation.primary_iou_threshold,
            secondary_iou_threshold=self._config.evaluation.secondary_iou_threshold,
            seed=self._config.evaluation.seed,
        )

        run_info: dict[str, Any] = {
            "schema_version": 1,
            "mode": mode,
            "is_oracle_mode": mode == "ocr_oracle",
            "use_gt_corners_in_oracle": bool(use_gt_corners_in_oracle) if mode == "ocr_oracle" else False,
            "started_at_utc": started_iso,
            "finished_at_utc": finished_iso,
            "app_version": __version__,
            "git_commit": detect_git_commit(),
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "manifest_path": str(mpath),
            "dataset_root": str(root),
            "manifest_sha256": manifest_sha,
            "config_hash": compute_config_hash(self._config),
            "config": asdict(self._config),
            "seed": self._config.evaluation.seed,
            "engine": {
                "engine_kind": engine_meta.engine_kind,
                "is_test_double": engine_meta.is_test_double,
                "detector_model": engine_meta.detector_model,
                "ocr_model": engine_meta.ocr_model,
                "requested_provider": engine_meta.requested_provider,
                "detector_actual_providers": list(engine_meta.detector_actual_providers),
                "ocr_actual_providers": list(engine_meta.ocr_actual_providers),
                "detector_sha256": engine_meta.detector_sha256,
                "ocr_sha256": engine_meta.ocr_sha256,
                "ocr_config_sha256": engine_meta.ocr_config_sha256,
                "offline_only": engine_meta.offline_only,
            },
            "warmup": warmup_info,
            "incomplete": incomplete,
            "interrupted": interrupted,
            "counts": {
                "expected": len(samples),
                "processed": len(records),
                "errors": error_count,
            },
            "roi_used": "FULL_FRAME",
            "note": (
                "UPOZORENJE: Djelomični (incomplete) pokus — ne koristiti kao konačnu full-test metriku."
                if incomplete
                else (
                    "UPOZORENJE: Pokrenuto s test-double engineom — NIJE empirijska ALPR evaluacija."
                    if engine_meta.is_test_double
                    else "Potpuni offline evaluacijski pokus bez pristupa dopuštenjima ili rampi."
                )
            ),
        }

        files = save_evaluation_bundle(
            out_dir,
            run_info=run_info,
            records=records,
            metrics=metrics,
        )
        return EvaluationRunOutcome(
            run_info=run_info,
            metrics=metrics,
            output_files=files,
            incomplete=incomplete,
        )

    def _evaluate_one_sample(
        self,
        sample: ManifestSample,
        *,
        index: int,
        dataset_root: Path,
        mode: str,
        use_gt_corners_in_oracle: bool,
        is_cold_start: bool,
    ) -> SampleEvaluationRecord:
        gt_dicts = tuple(p.to_dict() for p in sample.plates)
        try:
            img_path = resolve_safe_dataset_path(dataset_root, sample.relative_path)
            img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img_bgr is None or img_bgr.size == 0 or img_bgr.dtype != np.uint8:
                raise ValueError(f"Nije moguće dekodirati sliku '{sample.relative_path}'.")
        except Exception as exc:
            return SampleEvaluationRecord(
                sample_id=sample.sample_id,
                relative_path=sample.relative_path,
                source=sample.source,
                origin_type=sample.origin_type,
                split=sample.split,
                group_id=sample.group_id,
                profile=sample.profile,
                primary_condition=sample.primary_condition,
                conditions=sample.conditions,
                mode=mode,
                status="ERROR",
                gt_plates=gt_dicts,
                predictions=(),
                detect_ms=None,
                ocr_ms=None,
                total_ms=None,
                is_cold_start=is_cold_start,
                error_message=str(exc),
                license_ref=sample.license_ref,
                parent_id=sample.parent_id,
            )

        if mode == "ocr_oracle":
            return self._evaluate_oracle(
                sample,
                img_bgr=img_bgr,
                gt_dicts=gt_dicts,
                use_gt_corners=use_gt_corners_in_oracle,
                is_cold_start=is_cold_start,
            )

        # image_e2e: naziv datoteke i GT NIKADA ne ulaze u predict!
        packet = FramePacket(
            source_id="eval_image_e2e",
            source_epoch="eval",
            frame_id=index,
            captured_monotonic_ns=time.monotonic_ns(),
            captured_utc_ms=int(time.time() * 1000),
            image_bgr=img_bgr,
            source_kind="image",
        )
        try:
            res = self._engine.predict(packet, roi_xyxy=None, profile=sample.profile)
        except Exception as exc:
            return SampleEvaluationRecord(
                sample_id=sample.sample_id,
                relative_path=sample.relative_path,
                source=sample.source,
                origin_type=sample.origin_type,
                split=sample.split,
                group_id=sample.group_id,
                profile=sample.profile,
                primary_condition=sample.primary_condition,
                conditions=sample.conditions,
                mode=mode,
                status="ERROR",
                gt_plates=gt_dicts,
                predictions=(),
                detect_ms=None,
                ocr_ms=None,
                total_ms=None,
                is_cold_start=is_cold_start,
                error_message=f"Greška engine.predict: {exc}",
                license_ref=sample.license_ref,
                parent_id=sample.parent_id,
            )

        preds: list[PredictedPlate] = []
        for obs in res.observations:
            acc = _is_prediction_accepted(
                valid_format=obs.valid_format,
                normalized_key=obs.normalized_key,
                ocr_score=obs.ocr_score,
                char_scores=obs.char_scores,
                config=self._config,
            )
            preds.append(
                PredictedPlate(
                    bbox_xyxy=obs.bbox_xyxy,
                    detection_score=obs.detection_score,
                    raw_text=obs.raw_text,
                    normalized_key=obs.normalized_key,
                    ocr_score=obs.ocr_score,
                    char_scores=obs.char_scores,
                    valid_format=obs.valid_format,
                    accepted=acc,
                    quality_flags=obs.quality_flags,
                )
            )

        if not preds:
            status = "NO_DETECTION"
        elif any(p.accepted for p in preds):
            status = "OK"
        else:
            status = "ABSTAINED"

        return SampleEvaluationRecord(
            sample_id=sample.sample_id,
            relative_path=sample.relative_path,
            source=sample.source,
            origin_type=sample.origin_type,
            split=sample.split,
            group_id=sample.group_id,
            profile=sample.profile,
            primary_condition=sample.primary_condition,
            conditions=sample.conditions,
            mode=mode,
            status=status,
            gt_plates=gt_dicts,
            predictions=tuple(preds),
            detect_ms=round(res.detect_ms, 3),
            ocr_ms=round(res.ocr_ms, 3),
            total_ms=round(res.total_ms, 3),
            is_cold_start=is_cold_start,
            license_ref=sample.license_ref,
            parent_id=sample.parent_id,
        )

    def _evaluate_oracle(
        self,
        sample: ManifestSample,
        *,
        img_bgr: np.ndarray,
        gt_dicts: tuple[dict[str, Any], ...],
        use_gt_corners: bool,
        is_cold_start: bool,
    ) -> SampleEvaluationRecord:
        """Izrezuje GT bbox ili GT kutove isključivo u jasno označenom ocr_oracle režimu (EVAL-015)."""
        if not hasattr(self._engine, "run_ocr_crop_only"):
            return SampleEvaluationRecord(
                sample_id=sample.sample_id,
                relative_path=sample.relative_path,
                source=sample.source,
                origin_type=sample.origin_type,
                split=sample.split,
                group_id=sample.group_id,
                profile=sample.profile,
                primary_condition=sample.primary_condition,
                conditions=sample.conditions,
                mode="ocr_oracle",
                status="ERROR",
                gt_plates=gt_dicts,
                predictions=(),
                detect_ms=0.0,
                ocr_ms=None,
                total_ms=None,
                is_cold_start=is_cold_start,
                error_message="Odabrani engine ne podržava izravni OCR-oracle poziv (run_ocr_crop_only).",
                license_ref=sample.license_ref,
                parent_id=sample.parent_id,
            )

        h, w = int(img_bgr.shape[0]), int(img_bgr.shape[1])
        preds: list[PredictedPlate] = []
        total_ocr_ms = 0.0

        for pl in sample.plates:
            crop: np.ndarray | None = None
            if use_gt_corners and pl.corners_xy is not None:
                crop = _warp_corners_crop(img_bgr, pl.corners_xy)
            if crop is None:
                clipped = clip_bbox_xyxy(pl.bbox_xyxy, w, h)
                if clipped is None:
                    continue
                x1, y1, x2, y2 = clipped
                crop = np.ascontiguousarray(img_bgr[y1:y2, x1:x2])

            ocr_out = self._engine.run_ocr_crop_only(crop, profile=sample.profile)  # type: ignore[attr-defined]
            total_ocr_ms += float(ocr_out["ocr_ms"])
            char_scores_raw = ocr_out["char_scores"]
            char_scores_t = tuple(float(x) for x in char_scores_raw) if char_scores_raw is not None else None
            acc = _is_prediction_accepted(
                valid_format=bool(ocr_out["valid_format"]),
                normalized_key=ocr_out["normalized_key"],
                ocr_score=ocr_out["ocr_score"],
                char_scores=char_scores_t,
                config=self._config,
            )
            preds.append(
                PredictedPlate(
                    bbox_xyxy=pl.bbox_xyxy,
                    detection_score=1.0,
                    raw_text=ocr_out["raw_text"],
                    normalized_key=ocr_out["normalized_key"],
                    ocr_score=ocr_out["ocr_score"],
                    char_scores=char_scores_t,
                    valid_format=bool(ocr_out["valid_format"]),
                    accepted=acc,
                    quality_flags=tuple(ocr_out.get("quality_flags", ())),
                )
            )

        status = "NO_DETECTION" if not preds else ("OK" if any(p.accepted for p in preds) else "ABSTAINED")
        return SampleEvaluationRecord(
            sample_id=sample.sample_id,
            relative_path=sample.relative_path,
            source=sample.source,
            origin_type=sample.origin_type,
            split=sample.split,
            group_id=sample.group_id,
            profile=sample.profile,
            primary_condition=sample.primary_condition,
            conditions=sample.conditions,
            mode="ocr_oracle",
            status=status,
            gt_plates=gt_dicts,
            predictions=tuple(preds),
            detect_ms=0.0,
            ocr_ms=round(total_ocr_ms, 3),
            total_ms=round(total_ocr_ms, 3),
            is_cold_start=is_cold_start,
            license_ref=sample.license_ref,
            parent_id=sample.parent_id,
            extra={"oracle_crop_kind": "gt_corners" if use_gt_corners else "gt_bbox"},
        )
