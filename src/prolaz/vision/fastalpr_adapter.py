"""Offline lokalni ALPR adapter nad YoloV9Detector + fast_plate_ocr ONNX (MODEL-009..013).

Ključna pravila:
- Inicijalizira se ISKLJUČIVO iz prethodno pripremljenih lokalnih datoteka bez hub preuzimanja.
- Koristi CPUExecutionProvider kao zadani provider i ograničava ONNX dretve za 8 GiB Apple Silicon.
- Za jedan FramePacket pokreće detekciju i OCR jednom; nema drugog poziva radi crtanja.
- Uklanja OCR padding prema YAML konfiguraciji tako da padding nikada ne podiže score.
- Čuva None kada OCR score nije dostupan (nikada None -> 0.0).
- Nema pristup bazi, dopuštenjima ni UI-u.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from fast_plate_ocr import LicensePlateRecognizer
from open_image_models.detection.core.yolo_v9.inference import YoloV9Detector

from prolaz.domain.models import FramePacket, PlateObservation
from prolaz.domain.normalization import normalize_plate
from prolaz.vision.engine import EngineInferenceResult, EngineMetadata
from prolaz.vision.geometry import (
    BBoxXYXY,
    clip_bbox_xyxy,
    expand_bbox_with_margin,
    roi_to_frame_bbox,
)
from prolaz.vision.model_store import (
    ValidatedOcrConfig,
    resolve_local_model_files,
    validate_ocr_config_file,
)


def extract_unpadded_text_and_scores(
    raw_padded_text: str | None,
    raw_char_probs: list[float] | np.ndarray | None,
    pad_char: str,
) -> tuple[str | None, float | None, tuple[float, ...] | None, list[str]]:
    """Uklanja OCR padding prema YAML konfiguraciji i računa mean/char scores samo nad stvarnim znakovima.

    - Ako je `raw_char_probs` None ili prazan, vraća `(text, None, None, flags)` — bez zamjene None s 0.
    - Ako su svi slotovi padding, vraća `("", None, None, ["EMPTY_OCR_AFTER_UNPAD"])`.
    """
    flags: list[str] = []
    if raw_padded_text is None:
        flags.append("OCR_RETURNED_NONE")
        return None, None, None, flags

    probs_list: list[float] | None = None
    if raw_char_probs is not None:
        arr = np.asarray(raw_char_probs, dtype=np.float64).reshape(-1)
        probs_list = [float(x) for x in arr.tolist()]

    kept_chars: list[str] = []
    kept_probs: list[float] = []
    probs_aligned = probs_list is not None and len(probs_list) == len(raw_padded_text)

    if probs_list is not None and not probs_aligned:
        flags.append("CHAR_PROBS_LENGTH_MISMATCH")

    for idx, ch in enumerate(raw_padded_text):
        if ch == pad_char:
            continue
        kept_chars.append(ch)
        if probs_aligned and probs_list is not None:
            kept_probs.append(probs_list[idx])

    text = "".join(kept_chars)
    if not text:
        flags.append("EMPTY_OCR_AFTER_UNPAD")
        return "", None, None, flags

    if probs_aligned and kept_probs:
        char_scores = tuple(kept_probs)
        ocr_score = float(sum(kept_probs) / len(kept_probs))
        return text, ocr_score, char_scores, flags

    flags.append("OCR_SCORE_UNAVAILABLE")
    return text, None, None, flags


class LocalFastAlprEngine:
    """Produkcijski lokalni offline ALPR adapter (YoloV9Detector + fast_plate_ocr)."""

    def __init__(
        self,
        *,
        detector_model: str = "yolo-v9-t-384-license-plate-end2end",
        ocr_model: str = "cct-s-v2-global-model",
        provider: str = "CPUExecutionProvider",
        detection_threshold: float = 0.40,
        ocr_score_threshold: float = 0.85,
        char_min_score_threshold: float | None = 0.60,
        crop_margin_ratio: float = 0.0,
        onnx_intra_op_threads: int = 2,
        onnx_inter_op_threads: int = 1,
        cache_dir: Path | None = None,
        lock_path: Path | None = None,
    ) -> None:
        self._detector_model_name = detector_model
        self._ocr_model_name = ocr_model
        self._requested_provider = provider
        self._detection_threshold = float(detection_threshold)
        self._ocr_score_threshold = float(ocr_score_threshold)
        self._char_min_score_threshold = (
            float(char_min_score_threshold) if char_min_score_threshold is not None else None
        )
        self._crop_margin_ratio = float(crop_margin_ratio)

        # 1. Riješi i provjeri ISKLJUČIVO lokalne artefakte (nikakav mrežni poziv!)
        self._artifacts = resolve_local_model_files(
            detector_model,
            ocr_model,
            cache_dir=cache_dir,
            lock_path=lock_path,
        )
        det_art = self._artifacts["detector_onnx"]
        ocr_art = self._artifacts["ocr_onnx"]
        cfg_art = self._artifacts["ocr_config_yaml"]

        # 2. Validiraj OCR YAML konfiguraciju
        self._ocr_config: ValidatedOcrConfig = validate_ocr_config_file(cfg_art.local_path)

        # 3. ONNX Runtime SessionOptions za kontrolirano zauzeće CPU-a na 8 GiB Apple Siliconu
        det_opts = ort.SessionOptions()
        det_opts.intra_op_num_threads = int(onnx_intra_op_threads)
        det_opts.inter_op_num_threads = int(onnx_inter_op_threads)
        ocr_opts = ort.SessionOptions()
        ocr_opts.intra_op_num_threads = int(onnx_intra_op_threads)
        ocr_opts.inter_op_num_threads = int(onnx_inter_op_threads)

        providers = [provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"]

        # 4. Inicijaliziraj detektor i OCR izravno iz lokalnih datoteka
        self._detector = YoloV9Detector(
            model_path=det_art.local_path,
            class_labels=("License Plate",),
            conf_thresh=self._detection_threshold,
            providers=providers,
            sess_options=det_opts,
        )
        self._ocr = LicensePlateRecognizer(
            hub_ocr_model=None,
            device="cpu" if provider == "CPUExecutionProvider" else "auto",
            providers=providers,
            sess_options=ocr_opts,
            onnx_model_path=ocr_art.local_path,
            plate_config_path=cfg_art.local_path,
            force_download=False,
        )

        self._detector_actual_providers = tuple(self._detector.model.get_providers())
        ocr_session = getattr(self._ocr, "model", None) or getattr(self._ocr, "session", None)
        self._ocr_actual_providers = (
            tuple(ocr_session.get_providers()) if ocr_session is not None else ()
        )
        self._warmup_done = False
        self._warmup_ms: float | None = None

    @property
    def ocr_config(self) -> ValidatedOcrConfig:
        return self._ocr_config

    def warmup(self) -> dict[str, Any]:
        """Zagrijavanje ONNX sesija nad praznim sintetičkim kadrom bez kamere (nije benchmark)."""
        t0 = time.perf_counter_ns()
        dummy_frame = np.zeros((384, 384, 3), dtype=np.uint8)
        t_det0 = time.perf_counter_ns()
        _ = self._detector.predict(dummy_frame)
        det_ms = (time.perf_counter_ns() - t_det0) / 1_000_000.0

        dummy_crop = np.zeros(
            (self._ocr_config.img_height, self._ocr_config.img_width, 3),
            dtype=np.uint8,
        )
        t_ocr0 = time.perf_counter_ns()
        _ = self._run_ocr_on_crop(dummy_crop)
        ocr_ms = (time.perf_counter_ns() - t_ocr0) / 1_000_000.0

        total_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        self._warmup_done = True
        self._warmup_ms = total_ms
        return {
            "is_warmup": True,
            "is_benchmark": False,
            "detect_warmup_ms": round(det_ms, 3),
            "ocr_warmup_ms": round(ocr_ms, 3),
            "total_warmup_ms": round(total_ms, 3),
            "requested_provider": self._requested_provider,
            "detector_actual_providers": list(self._detector_actual_providers),
            "ocr_actual_providers": list(self._ocr_actual_providers),
            "note": "Warmup mjeri inicijalizaciju ONNX grafa i NIJE reprezentativni benchmark brzine.",
        }

    def _prepare_ocr_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        if self._ocr_config.image_color_mode == "grayscale":
            return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

    def _run_ocr_on_crop(
        self, crop_bgr: np.ndarray
    ) -> tuple[str | None, float | None, tuple[float, ...] | None, list[str]]:
        if crop_bgr.size == 0 or crop_bgr.shape[0] < 2 or crop_bgr.shape[1] < 2:
            return None, None, None, ["EMPTY_CROP"]
        prepared = self._prepare_ocr_crop(crop_bgr)
        # remove_pad_char=False da mi precizno uklonimo pad_char i njegove char_probs!
        pred = self._ocr.run_one(prepared, return_confidence=True, remove_pad_char=False)
        if pred is None:
            return None, None, None, ["OCR_RETURNED_NONE"]
        return extract_unpadded_text_and_scores(
            pred.plate,
            pred.char_probs,
            pad_char=self._ocr_config.pad_char,
        )

    def run_ocr_crop_only(
        self,
        crop_bgr: np.ndarray,
        *,
        profile: str = "LATIN_GENERAL",
    ) -> dict[str, Any]:
        """Pomoćna metoda za OCR-oracle evaluaciju nad GT izrezom (SDD §10.3, §20.4)."""
        t0 = time.perf_counter_ns()
        raw_text, ocr_score, char_scores, flags = self._run_ocr_on_crop(crop_bgr)
        ocr_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        norm = normalize_plate(raw_text, profile=profile)
        return {
            "raw_text": raw_text,
            "normalized_key": norm.normalized_key,
            "valid_format": norm.valid,
            "normalization_reason": norm.reason,
            "ocr_score": ocr_score,
            "char_scores": list(char_scores) if char_scores is not None else None,
            "quality_flags": flags,
            "ocr_ms": ocr_ms,
        }

    def predict(
        self,
        frame: FramePacket,
        *,
        roi_xyxy: BBoxXYXY | None = None,
        profile: str = "HR_DEMO",
    ) -> EngineInferenceResult:
        """Izvodi detekciju i OCR jednom nad izvornim BGR kadrom."""
        t_start = time.perf_counter_ns()
        img_bgr = frame.image_bgr
        frame_h, frame_w = int(img_bgr.shape[0]), int(img_bgr.shape[1])

        active_roi: BBoxXYXY | None = None
        if roi_xyxy is not None:
            active_roi = clip_bbox_xyxy(roi_xyxy, frame_w, frame_h)
            if active_roi is None:
                total_ms = (time.perf_counter_ns() - t_start) / 1_000_000.0
                return EngineInferenceResult(
                    frame_identity=frame.identity,
                    observations=(),
                    detect_ms=0.0,
                    ocr_ms=0.0,
                    total_ms=total_ms,
                    roi_xyxy=None,
                    is_test_double=False,
                )
            rx1, ry1, rx2, ry2 = active_roi
            det_input = np.ascontiguousarray(img_bgr[ry1:ry2, rx1:rx2])
        else:
            det_input = img_bgr

        # 1. Detekcija (YoloV9Detector već izvršava end2end ONNX bez duplog NMS-a)
        t_det0 = time.perf_counter_ns()
        raw_detections = self._detector.predict(det_input)
        detect_ms = (time.perf_counter_ns() - t_det0) / 1_000_000.0

        # 2. Za svaku valjanu detekciju: mapiraj koordinate natrag na originalni kadar i pokreni OCR
        observations: list[PlateObservation] = []
        t_ocr_total_ns = 0

        for det in raw_detections:
            det_conf = float(det.confidence)
            if det_conf < self._detection_threshold:
                continue

            bb = det.bounding_box
            raw_box = (float(bb.x1), float(bb.y1), float(bb.x2), float(bb.y2))
            if active_roi is not None:
                clipped_bbox = roi_to_frame_bbox(raw_box, active_roi, frame_w, frame_h)
            else:
                clipped_bbox = clip_bbox_xyxy(raw_box, frame_w, frame_h)

            if clipped_bbox is None:
                continue

            crop_box = expand_bbox_with_margin(
                clipped_bbox, frame_w, frame_h, self._crop_margin_ratio
            )
            if crop_box is None:
                continue

            cx1, cy1, cx2, cy2 = crop_box
            crop_bgr = np.ascontiguousarray(img_bgr[cy1:cy2, cx1:cx2])

            t_o0 = time.perf_counter_ns()
            raw_text, ocr_score, char_scores, flags = self._run_ocr_on_crop(crop_bgr)
            t_ocr_total_ns += time.perf_counter_ns() - t_o0

            norm = normalize_plate(raw_text, profile=profile)
            if not norm.valid:
                flags.append(f"NORM:{norm.reason}")

            # Provjere pragova — ako score nedostaje, označi to i ne preskači prag!
            if ocr_score is None:
                if "OCR_SCORE_UNAVAILABLE" not in flags:
                    flags.append("OCR_SCORE_UNAVAILABLE")
                flags.append("NO_AUTO_APPROVAL_MISSING_OCR_SCORE")
            elif ocr_score < self._ocr_score_threshold:
                flags.append("LOW_OCR_SCORE")

            if self._char_min_score_threshold is not None:
                if char_scores is None:
                    flags.append("CHAR_SCORES_UNAVAILABLE")
                elif min(char_scores) < self._char_min_score_threshold:
                    flags.append("LOW_CHAR_MIN_SCORE")

            observations.append(
                PlateObservation(
                    observation_id=str(uuid.uuid4()),
                    source_id=frame.source_id,
                    source_epoch=frame.source_epoch,
                    frame_id=frame.frame_id,
                    captured_monotonic_ns=frame.captured_monotonic_ns,
                    captured_utc_ms=frame.captured_utc_ms,
                    bbox_xyxy=clipped_bbox,
                    detection_score=det_conf,
                    raw_text=raw_text,
                    normalized_key=norm.normalized_key,
                    profile=profile,
                    ocr_score=ocr_score,
                    char_scores=char_scores,
                    valid_format=norm.valid,
                    quality_flags=tuple(flags),
                )
            )

        # Sortiraj detekcije po detection_score silazno radi determinističkog poretka
        observations.sort(key=lambda o: (-o.detection_score, o.bbox_xyxy))
        ocr_ms = t_ocr_total_ns / 1_000_000.0
        total_ms = (time.perf_counter_ns() - t_start) / 1_000_000.0

        return EngineInferenceResult(
            frame_identity=frame.identity,
            observations=tuple(observations),
            detect_ms=detect_ms,
            ocr_ms=ocr_ms,
            total_ms=total_ms,
            roi_xyxy=active_roi,
            is_test_double=False,
        )

    def metadata(self) -> EngineMetadata:
        return EngineMetadata(
            engine_kind="local_fastalpr_onnx",
            detector_model=self._detector_model_name,
            ocr_model=self._ocr_model_name,
            requested_provider=self._requested_provider,
            detector_actual_providers=self._detector_actual_providers,
            ocr_actual_providers=self._ocr_actual_providers,
            detector_sha256=self._artifacts["detector_onnx"].sha256,
            ocr_sha256=self._artifacts["ocr_onnx"].sha256,
            ocr_config_sha256=self._artifacts["ocr_config_yaml"].sha256,
            offline_only=True,
            is_test_double=False,
            warmup_done=self._warmup_done,
            warmup_ms=self._warmup_ms,
            extra={
                "detector_path": str(self._artifacts["detector_onnx"].local_path),
                "ocr_path": str(self._artifacts["ocr_onnx"].local_path),
                "ocr_config_path": str(self._artifacts["ocr_config_yaml"].local_path),
                "ocr_config": {
                    "max_plate_slots": self._ocr_config.max_plate_slots,
                    "pad_char": self._ocr_config.pad_char,
                    "img_width": self._ocr_config.img_width,
                    "img_height": self._ocr_config.img_height,
                    "image_color_mode": self._ocr_config.image_color_mode,
                },
                "cpu_fallback_note": (
                    "Izvršavanje je na CPUExecutionProvider; nije NPU/GPU ubrzanje."
                    if self._detector_actual_providers == ("CPUExecutionProvider",)
                    else "Provjeriti stvarne ORT providere prije tvrdnji o ubrzanju."
                ),
            },
        )
