"""Podatkovni modeli rezultata evaluacije po uzorku i epizodi (EVAL-001)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PredictedPlate:
    bbox_xyxy: tuple[int, int, int, int]
    detection_score: float
    raw_text: str | None
    normalized_key: str | None
    ocr_score: float | None
    char_scores: tuple[float, ...] | None
    valid_format: bool
    accepted: bool
    quality_flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_xyxy": list(self.bbox_xyxy),
            "detection_score": float(self.detection_score),
            "raw_text": self.raw_text,
            "normalized_key": self.normalized_key,
            "ocr_score": float(self.ocr_score) if self.ocr_score is not None else None,
            "char_scores": list(self.char_scores) if self.char_scores is not None else None,
            "valid_format": bool(self.valid_format),
            "accepted": bool(self.accepted),
            "quality_flags": list(self.quality_flags),
        }


@dataclass(frozen=True)
class SampleEvaluationRecord:
    """Jedan potpuni rezultat po uzorku iz manifesta — uključujući pogreške i odustajanja."""

    sample_id: str
    relative_path: str
    source: str
    origin_type: str
    split: str
    group_id: str
    profile: str
    primary_condition: str
    conditions: tuple[str, ...]
    mode: str  # "image_e2e" | "ocr_oracle"
    status: str  # "OK" | "ABSTAINED" | "NO_DETECTION" | "ERROR"
    gt_plates: tuple[dict[str, Any], ...]
    predictions: tuple[PredictedPlate, ...]
    detect_ms: float | None
    ocr_ms: float | None
    total_ms: float | None
    is_cold_start: bool = False
    error_message: str | None = None
    license_ref: str = "unknown"
    parent_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["conditions"] = list(self.conditions)
        d["gt_plates"] = list(self.gt_plates)
        d["predictions"] = [p.to_dict() for p in self.predictions]
        return d


@dataclass(frozen=True)
class EpisodeEvaluationRecord:
    """Jedan rezultat evaluacije video epizode (single-frame ili consensus, EVAL-017/018)."""

    episode_id: str
    policy_mode: str  # "single_frame" | "temporal_consensus"
    group_id: str
    origin_type: str
    direction: str
    gt_plate_key: str | None
    expected_allowed: bool
    expected_status: str
    decided_plate_key: str | None
    decided_status: str  # ALLOWED | UNKNOWN | BLOCKED | EXPIRED | NO_DECISION | ERROR
    open_commands_emitted: int
    manual_override_used: bool
    time_to_decision_ms: float | None  # None ako NO_DECISION (timeout nije 0 ms!)
    timed_out: bool
    frames_evaluated: int
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
