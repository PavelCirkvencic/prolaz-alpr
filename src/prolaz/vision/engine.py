"""Zamjenjivo sučelje ALPR enginea (MODEL-008) bez ovisnosti o bazi, UI-u ili dopuštenjima."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from prolaz.domain.models import FramePacket, PlateObservation
from prolaz.vision.geometry import BBoxXYXY


@dataclass(frozen=True)
class EngineInferenceResult:
    """Rezultat jednog poziva inferencije nad jednim kadrom."""

    frame_identity: tuple[str, str, int]
    observations: tuple[PlateObservation, ...]
    detect_ms: float
    ocr_ms: float
    total_ms: float
    roi_xyxy: BBoxXYXY | None = None
    is_test_double: bool = False


@dataclass(frozen=True)
class EngineMetadata:
    """Dijagnostički metapodaci o aktivnom ALPR engineu i stvarnim ORT providerima."""

    engine_kind: str
    detector_model: str
    ocr_model: str
    requested_provider: str
    detector_actual_providers: tuple[str, ...]
    ocr_actual_providers: tuple[str, ...]
    detector_sha256: str | None
    ocr_sha256: str | None
    ocr_config_sha256: str | None
    offline_only: bool
    is_test_double: bool = False
    warmup_done: bool = False
    warmup_ms: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class AlprEngine(Protocol):
    """Ugovor ALPR enginea (SDD §15.2): nema pristup bazi, dopuštenjima ni UI-u."""

    def warmup(self) -> dict[str, Any]:
        """Izvodi zagrijavanje sesija bez kamere i vraća dijagnostički zapis (nije benchmark)."""
        ...

    def predict(
        self,
        frame: FramePacket,
        *,
        roi_xyxy: BBoxXYXY | None = None,
        profile: str = "HR_DEMO",
    ) -> EngineInferenceResult:
        """Izvodi detekciju i OCR jednom nad jednim BGR kadrom."""
        ...

    def metadata(self) -> EngineMetadata:
        """Vraća metapodatke o učitanim modelima i stvarnim providerima."""
        ...


class DeterministicFakeEngine:
    """Deterministički test double za testiranje poslovne logike (NIKADA za empirijsku ALPR evaluaciju)."""

    def __init__(self, scripted_observations: dict[int, list[PlateObservation]] | None = None) -> None:
        self._scripted = scripted_observations or {}
        self._warmed = False

    def warmup(self) -> dict[str, Any]:
        self._warmed = True
        return {
            "is_warmup": True,
            "is_benchmark": False,
            "is_test_double": True,
            "total_ms": 0.0,
        }

    def predict(
        self,
        frame: FramePacket,
        *,
        roi_xyxy: BBoxXYXY | None = None,
        profile: str = "HR_DEMO",
    ) -> EngineInferenceResult:
        obs = tuple(self._scripted.get(frame.frame_id, ()))
        return EngineInferenceResult(
            frame_identity=frame.identity,
            observations=obs,
            detect_ms=0.0,
            ocr_ms=0.0,
            total_ms=0.0,
            roi_xyxy=roi_xyxy,
            is_test_double=True,
        )

    def metadata(self) -> EngineMetadata:
        return EngineMetadata(
            engine_kind="deterministic_test_double",
            detector_model="test-double-detector",
            ocr_model="test-double-ocr",
            requested_provider="NONE",
            detector_actual_providers=(),
            ocr_actual_providers=(),
            detector_sha256=None,
            ocr_sha256=None,
            ocr_config_sha256=None,
            offline_only=True,
            is_test_double=True,
            warmup_done=self._warmed,
            warmup_ms=0.0 if self._warmed else None,
        )
