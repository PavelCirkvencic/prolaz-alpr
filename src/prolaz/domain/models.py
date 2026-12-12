"""Domenski podatkovni modeli i stabilni statusni enumovi za Prolaz."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np


class AccessStatus(StrEnum):
    """Stabilni interni statusi odluke pristupa (odvojeni od hrvatskog UI teksta)."""

    NO_PLATE = "NO_PLATE"
    UNREADABLE = "UNREADABLE"
    STABILIZING = "STABILIZING"
    UNKNOWN = "UNKNOWN"
    BLOCKED = "BLOCKED"
    EXPIRED = "EXPIRED"
    AMBIGUOUS = "AMBIGUOUS"
    ALLOWED = "ALLOWED"
    SYSTEM_ERROR = "SYSTEM_ERROR"


class Direction(StrEnum):
    """Smjer prometa odabran od strane operatora."""

    ENTRY = "ENTRY"
    EXIT = "EXIT"


class BarrierState(StrEnum):
    """Stanja stroja stanja simulatora rampe (SDD §12.4)."""

    CLOSED = "CLOSED"
    OPENING = "OPENING"
    OPEN = "OPEN"
    CLOSING = "CLOSING"
    FAULT = "FAULT"


class CommandState(StrEnum):
    """Životni ciklus trajne izlazne naredbe rampe (outbox)."""

    PENDING = "PENDING"
    SENT = "SENT"
    OPEN_ACK = "OPEN_ACK"
    COMPLETED = "COMPLETED"
    NO_PASSAGE = "NO_PASSAGE"
    FAILED = "FAILED"
    STALE_ON_RESTART = "STALE_ON_RESTART"


class VisitStatus(StrEnum):
    """Status evidencije boravka vozila."""

    OPEN = "OPEN"
    CLOSED = "CLOSED"
    MANUAL_CORRECTION = "MANUAL_CORRECTION"
    CLOCK_ANOMALY = "CLOCK_ANOMALY"


class PassageOrigin(StrEnum):
    """Porijeklo potvrde simuliranog prolaska."""

    UI_SIMULATED = "UI_SIMULATED"
    CLI_SIMULATED = "CLI_SIMULATED"
    TEST_SIMULATED = "TEST_SIMULATED"


ACCESS_STATUS_LABELS_HR: dict[AccessStatus, str] = {
    AccessStatus.NO_PLATE: "Nema tablice u kadru",
    AccessStatus.UNREADABLE: "Tablica nije dovoljno čitljiva",
    AccessStatus.STABILIZING: "Potvrđujem oznaku…",
    AccessStatus.UNKNOWN: "Oznaka nije na popisu",
    AccessStatus.BLOCKED: "Pristup deaktiviran",
    AccessStatus.EXPIRED: "Dopuštenje je isteklo",
    AccessStatus.AMBIGUOUS: "Više tablica u zoni",
    AccessStatus.ALLOWED: "Pristup dopušten",
    AccessStatus.SYSTEM_ERROR: "Sustav trenutačno nije spreman",
}

DIRECTION_LABELS_HR: dict[Direction, str] = {
    Direction.ENTRY: "Ulaz",
    Direction.EXIT: "Izlaz",
}

BARRIER_STATE_LABELS_HR: dict[BarrierState, str] = {
    BarrierState.CLOSED: "Zatvorena (simulacija)",
    BarrierState.OPENING: "Otvara se… (simulacija)",
    BarrierState.OPEN: "Otvorena — čeka prolazak (simulacija)",
    BarrierState.CLOSING: "Zatvara se… (simulacija)",
    BarrierState.FAULT: "Simulirani kvar rampe",
}


def status_label_hr(status: AccessStatus) -> str:
    """Vraća hrvatski prikazni tekst za stabilni API status."""
    return ACCESS_STATUS_LABELS_HR[status]


@dataclass(frozen=True)
class FramePacket:
    """Jedan nepromjenjivi kadar slike s potpunim identitetom i vlasništvom spremnika.

    Pravilo vlasništva spremnika:
    - `image_bgr` mora biti neovisna kopija `uint8` polja oblika `(H, W, 3)` u BGR poretku.
    - Pri konstrukciji spremnik se označava read-only (`writeable = False`) ako već nije
      kopiran, kako prikaz ili naknadno snimanje kamere nikada ne bi mogli tiho prepisati
      kadar koji je trenutno u inferenciji ili UI-u.
    - Identitet kadra čini trojka `(source_id, source_epoch, frame_id)`; `frame_id` se
      nikada ne tretira kao globalno jedinstven preko različitih izvora ili ponovnih otvaranja.
    """

    source_id: str
    source_epoch: str
    frame_id: int
    captured_monotonic_ns: int
    captured_utc_ms: int
    image_bgr: np.ndarray
    source_kind: str = "camera"

    def __post_init__(self) -> None:
        if not self.source_id or not self.source_epoch:
            raise ValueError("FramePacket mora imati ne-prazan source_id i source_epoch.")
        if self.frame_id < 0:
            raise ValueError("FramePacket.frame_id ne smije biti negativan.")
        arr = self.image_bgr
        if not isinstance(arr, np.ndarray):
            raise TypeError("FramePacket.image_bgr mora biti numpy.ndarray.")
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError(
                f"FramePacket.image_bgr mora biti uint8 BGR polje (H, W, 3), dobiveno {arr.shape} / {arr.dtype}."
            )
        # Osiguraj vlasništvo vlastite nepromjenjive kopije spremnika
        owned = arr.copy() if arr.flags.writeable else arr
        owned.setflags(write=False)
        object.__setattr__(self, "image_bgr", owned)

    @property
    def identity(self) -> tuple[str, str, int]:
        """Jednoznačni identitet kadra unutar sesije i kroz promjene epohe."""
        return (self.source_id, self.source_epoch, self.frame_id)

    @property
    def height(self) -> int:
        return int(self.image_bgr.shape[0])

    @property
    def width(self) -> int:
        return int(self.image_bgr.shape[1])


def _py_float_or_none(val: Any) -> float | None:
    if val is None:
        return None
    return float(val)


@dataclass(frozen=True)
class PlateObservation:
    """Jedno opažanje tablice iz jednog kadra (SDD §15.1).

    Važno:
    - `bbox_xyxy` su uvijek cjelobrojne koordinate u ORIGINALNOM BGR kadru `(x1, y1, x2, y2)`.
    - `ocr_score` i `char_scores` ostaju `None` kada ih model/API ne daje — `None` se
      nikada ne pretvara u `0.0`.
    - `ocr_score` i `detection_score` su sirovi rezultati modela, NE kalibrirane vjerojatnosti.
    """

    observation_id: str
    source_id: str
    source_epoch: str
    frame_id: int
    captured_monotonic_ns: int
    captured_utc_ms: int
    bbox_xyxy: tuple[int, int, int, int]
    detection_score: float
    raw_text: str | None
    normalized_key: str | None
    profile: str
    ocr_score: float | None
    char_scores: tuple[float, ...] | None
    valid_format: bool
    quality_flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = (int(v) for v in self.bbox_xyxy)
        object.__setattr__(self, "bbox_xyxy", (x1, y1, x2, y2))
        object.__setattr__(self, "frame_id", int(self.frame_id))
        object.__setattr__(self, "captured_monotonic_ns", int(self.captured_monotonic_ns))
        object.__setattr__(self, "captured_utc_ms", int(self.captured_utc_ms))
        object.__setattr__(self, "detection_score", float(self.detection_score))
        object.__setattr__(self, "ocr_score", _py_float_or_none(self.ocr_score))
        if self.char_scores is not None:
            object.__setattr__(
                self,
                "char_scores",
                tuple(float(c) for c in self.char_scores),
            )
        object.__setattr__(self, "valid_format", bool(self.valid_format))
        object.__setattr__(self, "quality_flags", tuple(str(f) for f in self.quality_flags))

    @property
    def char_min_score(self) -> float | None:
        """Minimalni rezultat znaka isključivo ako je `char_scores` stvarno dostupan i ne-prazan."""
        if not self.char_scores:
            return None
        return min(self.char_scores)

    def to_dict(self) -> dict[str, Any]:
        """Predvidljiva JSON-kompatibilna serijalizacija bez NumPy skalara i bez zamjene None->0."""
        return {
            "observation_id": self.observation_id,
            "source_id": self.source_id,
            "source_epoch": self.source_epoch,
            "frame_id": self.frame_id,
            "captured_monotonic_ns": self.captured_monotonic_ns,
            "captured_utc_ms": self.captured_utc_ms,
            "bbox_xyxy": list(self.bbox_xyxy),
            "detection_score": self.detection_score,
            "raw_text": self.raw_text,
            "normalized_key": self.normalized_key,
            "profile": self.profile,
            "ocr_score": self.ocr_score,
            "char_scores": list(self.char_scores) if self.char_scores is not None else None,
            "valid_format": self.valid_format,
            "quality_flags": list(self.quality_flags),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PlateObservation:
        bbox = payload["bbox_xyxy"]
        if len(bbox) != 4:
            raise ValueError("bbox_xyxy mora sadržavati točno 4 koordinate.")
        raw_chars = payload.get("char_scores")
        return cls(
            observation_id=str(payload["observation_id"]),
            source_id=str(payload["source_id"]),
            source_epoch=str(payload["source_epoch"]),
            frame_id=int(payload["frame_id"]),
            captured_monotonic_ns=int(payload["captured_monotonic_ns"]),
            captured_utc_ms=int(payload["captured_utc_ms"]),
            bbox_xyxy=(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])),
            detection_score=float(payload["detection_score"]),
            raw_text=payload.get("raw_text"),
            normalized_key=payload.get("normalized_key"),
            profile=str(payload["profile"]),
            ocr_score=_py_float_or_none(payload.get("ocr_score")),
            char_scores=tuple(float(x) for x in raw_chars) if raw_chars is not None else None,
            valid_format=bool(payload["valid_format"]),
            quality_flags=tuple(str(x) for x in payload.get("quality_flags", ())),
        )


@dataclass(frozen=True)
class AccessDecision:
    """Nepromjenjiva odluka o pristupu s potpunim audit kontekstom (GATE-001)."""

    decision_id: str
    episode_key: str
    namespace: str
    plate_key: str | None
    source_type: str
    direction: Direction
    status: AccessStatus
    reason_code: str
    reason_hr: str
    permission_id: int | None
    permission_revision: int | None
    observation_id: str | None
    occurred_at_ms: int
    run_id: str
    barrier_command_id: str | None = None
    is_duplicate_episode: bool = False
    is_manual_override: bool = False
    persisted: bool = False

