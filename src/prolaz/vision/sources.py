"""Izvori slike za Prolaz: kamera, jedna slika, video datoteka i kontrolirani izvor (CAM-001..006)."""

from __future__ import annotations

import sys
import uuid
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from prolaz.domain.clock import Clock, SystemClock
from prolaz.domain.models import FramePacket


class SourceType(StrEnum):
    CAMERA = "camera"
    IMAGE = "image"
    VIDEO = "video"
    SYNTHETIC = "synthetic"


class ReadStatus(StrEnum):
    OK = "OK"
    EOF = "EOF"
    ERROR = "ERROR"
    PAUSED = "PAUSED"


@dataclass(frozen=True)
class SourceMetadata:
    """Metapodaci izvora koji jasno razlikuju tražene (requested) i stvarne (actual) vrijednosti."""

    source_id: str
    source_type: SourceType
    source_epoch: str
    backend_name: str
    device_index: int | None
    file_path: str | None
    requested_width: int | None
    requested_height: int | None
    requested_fps: float | None
    actual_width: int | None
    actual_height: int | None
    actual_fps: float | None
    note: str = ""


@dataclass(frozen=True)
class SourceReadResult:
    """Eksplicitni rezultat čitanja kadra — nikada dvosmisleni None."""

    status: ReadStatus
    frame: FramePacket | None = None
    error_message: str | None = None


class FrameSource(Protocol):
    """Ugovor svakog izvora kadrova (SDD §15.2)."""

    @property
    def is_open(self) -> bool:
        ...

    def open(self) -> SourceMetadata:
        ...

    def read(self) -> SourceReadResult:
        ...

    def close(self) -> None:
        ...

    def metadata(self) -> SourceMetadata:
        ...


def _backend_code(backend: str) -> tuple[int, str]:
    key = backend.upper()
    if key == "AVFOUNDATION":
        if hasattr(cv2, "CAP_AVFOUNDATION") and sys.platform == "darwin":
            return int(cv2.CAP_AVFOUNDATION), "AVFOUNDATION"
        return int(cv2.CAP_ANY), "ANY"
    return int(cv2.CAP_ANY), "ANY"


class CameraSource:
    """OpenCV izvor kamere s AVFOUNDATION prioritetom, CAP_ANY fallbackom i stvarnim metapodacima."""

    def __init__(
        self,
        *,
        device_index: int = 0,
        backend: str = "AVFOUNDATION",
        requested_width: int = 1280,
        requested_height: int = 720,
        requested_fps: int = 30,
        allow_any_fallback: bool = True,
        max_consecutive_failures: int = 10,
        clock: Clock | None = None,
    ) -> None:
        if device_index < 0:
            raise ValueError("Indeks kamere ne smije biti negativan.")
        self._device_index = int(device_index)
        self._requested_backend = backend.upper()
        self._requested_width = int(requested_width)
        self._requested_height = int(requested_height)
        self._requested_fps = float(requested_fps)
        self._allow_any_fallback = bool(allow_any_fallback)
        self._max_consecutive_failures = max(1, int(max_consecutive_failures))
        self._clock = clock or SystemClock()

        self._cap: cv2.VideoCapture | None = None
        self._epoch: str = ""
        self._frame_id: int = 0
        self._consecutive_failures: int = 0
        self._actual_backend: str = self._requested_backend
        self._metadata: SourceMetadata = self._make_metadata(None, None, None, "Zatvoreno")

    @property
    def is_open(self) -> bool:
        return self._cap is not None and bool(self._cap.isOpened())

    def _make_metadata(
        self,
        actual_w: int | None,
        actual_h: int | None,
        actual_fps: float | None,
        note: str,
    ) -> SourceMetadata:
        return SourceMetadata(
            source_id=f"camera:{self._device_index}",
            source_type=SourceType.CAMERA,
            source_epoch=self._epoch,
            backend_name=self._actual_backend,
            device_index=self._device_index,
            file_path=None,
            requested_width=self._requested_width,
            requested_height=self._requested_height,
            requested_fps=self._requested_fps,
            actual_width=actual_w,
            actual_height=actual_h,
            actual_fps=actual_fps,
            note=note,
        )

    def _try_open_backend(self, backend_code: int) -> cv2.VideoCapture | None:
        cap = cv2.VideoCapture(self._device_index, backend_code)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._requested_width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._requested_height))
        cap.set(cv2.CAP_PROP_FPS, float(self._requested_fps))
        return cap

    def open(self) -> SourceMetadata:
        self.close()
        self._epoch = str(uuid.uuid4())
        self._frame_id = 0
        self._consecutive_failures = 0

        primary_code, primary_name = _backend_code(self._requested_backend)
        cap = self._try_open_backend(primary_code)
        used_backend = primary_name
        note = (
            f"Otvoren indeks kamere {self._device_index} putem {primary_name}. "
            "Indeks je početni odabir, ne automatski dokaz fizičkog naziva uređaja."
        )

        if cap is None and self._allow_any_fallback and primary_code != int(cv2.CAP_ANY):
            cap = self._try_open_backend(int(cv2.CAP_ANY))
            used_backend = "ANY_FALLBACK"
            note = (
                f"Primarni backend {primary_name} nije uspio za indeks {self._device_index}; "
                "otvoreno kontroliranim CAP_ANY fallbackom bez promjene indeksa."
            )

        if cap is None:
            self._actual_backend = primary_name
            self._metadata = self._make_metadata(None, None, None, "Otvaranje kamere nije uspjelo.")
            raise RuntimeError(
                f"Nije moguće otvoriti kameru na indeksu {self._device_index} "
                f"(pokušan backend: {primary_name}"
                f"{' i CAP_ANY fallback' if self._allow_any_fallback else ''}). "
                "Provjerite je li kamera povezana i ima li aplikacija macOS dopuštenje za kameru."
            )

        self._cap = cap
        self._actual_backend = used_backend

        # Očitaj STVARNE vrijednosti nakon set() — ne pretpostavljaj da je set() uspio
        actual_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))) or None
        actual_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) or None
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        actual_fps = round(raw_fps, 2) if raw_fps > 0.0 else None

        self._metadata = self._make_metadata(actual_w, actual_h, actual_fps, note)
        return self._metadata

    def read(self) -> SourceReadResult:
        if not self.is_open or self._cap is None:
            return SourceReadResult(
                status=ReadStatus.ERROR,
                error_message="Kamera nije otvorena.",
            )

        ok, img = self._cap.read()
        if not ok or img is None or img.size == 0:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._max_consecutive_failures:
                return SourceReadResult(
                    status=ReadStatus.ERROR,
                    error_message=(
                        f"Kamera (indeks {self._device_index}) prestala je davati kadrove "
                        f"nakon {self._consecutive_failures} uzastopnih neuspjeha."
                    ),
                )
            return SourceReadResult(
                status=ReadStatus.ERROR,
                error_message="Privremena greška čitanja kadra iz kamere.",
            )

        self._consecutive_failures = 0
        self._frame_id += 1
        actual_h, actual_w = int(img.shape[0]), int(img.shape[1])
        if self._metadata.actual_width != actual_w or self._metadata.actual_height != actual_h:
            self._metadata = self._make_metadata(
                actual_w, actual_h, self._metadata.actual_fps, self._metadata.note
            )

        packet = FramePacket(
            source_id=self._metadata.source_id,
            source_epoch=self._epoch,
            frame_id=self._frame_id,
            captured_monotonic_ns=self._clock.monotonic_ns(),
            captured_utc_ms=self._clock.utc_ms(),
            image_bgr=img,
            source_kind=SourceType.CAMERA.value,
        )
        return SourceReadResult(status=ReadStatus.OK, frame=packet)

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def metadata(self) -> SourceMetadata:
        return self._metadata


class ImageFileSource:
    """Izvor jedne slike: isporučuje točno jedan FramePacket pa zatim EOF (nikad lažnu petlju)."""

    def __init__(self, image_path: Path | str, *, clock: Clock | None = None) -> None:
        self._path = Path(image_path).expanduser().resolve()
        self._clock = clock or SystemClock()
        self._image_bgr: np.ndarray | None = None
        self._delivered: bool = False
        self._open: bool = False
        self._epoch: str = ""
        self._metadata: SourceMetadata = SourceMetadata(
            source_id=f"image:{self._path.name}",
            source_type=SourceType.IMAGE,
            source_epoch="",
            backend_name="OPENCV_IMREAD",
            device_index=None,
            file_path=str(self._path),
            requested_width=None,
            requested_height=None,
            requested_fps=None,
            actual_width=None,
            actual_height=None,
            actual_fps=None,
            note="Jedna slika (bez vremenskog konsenzusa).",
        )

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> SourceMetadata:
        self.close()
        if not self._path.exists():
            raise FileNotFoundError(f"Slikovna datoteka ne postoji: '{self._path}'.")
        img = cv2.imread(str(self._path), cv2.IMREAD_COLOR)
        if img is None or img.size == 0 or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Nije moguće dekodirati sliku '{self._path}' (oštećena ili nepodržana datoteka).")

        self._epoch = str(uuid.uuid4())
        self._image_bgr = img
        self._delivered = False
        self._open = True
        h, w = int(img.shape[0]), int(img.shape[1])
        self._metadata = SourceMetadata(
            source_id=f"image:{self._path.name}",
            source_type=SourceType.IMAGE,
            source_epoch=self._epoch,
            backend_name="OPENCV_IMREAD",
            device_index=None,
            file_path=str(self._path),
            requested_width=w,
            requested_height=h,
            requested_fps=None,
            actual_width=w,
            actual_height=h,
            actual_fps=None,
            note="Pojedinačna slika: isporučuje točno 1 kadar i potom EOF.",
        )
        return self._metadata

    def read(self) -> SourceReadResult:
        if not self._open or self._image_bgr is None:
            return SourceReadResult(status=ReadStatus.ERROR, error_message="Slikovni izvor nije otvoren.")
        if self._delivered:
            return SourceReadResult(status=ReadStatus.EOF)

        self._delivered = True
        packet = FramePacket(
            source_id=self._metadata.source_id,
            source_epoch=self._epoch,
            frame_id=1,
            captured_monotonic_ns=self._clock.monotonic_ns(),
            captured_utc_ms=self._clock.utc_ms(),
            image_bgr=self._image_bgr,
            source_kind=SourceType.IMAGE.value,
        )
        return SourceReadResult(status=ReadStatus.OK, frame=packet)

    def close(self) -> None:
        self._open = False
        self._image_bgr = None
        self._delivered = False

    def metadata(self) -> SourceMetadata:
        return self._metadata


class VideoFileSource:
    """Video datoteka s jasnim EOF-om, pauzom, video vremenima i novom epohom pri ponavljanju."""

    def __init__(self, video_path: Path | str, *, clock: Clock | None = None) -> None:
        self._path = Path(video_path).expanduser().resolve()
        self._clock = clock or SystemClock()
        self._cap: cv2.VideoCapture | None = None
        self._epoch: str = ""
        self._frame_id: int = 0
        self._paused: bool = False
        self._start_utc_ms: int = 0
        self._start_mono_ns: int = 0
        self._fps: float = 25.0
        self._metadata: SourceMetadata = SourceMetadata(
            source_id=f"video:{self._path.name}",
            source_type=SourceType.VIDEO,
            source_epoch="",
            backend_name="OPENCV_VIDEO_FILE",
            device_index=None,
            file_path=str(self._path),
            requested_width=None,
            requested_height=None,
            requested_fps=None,
            actual_width=None,
            actual_height=None,
            actual_fps=None,
            note="Video datoteka (nije kamera uživo).",
        )

    @property
    def is_open(self) -> bool:
        return self._cap is not None and bool(self._cap.isOpened())

    @property
    def paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def open(self) -> SourceMetadata:
        self.close()
        if not self._path.exists():
            raise FileNotFoundError(f"Video datoteka ne postoji: '{self._path}'.")
        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Nije moguće otvoriti video datoteku '{self._path}'.")

        self._cap = cap
        self._epoch = str(uuid.uuid4())
        self._frame_id = 0
        self._paused = False
        self._start_utc_ms = self._clock.utc_ms()
        self._start_mono_ns = self._clock.monotonic_ns()

        w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))) or None
        h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) or None
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        self._fps = raw_fps if raw_fps > 0.0 else 25.0

        self._metadata = SourceMetadata(
            source_id=f"video:{self._path.name}",
            source_type=SourceType.VIDEO,
            source_epoch=self._epoch,
            backend_name="OPENCV_VIDEO_FILE",
            device_index=None,
            file_path=str(self._path),
            requested_width=w,
            requested_height=h,
            requested_fps=round(self._fps, 2),
            actual_width=w,
            actual_height=h,
            actual_fps=round(self._fps, 2),
            note="Video datoteka (nije kamera uživo); EOF uredno zatvara izvor.",
        )
        return self._metadata

    def restart(self) -> SourceMetadata:
        """Eksplicitno ponovno pokretanje videa od početka s novom source_epoch vrijednošću."""
        return self.open()

    def read(self) -> SourceReadResult:
        if not self.is_open or self._cap is None:
            return SourceReadResult(status=ReadStatus.EOF)
        if self._paused:
            return SourceReadResult(status=ReadStatus.PAUSED)

        ok, img = self._cap.read()
        if not ok or img is None or img.size == 0:
            self.close()
            return SourceReadResult(status=ReadStatus.EOF)

        self._frame_id += 1
        pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
        if pos_ms <= 0.0 and self._frame_id > 1:
            pos_ms = ((self._frame_id - 1) / self._fps) * 1000.0
        offset_ms = max(0, int(round(pos_ms)))

        packet = FramePacket(
            source_id=self._metadata.source_id,
            source_epoch=self._epoch,
            frame_id=self._frame_id,
            captured_monotonic_ns=self._start_mono_ns + offset_ms * 1_000_000,
            captured_utc_ms=self._start_utc_ms + offset_ms,
            image_bgr=img,
            source_kind=SourceType.VIDEO.value,
        )
        return SourceReadResult(status=ReadStatus.OK, frame=packet)

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def metadata(self) -> SourceMetadata:
        return self._metadata


class InMemorySequenceSource:
    """Kontrolirani izvor niza BGR slika za determinističke testove CaptureWorkera i epoha."""

    def __init__(
        self,
        frames: list[np.ndarray],
        *,
        source_id: str = "synthetic:seq",
        step_ms: int = 120,
        clock: Clock | None = None,
    ) -> None:
        self._frames = list(frames)
        self._source_id = source_id
        self._step_ms = int(step_ms)
        self._clock = clock or SystemClock()
        self._index = 0
        self._open = False
        self._epoch = ""
        self._metadata = SourceMetadata(
            source_id=source_id,
            source_type=SourceType.SYNTHETIC,
            source_epoch="",
            backend_name="IN_MEMORY",
            device_index=None,
            file_path=None,
            requested_width=None,
            requested_height=None,
            requested_fps=None,
            actual_width=None,
            actual_height=None,
            actual_fps=None,
            note="Kontrolirani testni izvor u memoriji.",
        )

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> SourceMetadata:
        self._epoch = str(uuid.uuid4())
        self._index = 0
        self._open = True
        w = int(self._frames[0].shape[1]) if self._frames else None
        h = int(self._frames[0].shape[0]) if self._frames else None
        self._metadata = SourceMetadata(
            source_id=self._source_id,
            source_type=SourceType.SYNTHETIC,
            source_epoch=self._epoch,
            backend_name="IN_MEMORY",
            device_index=None,
            file_path=None,
            requested_width=w,
            requested_height=h,
            requested_fps=round(1000.0 / self._step_ms, 2) if self._step_ms > 0 else None,
            actual_width=w,
            actual_height=h,
            actual_fps=round(1000.0 / self._step_ms, 2) if self._step_ms > 0 else None,
            note="Kontrolirani testni izvor u memoriji.",
        )
        return self._metadata

    def read(self) -> SourceReadResult:
        if not self._open:
            return SourceReadResult(status=ReadStatus.ERROR, error_message="Izvor nije otvoren.")
        if self._index >= len(self._frames):
            self.close()
            return SourceReadResult(status=ReadStatus.EOF)

        img = self._frames[self._index]
        self._index += 1
        packet = FramePacket(
            source_id=self._source_id,
            source_epoch=self._epoch,
            frame_id=self._index,
            captured_monotonic_ns=self._clock.monotonic_ns() + self._index * self._step_ms * 1_000_000,
            captured_utc_ms=self._clock.utc_ms() + self._index * self._step_ms,
            image_bgr=img,
            source_kind=SourceType.SYNTHETIC.value,
        )
        return SourceReadResult(status=ReadStatus.OK, frame=packet)

    def close(self) -> None:
        self._open = False

    def metadata(self) -> SourceMetadata:
        return self._metadata
