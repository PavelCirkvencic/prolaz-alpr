"""Pozadinski InferenceWorker s jednom instancom AlprEnginea i ograničenim bufferom (APP-001)."""

from __future__ import annotations

import threading
from collections.abc import Callable

from PySide6.QtCore import QThread, Signal

from prolaz.domain.models import FramePacket
from prolaz.vision.capture import LatestFrameBuffer
from prolaz.vision.engine import AlprEngine, EngineInferenceResult
from prolaz.vision.geometry import NormalizedROI


class InferenceWorker(QThread):
    """Jedan pozadinski radnik koji preuzima najnoviji kadar i poziva jednu AlprEngine instancu.

    - Nema nikakav SQLite ni izravni Qt widget pristup.
    - Koristi LatestFrameBuffer kapaciteta 1 (nema neograničenog inference reda).
    - Engine se inicijalizira/zagrijava jednom pri pokretanju radnika, ne po svakom kadru.
    """

    inference_ready = Signal(object, object)  # (FramePacket, EngineInferenceResult)
    warmup_ready = Signal(object)             # dict (warmup + metadata)
    engine_error = Signal(str)
    worker_stopped = Signal()

    def __init__(
        self,
        engine_factory: Callable[[], AlprEngine],
        *,
        buffer: LatestFrameBuffer | None = None,
        profile: str = "HR_DEMO",
        roi: NormalizedROI | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        # On Apple Silicon prefer a performance core for latency-sensitive OCR.
        # Qt < 6.9 retains the normal scheduler behavior.
        if hasattr(QThread, "QualityOfService"):
            self.setServiceLevel(QThread.QualityOfService.High)
        self._engine_factory = engine_factory
        self._buffer = buffer or LatestFrameBuffer()
        self._lock = threading.Lock()
        self._profile = profile
        self._roi: NormalizedROI | None = roi
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._engine: AlprEngine | None = None

    @property
    def buffer(self) -> LatestFrameBuffer:
        return self._buffer

    def set_profile(self, profile: str) -> None:
        with self._lock:
            self._profile = profile

    def set_roi(self, roi: NormalizedROI | None) -> None:
        with self._lock:
            self._roi = roi

    def submit_frame(self, frame: FramePacket) -> bool:
        """Upisuje najnoviji kadar u buffer kapaciteta 1 i budi radnika."""
        dropped = self._buffer.put(frame)
        self._wake_event.set()
        return dropped

    def request_stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    def stop_and_wait(self, timeout_ms: int = 3000) -> bool:
        self.request_stop()
        if self.isRunning():
            return bool(self.wait(timeout_ms))
        return True

    def run(self) -> None:  # noqa: D401
        self._stop_event.clear()
        try:
            self._engine = self._engine_factory()
            warm = self._engine.warmup()
            meta = self._engine.metadata()
            self.warmup_ready.emit({"warmup": warm, "metadata": meta})
        except Exception as exc:
            self.engine_error.emit(f"Greška inicijalizacije ALPR modela: {exc}")
            self.worker_stopped.emit()
            return

        try:
            while not self._stop_event.is_set():
                frame = self._buffer.take()
                if frame is None:
                    self._wake_event.wait(0.05)
                    self._wake_event.clear()
                    continue

                with self._lock:
                    profile = self._profile
                    roi = self._roi

                roi_xyxy = roi.to_frame_xyxy(frame.width, frame.height) if roi is not None else None
                try:
                    result: EngineInferenceResult = self._engine.predict(
                        frame,
                        roi_xyxy=roi_xyxy,
                        profile=profile,
                    )
                    self.inference_ready.emit(frame, result)
                except Exception as exc:
                    self.engine_error.emit(f"Greška inferencije: {exc}")
        finally:
            self.worker_stopped.emit()
