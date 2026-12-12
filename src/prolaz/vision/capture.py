"""Thread-safe buffer kapaciteta 1 i pozadinski CaptureWorker izvan UI dretve (CAM-007, CAM-008)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from PySide6.QtCore import QThread, Signal

from prolaz.domain.models import FramePacket
from prolaz.vision.sources import FrameSource, ReadStatus, SourceMetadata


@dataclass(frozen=True)
class BufferStats:
    received_frames: int
    consumed_frames: int
    dropped_frames: int
    has_pending: bool


class LatestFrameBuffer:
    """Thread-safe spremnik kapaciteta 1 koji zamjenjuje neobrađeni stariji kadar najnovijim."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: FramePacket | None = None
        self._received: int = 0
        self._consumed: int = 0
        self._dropped: int = 0

    def put(self, frame: FramePacket) -> bool:
        """Upisuje najnoviji kadar; vraća True ako je prethodni neobrađeni kadar odbačen."""
        with self._lock:
            replaced = self._latest is not None
            if replaced:
                self._dropped += 1
            self._latest = frame
            self._received += 1
            return replaced

    def take(self) -> FramePacket | None:
        """Preuzima i prazni najnoviji dostupni kadar ili vraća None ako je spremnik prazan."""
        with self._lock:
            frame = self._latest
            if frame is not None:
                self._latest = None
                self._consumed += 1
            return frame

    def peek(self) -> FramePacket | None:
        with self._lock:
            return self._latest

    def clear(self) -> None:
        with self._lock:
            self._latest = None

    def stats(self) -> BufferStats:
        with self._lock:
            return BufferStats(
                received_frames=self._received,
                consumed_frames=self._consumed,
                dropped_frames=self._dropped,
                has_pending=self._latest is not None,
            )


class CaptureWorker(QThread):
    """Pozadinski radnik koji jedini otvara, čita i zatvara FrameSource izvan Qt UI dretve."""

    frame_ready = Signal(object)       # FramePacket; legacy/probe consumers
    frame_available = Signal()        # Coalesced notification, never carries image arrays
    source_opened = Signal(object)     # SourceMetadata
    source_error = Signal(str)
    source_eof = Signal(str)           # source_epoch
    worker_stopped = Signal(str)       # source_epoch

    def __init__(
        self,
        source: FrameSource,
        *,
        buffer: LatestFrameBuffer | None = None,
        pace_interval_s: float = 0.0,
        emit_frame_packets: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._source = source
        self._buffer = buffer or LatestFrameBuffer()
        self._pace_interval_s = max(0.0, float(pace_interval_s))
        self._stop_event = threading.Event()
        self._epoch: str = ""
        self._emit_frame_packets = emit_frame_packets
        self._notification_lock = threading.Lock()
        self._notification_pending = False

    @property
    def buffer(self) -> LatestFrameBuffer:
        return self._buffer

    @property
    def active_epoch(self) -> str:
        return self._epoch

    def take_latest_frame(self) -> FramePacket | None:
        """Drain one coalesced notification and return only the freshest frame."""
        with self._notification_lock:
            frame = self._buffer.take()
            self._notification_pending = False
            return frame

    def _publish_frame(self, frame: FramePacket) -> None:
        if self._emit_frame_packets:
            self._buffer.put(frame)
            self.frame_ready.emit(frame)
            return
        with self._notification_lock:
            self._buffer.put(frame)
            notify = not self._notification_pending
            self._notification_pending = True
        if notify:
            self.frame_available.emit()

    def request_stop(self) -> None:
        """Siguran zahtjev za zaustavljanje bez nasilnog prekidanja bibliotečnih poziva."""
        self._stop_event.set()

    def stop_and_wait(self, timeout_ms: int = 3000) -> bool:
        """Zaustavlja radnika i čeka uredno oslobađanje izvora."""
        self.request_stop()
        if self.isRunning():
            return bool(self.wait(timeout_ms))
        return True

    def run(self) -> None:  # noqa: D401
        self._stop_event.clear()
        try:
            meta: SourceMetadata = self._source.open()
            self._epoch = meta.source_epoch
            self.source_opened.emit(meta)
        except Exception as exc:
            self.source_error.emit(str(exc))
            self.worker_stopped.emit(self._epoch)
            return

        try:
            while not self._stop_event.is_set():
                result = self._source.read()
                if result.status == ReadStatus.OK and result.frame is not None:
                    self._publish_frame(result.frame)
                    if self._pace_interval_s > 0.0:
                        self._stop_event.wait(self._pace_interval_s)
                elif result.status == ReadStatus.PAUSED:
                    self._stop_event.wait(0.03)
                elif result.status == ReadStatus.EOF:
                    self.source_eof.emit(self._epoch)
                    break
                else:
                    msg = result.error_message or "Nepoznata greška čitanja izvora."
                    self.source_error.emit(msg)
                    if "prestala je davati kadrove" in msg or "nije otvoren" in msg.lower():
                        break
                    time.sleep(0.05)
        finally:
            try:
                self._source.close()
            finally:
                self.worker_stopped.emit(self._epoch)
