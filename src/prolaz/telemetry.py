"""Mjerenje odvojenog prikazanog i obrađenog FPS-a te preskočenih kadrova (APP-009)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class TelemetrySnapshot:
    displayed_fps: float | None
    processed_fps: float | None
    dropped_frames: int
    last_infer_ms: float | None
    rolling_window_ms: int
    displayed_samples: int
    processed_samples: int

    def format_displayed_fps(self) -> str:
        return f"{self.displayed_fps:.1f}" if self.displayed_fps is not None else "—"

    def format_processed_fps(self) -> str:
        return f"{self.processed_fps:.1f}" if self.processed_fps is not None else "—"


class FpsTelemetry:
    """Računa stvarni rolling FPS nad različitim kadrovima (nikad fiksne demo brojke)."""

    def __init__(
        self,
        *,
        window_ms: int = 2000,
        min_samples: int = 3,
        min_span_ms: int = 250,
    ) -> None:
        self._window_ns = int(window_ms) * 1_000_000
        self._window_ms = int(window_ms)
        self._min_samples = max(2, int(min_samples))
        self._min_span_ns = int(min_span_ms) * 1_000_000

        # (monotonic_ns, frame_identity)
        self._displayed: deque[tuple[int, tuple[str, str, int]]] = deque()
        self._processed: deque[tuple[int, tuple[str, str, int]]] = deque()
        self._last_displayed_id: tuple[str, str, int] | None = None
        self._last_processed_id: tuple[str, str, int] | None = None
        self._dropped_frames: int = 0
        self._last_infer_ms: float | None = None

    def reset(self) -> None:
        self._displayed.clear()
        self._processed.clear()
        self._last_displayed_id = None
        self._last_processed_id = None
        self._dropped_frames = 0
        self._last_infer_ms = None

    def _prune(self, dq: deque[tuple[int, tuple[str, str, int]]], now_ns: int) -> None:
        cutoff = now_ns - self._window_ns
        while dq and dq[0][0] < cutoff:
            dq.popleft()

    def record_displayed(self, frame_identity: tuple[str, str, int], now_monotonic_ns: int) -> None:
        """Bilježi prikaz jednog različitog kadra (isti kadar ponovno nacrtan ne napuhuje FPS)."""
        self._prune(self._displayed, now_monotonic_ns)
        if frame_identity == self._last_displayed_id:
            return
        self._last_displayed_id = frame_identity
        self._displayed.append((int(now_monotonic_ns), frame_identity))

    def record_processed(
        self,
        frame_identity: tuple[str, str, int],
        now_monotonic_ns: int,
        *,
        infer_ms: float | None = None,
        dropped_frames: int | None = None,
    ) -> None:
        self._prune(self._processed, now_monotonic_ns)
        if infer_ms is not None:
            self._last_infer_ms = float(infer_ms)
        if dropped_frames is not None:
            self._dropped_frames = int(dropped_frames)
        if frame_identity == self._last_processed_id:
            return
        self._last_processed_id = frame_identity
        self._processed.append((int(now_monotonic_ns), frame_identity))

    def _compute_fps(self, dq: deque[tuple[int, tuple[str, str, int]]]) -> float | None:
        if len(dq) < self._min_samples:
            return None
        span_ns = dq[-1][0] - dq[0][0]
        if span_ns < self._min_span_ns or span_ns <= 0:
            return None
        intervals = len(dq) - 1
        return round(intervals / (span_ns / 1_000_000_000.0), 2)

    def snapshot(self, now_monotonic_ns: int) -> TelemetrySnapshot:
        self._prune(self._displayed, now_monotonic_ns)
        self._prune(self._processed, now_monotonic_ns)
        return TelemetrySnapshot(
            displayed_fps=self._compute_fps(self._displayed),
            processed_fps=self._compute_fps(self._processed),
            dropped_frames=self._dropped_frames,
            last_infer_ms=round(self._last_infer_ms, 2) if self._last_infer_ms is not None else None,
            rolling_window_ms=self._window_ms,
            displayed_samples=len(self._displayed),
            processed_samples=len(self._processed),
        )
