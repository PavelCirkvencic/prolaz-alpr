"""Nepromjenjivi ViewState za UI sloj bez poslovnih odluka pri osvježavanju (APP-003)."""

from __future__ import annotations

from dataclasses import dataclass

from prolaz.domain.models import (
    AccessDecision,
    AccessStatus,
    BarrierState,
    Direction,
    PlateObservation,
)
from prolaz.vision.geometry import NormalizedROI


@dataclass(frozen=True)
class ViewState:
    """Snimka stanja aplikacije koju UI samo iscrtava (nikad ne izvršava odluku na refreshu).

    Jasno razdvaja:
    - `current_status` (što kamera vidi UPRAVO SADA, npr. NO_PLATE ili STABILIZING)
    - `last_decision` (zadnja trajna odluka iz baze, npr. ALLOWED za ZG1234AB)
    """

    source_running: bool = False
    source_healthy: bool = True
    source_label: str = "Izvor nije pokrenut"
    source_type: str = "camera"
    actual_resolution: str = "—"
    model_ready: bool = False
    model_healthy: bool = True
    model_label: str = "Učitavanje modela…"
    db_healthy: bool = True
    system_error_reason: str | None = None

    direction: Direction = Direction.ENTRY
    profile: str = "HR_DEMO"
    namespace: str = "HR_DEMO"
    mirror_preview: bool = False
    roi_enabled: bool = True
    roi_normalized: NormalizedROI | None = None

    current_status: AccessStatus = AccessStatus.NO_PLATE
    current_reason_hr: str = "Usmjerite tablicu prema kameri ili učitajte sliku."
    current_plate_text: str | None = None
    current_raw_text: str | None = None
    current_ocr_score: float | None = None
    current_votes: int = 0
    current_window_size: int = 0
    current_min_votes: int = 5
    current_quality_guidance_hr: str | None = None
    current_observations: tuple[PlateObservation, ...] = ()

    last_decision: AccessDecision | None = None

    barrier_state: BarrierState = BarrierState.CLOSED
    active_command_id: str | None = None
    active_command_direction: Direction | None = None
    active_command_plate: str | None = None
    can_confirm_passage: bool = False
    barrier_banner_hr: str = "Simulirana rampa zatvorena"

    displayed_fps: float | None = None
    processed_fps: float | None = None
    dropped_frames: int = 0
    last_infer_ms: float | None = None
    open_visits_count: int = 0
    last_banner_notice_hr: str | None = None
