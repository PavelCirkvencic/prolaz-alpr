"""Glavni orkestrator aplikacije Prolaz: capture -> engine -> domain -> outbox/simulator -> UI (APP-004, 007, 008)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal, Slot

from prolaz.barrier.interface import BarrierEvent
from prolaz.barrier.simulator import BarrierSimulator, TimerScheduler
from prolaz.config import AppConfig
from prolaz.domain.clock import Clock, SystemClock
from prolaz.domain.models import (
    AccessDecision,
    AccessStatus,
    BarrierState,
    Direction,
    FramePacket,
    PassageOrigin,
    PlateObservation,
)
from prolaz.domain.visits import PassageConfirmationResult
from prolaz.domain.worker import DomainCoordinator
from prolaz.persistence.repositories import (
    AccessEventRecord,
    PlatePermissionRecord,
    VisitRecord,
)
from prolaz.telemetry import FpsTelemetry
from prolaz.ui.view_state import ViewState
from prolaz.vision.capture import CaptureWorker, LatestFrameBuffer
from prolaz.vision.engine import AlprEngine, EngineInferenceResult
from prolaz.vision.geometry import DEFAULT_DEMO_ROI, NormalizedROI
from prolaz.vision.inference_worker import InferenceWorker
from prolaz.vision.quality import compute_plate_quality
from prolaz.vision.sources import (
    CameraSource,
    FrameSource,
    ImageFileSource,
    SourceMetadata,
    VideoFileSource,
)

logger = logging.getLogger(__name__)


class ProlazController(QObject):
    """Jednosmjerni kontroler koji povezuje izvore, inferenciju, domenu, simulator i UI."""

    VISUAL_HOLD_NS = 400_000_000  # 400 ms vizualni holdover za smirenje okvira detekcije bez utjecaja na domenu

    view_state_changed = Signal(object)            # ViewState
    frame_for_display = Signal(object, object)     # (FramePacket, tuple[PlateObservation, ...])
    observations_updated = Signal(object, object)  # (tuple[PlateObservation, ...], AccessStatus)
    data_changed = Signal()                        # signal za osvježenje tablica dopuštenja/događaja/boravaka
    toast_message = Signal(str)

    def __init__(
        self,
        *,
        config: AppConfig,
        db_path: Path | str,
        engine_factory: Callable[[], AlprEngine] | None = None,
        scheduler: TimerScheduler | None = None,
        clock: Clock | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._clock = clock or SystemClock()

        self._barrier = BarrierSimulator(
            opening_ms=config.barrier.opening_ms,
            passage_timeout_ms=config.barrier.passage_timeout_ms,
            closing_ms=config.barrier.closing_ms,
            scheduler=scheduler,
            clock=self._clock,
        )
        self._barrier.add_listener(self._on_barrier_event)

        self._domain = DomainCoordinator(
            db_path=db_path,
            config=config,
            barrier_adapter=self._barrier,
            clock=self._clock,
            source_type="camera",
        )
        self._domain.add_policy_listener(lambda _ev: self._on_policy_changed())

        self._engine_factory = engine_factory or self._default_engine_factory
        self._inference_buffer = LatestFrameBuffer()
        self._inference_worker: InferenceWorker | None = None
        self._capture_worker: CaptureWorker | None = None
        self._source_generation = 0
        self._capture_generation = -1
        self._accepted_source_epoch: str | None = None
        self._context_changed_ns = 0
        self._shutdown_complete = False
        self._telemetry = FpsTelemetry()

        self._roi_enabled = True
        self._roi_normalized: NormalizedROI | None = DEFAULT_DEMO_ROI
        self._mirror_preview = config.camera.mirror_preview
        self._active_command_meta: tuple[str, Direction, str | None] | None = None
        self._engine_metadata: dict[str, Any] = {}
        self._last_source_meta: SourceMetadata | None = None
        self._visual_hold_obs: tuple[PlateObservation, ...] = ()
        self._visual_hold_until_ns: int = 0

        self._state = ViewState(
            direction=self._domain.direction,
            profile=self._domain.profile,
            namespace=self._domain.namespace,
            mirror_preview=self._mirror_preview,
            roi_enabled=self._roi_enabled,
            roi_normalized=self._roi_normalized,
            current_min_votes=config.consensus.minimum_votes,
            open_visits_count=len(self._domain.list_visits(status="OPEN")),
        )

    def _default_engine_factory(self) -> AlprEngine:
        from prolaz.vision.fastalpr_adapter import LocalFastAlprEngine  # noqa: PLC0415

        return LocalFastAlprEngine(
            detector_model=self._config.vision.detector_model,
            ocr_model=self._config.vision.ocr_model,
            provider=self._config.vision.provider,
            detection_threshold=self._config.vision.detection_threshold,
            ocr_score_threshold=self._config.vision.ocr_score_threshold,
            char_min_score_threshold=self._config.vision.char_min_score_threshold,
            crop_margin_ratio=self._config.vision.crop_margin_ratio,
            onnx_intra_op_threads=self._config.vision.onnx_intra_op_threads,
            onnx_inter_op_threads=self._config.vision.onnx_inter_op_threads,
        )

    @property
    def state(self) -> ViewState:
        return self._state

    @property
    def config(self) -> AppConfig:
        return self._config

    @property
    def domain(self) -> DomainCoordinator:
        return self._domain

    @property
    def barrier(self) -> BarrierSimulator:
        return self._barrier

    @property
    def engine_metadata(self) -> dict[str, Any]:
        return dict(self._engine_metadata)

    @property
    def last_source_metadata(self) -> SourceMetadata | None:
        return self._last_source_meta

    def _update_state(self, **changes: Any) -> None:
        from dataclasses import replace  # noqa: PLC0415

        self._state = replace(self._state, **changes)
        self.view_state_changed.emit(self._state)

    def _recompute_health(self, extra_reason: str | None = None) -> None:
        healthy = (
            self._state.source_healthy
            and self._state.model_healthy
            and self._state.db_healthy
            and self._barrier.state != BarrierState.FAULT
        )
        reason = extra_reason or self._state.system_error_reason
        if healthy:
            reason = None
        self._domain.set_health(healthy, reason=reason)
        if not healthy:
            self._update_state(
                system_error_reason=reason,
                current_status=AccessStatus.SYSTEM_ERROR,
                current_reason_hr=reason or "Sustav trenutačno nije spreman.",
            )
        else:
            self._update_state(system_error_reason=None)

    def start_engine(self) -> None:
        """Pokreće pozadinski InferenceWorker i warmup bez blokiranja UI dretve."""
        if self._inference_worker is not None and self._inference_worker.isRunning():
            return
        self._inference_worker = InferenceWorker(
            self._engine_factory,
            buffer=self._inference_buffer,
            profile=self._domain.profile,
            roi=self._roi_normalized if self._roi_enabled else None,
            parent=self,
        )
        self._inference_worker.warmup_ready.connect(self._on_warmup_ready)
        self._inference_worker.inference_ready.connect(self._on_inference_ready)
        self._inference_worker.engine_error.connect(self._on_engine_error)
        self._inference_worker.start()

    def start_source(self, source: FrameSource, *, pace_interval_s: float = 0.0) -> None:
        """Zaustavlja prethodni izvor, poništava dokaze stare epohe i pokreće novi CaptureWorker."""
        if not self.stop_source():
            self.toast_message.emit("Prethodni izvor još se zaustavlja. Pokušajte ponovno.")
            return
        self.start_engine()
        self._telemetry.reset()
        self._inference_buffer.clear()

        self._capture_worker = CaptureWorker(
            source,
            pace_interval_s=pace_interval_s,
            emit_frame_packets=False,
            parent=self,
        )
        self._capture_generation = self._source_generation
        self._capture_worker.source_opened.connect(self._on_source_opened)
        self._capture_worker.frame_available.connect(self._on_frame_available)
        self._capture_worker.source_error.connect(self._on_source_error)
        self._capture_worker.source_eof.connect(self._on_source_eof)
        self._capture_worker.worker_stopped.connect(self._on_capture_stopped)
        self._capture_worker.start()

    def start_camera(self, device_index: int | None = None) -> None:
        idx = self._config.camera.index if device_index is None else int(device_index)
        cam = CameraSource(
            device_index=idx,
            backend=self._config.camera.backend,
            requested_width=self._config.camera.requested_width,
            requested_height=self._config.camera.requested_height,
            requested_fps=self._config.camera.requested_fps,
            clock=self._clock,
        )
        self.start_source(cam)

    def open_image_file(self, image_path: Path | str) -> None:
        src = ImageFileSource(image_path, clock=self._clock)
        self.start_source(src)

    def open_video_file(self, video_path: Path | str) -> None:
        src = VideoFileSource(video_path, clock=self._clock)
        self.start_source(src, pace_interval_s=0.03)

    def _clear_visual_hold(self) -> None:
        self._visual_hold_obs = ()
        self._visual_hold_until_ns = 0

    def _current_visual_observations(self, now_mono_ns: int) -> tuple[PlateObservation, ...]:
        if self._visual_hold_obs and now_mono_ns <= self._visual_hold_until_ns:
            return self._visual_hold_obs
        if self._visual_hold_obs:
            self._visual_hold_obs = ()
            self._visual_hold_until_ns = 0
        return ()

    def stop_source(self) -> bool:
        self._source_generation += 1
        self._accepted_source_epoch = None
        self._context_changed_ns = self._clock.monotonic_ns()
        self._domain.set_health(False, reason="Izvor je zaustavljen.")
        self._domain.set_source_context(source_epoch="", source_type="stopped")
        stopped = True
        if self._capture_worker is not None:
            stopped = self._capture_worker.stop_and_wait(3000)
            if stopped:
                self._capture_worker = None
        self._inference_buffer.clear()
        self._clear_visual_hold()
        self.observations_updated.emit((), AccessStatus.NO_PLATE)
        self._update_state(
            source_running=False,
            source_healthy=False,
            source_label="Izvor zaustavljen",
            current_status=AccessStatus.NO_PLATE,
            current_reason_hr="Izvor je zaustavljen. Pokrenite kameru ili učitajte datoteku.",
            current_plate_text=None,
            current_raw_text=None,
            current_ocr_score=None,
            current_votes=0,
            current_window_size=0,
            current_quality_guidance_hr=None,
            current_observations=(),
        )
        return stopped

    def shutdown(self) -> bool:
        """Uredno gašenje svih radnika, kamere, simulatora i SQLite konekcije s ograničenim čekanjem (APP-005)."""
        if self._shutdown_complete:
            return True
        if not self.stop_source():
            return False
        if self._inference_worker is not None:
            if not self._inference_worker.stop_and_wait(3000):
                # Sačuvaj vlasništvo QThread-a dok stvarno ne završi.
                return False
            self._inference_worker = None
        self._barrier.shutdown()
        self._domain.close()
        self._shutdown_complete = True
        return True

    # --- Kontekstne postavke (APP-007) ---

    def set_direction(self, direction: Direction) -> None:
        if direction == self._domain.direction:
            return
        self._context_changed_ns = self._clock.monotonic_ns()
        self._domain.set_direction(direction)
        self._update_state(
            direction=direction,
            current_votes=0,
            current_window_size=0,
            current_status=AccessStatus.NO_PLATE,
            current_reason_hr="Smjer promijenjen — prikupljaju se nova opažanja.",
        )

    def set_profile(self, profile: str, namespace: str | None = None) -> None:
        self._context_changed_ns = self._clock.monotonic_ns()
        ns = namespace or profile
        self._domain.set_profile_and_namespace(profile, ns)
        if self._inference_worker is not None:
            self._inference_worker.set_profile(profile)
        self._clear_visual_hold()
        self._update_state(
            profile=profile,
            namespace=ns,
            current_votes=0,
            current_window_size=0,
            current_status=AccessStatus.NO_PLATE,
            current_plate_text=None,
            current_observations=(),
        )

    def set_mirror_preview(self, enabled: bool) -> None:
        self._mirror_preview = bool(enabled)
        self._update_state(mirror_preview=self._mirror_preview)

    def set_roi(self, enabled: bool, roi: NormalizedROI | None = None) -> None:
        self._context_changed_ns = self._clock.monotonic_ns()
        self._roi_enabled = bool(enabled)
        if roi is not None:
            self._roi_normalized = roi
        active_roi = self._roi_normalized if self._roi_enabled else None
        roi_key = (
            f"{active_roi.x1:.3f},{active_roi.y1:.3f},{active_roi.x2:.3f},{active_roi.y2:.3f}"
            if active_roi is not None
            else "FULL"
        )
        self._domain.set_roi_key(roi_key)
        if self._inference_worker is not None:
            self._inference_worker.set_roi(active_roi)
        self._clear_visual_hold()
        self._update_state(
            roi_enabled=self._roi_enabled,
            roi_normalized=self._roi_normalized,
            current_votes=0,
            current_window_size=0,
            current_observations=(),
        )

    # --- Signali iz radnika ---

    def _is_current_capture_signal(self) -> bool:
        sender = self.sender()
        return sender is None or (
            sender is self._capture_worker
            and self._capture_generation == self._source_generation
        )

    @Slot(object)
    def _on_warmup_ready(self, info: dict[str, Any]) -> None:
        self._engine_metadata = info
        meta = info.get("metadata")
        label = (
            f"{meta.detector_model} + {meta.ocr_model} ({', '.join(meta.detector_actual_providers) or 'test-double'})"
            if meta is not None
            else "Model spreman"
        )
        self._update_state(model_ready=True, model_healthy=True, model_label=label)
        self._recompute_health()

    @Slot(str)
    def _on_engine_error(self, message: str) -> None:
        self._update_state(model_healthy=False, model_label=f"Greška modela: {message}")
        self._recompute_health(extra_reason=message)
        self.toast_message.emit(message)

    @Slot(object)
    def _on_source_opened(self, meta: SourceMetadata) -> None:
        if not self._is_current_capture_signal():
            return
        self._accepted_source_epoch = meta.source_epoch
        self._last_source_meta = meta
        self._clear_visual_hold()
        self._domain.set_source_context(
            source_epoch=meta.source_epoch,
            source_type=meta.source_type.value,
        )
        res_txt = (
            f"{meta.actual_width}×{meta.actual_height}"
            + (f" @ {meta.actual_fps:.0f} FPS" if meta.actual_fps else "")
            if meta.actual_width and meta.actual_height
            else "—"
        )
        self._update_state(
            source_running=True,
            source_healthy=True,
            source_type=meta.source_type.value,
            source_label=f"{meta.source_id} ({meta.backend_name})",
            actual_resolution=res_txt,
        )
        self._recompute_health()

    @Slot(str)
    def _on_source_error(self, message: str) -> None:
        if not self._is_current_capture_signal():
            return
        self._update_state(source_healthy=False, source_label=f"Greška izvora: {message}")
        self._recompute_health(extra_reason=message)
        self.toast_message.emit(message)

    @Slot(str)
    def _on_source_eof(self, _epoch: str) -> None:
        if not self._is_current_capture_signal() or _epoch != self._accepted_source_epoch:
            return
        self._update_state(source_running=False, source_label="Kraj datoteke (EOF)")

    @Slot(str)
    def _on_capture_stopped(self, _epoch: str) -> None:
        if not self._is_current_capture_signal() or _epoch != self._accepted_source_epoch:
            return
        self._update_state(source_running=False)

    @Slot()
    def _on_frame_available(self) -> None:
        if not self._is_current_capture_signal() or self._capture_worker is None:
            return
        frame = self._capture_worker.take_latest_frame()
        if frame is not None:
            self._on_frame_captured(frame)

    @Slot(object)
    def _on_frame_captured(self, frame: FramePacket) -> None:
        if not self._is_current_capture_signal() or frame.source_epoch != self._accepted_source_epoch:
            return
        now_mono = self._clock.monotonic_ns()
        if not self._state.source_healthy:
            meta = self._last_source_meta
            label = f"{meta.source_id} ({meta.backend_name})" if meta is not None else frame.source_id
            self._update_state(source_healthy=True, source_label=label)
            self._recompute_health()
        self._telemetry.record_displayed(frame.identity, now_mono)
        self.frame_for_display.emit(frame, self._current_visual_observations(now_mono))
        if self._inference_worker is not None and self._inference_worker.isRunning():
            self._inference_worker.submit_frame(frame)

    @Slot(object, object)
    def _on_inference_ready(self, frame: FramePacket, result: EngineInferenceResult) -> None:
        if (
            self._shutdown_complete
            or frame.source_epoch != self._accepted_source_epoch
            or frame.captured_monotonic_ns < self._context_changed_ns
        ):
            return
        if not self._state.model_healthy:
            self._on_warmup_ready(self._engine_metadata)
        buf_stats = self._inference_buffer.stats()
        now_mono = self._clock.monotonic_ns()
        self._telemetry.record_processed(
            frame.identity,
            now_mono,
            infer_ms=result.total_ms,
            dropped_frames=buf_stats.dropped_frames,
        )
        tele = self._telemetry.snapshot(now_mono)

        try:
            outcome = self._domain.process_inference(frame, result)
        except Exception as exc:
            self._update_state(db_healthy=False)
            self._recompute_health(extra_reason=f"Greška baze podataka: {exc}")
            return

        if outcome.ignored_stale_epoch:
            return

        cons = outcome.consensus
        dec = outcome.decision

        # Izračunaj najviše jednu dijagnostičku uputu kvalitete ako postoji detekcija
        guidance_hr: str | None = None
        if result.observations:
            roi_xyxy = (
                self._roi_normalized.to_frame_xyxy(frame.width, frame.height)
                if (self._roi_enabled and self._roi_normalized is not None)
                else None
            )
            q = compute_plate_quality(frame.image_bgr, result.observations[0].bbox_xyxy, roi_xyxy=roi_xyxy)
            guidance_hr = q.guidance_hr

        top_obs = cons.latest_observation or (result.observations[0] if result.observations else None)
        last_dec = self._state.last_decision
        if dec is not None and dec.persisted:
            last_dec = dec
            if not dec.is_duplicate_episode and self._config.storage.save_evidence_crops:
                self._save_evidence_crop(frame, result, dec)
            if dec.barrier_command_id is not None and not dec.is_duplicate_episode:
                self._active_command_meta = (dec.barrier_command_id, dec.direction, dec.plate_key)
            self.data_changed.emit()

        current_status = dec.status if dec is not None else cons.status
        current_reason = dec.reason_hr if dec is not None else cons.reason_code

        # Uvijek prikaži stvarno očitani tekst (potvrđeni, vodeći kandidat ili sirovi OCR tekst)
        live_plate_text = (
            (dec.plate_key if dec and dec.plate_key else None)
            or cons.leading_key
            or (top_obs.normalized_key if top_obs is not None and top_obs.normalized_key else None)
            or (
                top_obs.raw_text.strip()
                if top_obs is not None and top_obs.raw_text and top_obs.raw_text.strip()
                else None
            )
        )

        # Ako je OCR čitljivo pročitao tekst, ali ne prolazi sintaksu aktivnog profila, reci to iskreno
        if (
            current_status == AccessStatus.UNREADABLE
            and top_obs is not None
            and top_obs.raw_text
            and top_obs.raw_text.strip()
            and not top_obs.valid_format
            and (top_obs.ocr_score or 0.0) >= self._config.vision.ocr_score_threshold
        ):
            current_reason = (
                f"Očitano „{top_obs.raw_text.strip()}”, ali ne odgovara aktivnom profilu ({self._domain.profile}). "
                "Prebacite profil na Opći latinični (LATIN_GENERAL) ili HR sve županije (HR_ALL)."
            )

        # Vizualni holdover (400 ms) za glatki okvir bez treperenja na 1 propuštenom kadru;
        # domenska odluka iznad UVIJEK koristi točna sirova opažanja!
        if result.observations:
            self._visual_hold_obs = result.observations
            self._visual_hold_until_ns = now_mono + self.VISUAL_HOLD_NS
            display_obs = result.observations
        elif frame.source_kind != "image" and now_mono <= self._visual_hold_until_ns:
            display_obs = self._visual_hold_obs
        else:
            self._clear_visual_hold()
            display_obs = ()

        # Za kameru i video NE prepisuj noviji 30 FPS kadar starijim 80 ms kadrom iz inferencije!
        if frame.source_kind == "image":
            self.frame_for_display.emit(frame, display_obs)
        else:
            self.observations_updated.emit(display_obs, current_status)

        self._update_state(
            current_status=current_status,
            current_reason_hr=current_reason,
            current_plate_text=live_plate_text,
            current_raw_text=top_obs.raw_text if top_obs is not None else None,
            current_ocr_score=top_obs.ocr_score if top_obs is not None else None,
            current_votes=cons.leading_votes,
            current_window_size=cons.window_size,
            current_quality_guidance_hr=guidance_hr,
            current_observations=display_obs,
            last_decision=last_dec,
            displayed_fps=tele.displayed_fps,
            processed_fps=tele.processed_fps,
            dropped_frames=tele.dropped_frames,
            last_infer_ms=tele.last_infer_ms,
        )

    def _save_evidence_crop(self, frame: FramePacket, result: EngineInferenceResult,
                            decision: AccessDecision) -> None:
        """Opt-in dokaz odluke. Greška dodatne pohrane ne ponavlja OPEN naredbu."""
        import cv2  # noqa: PLC0415

        from prolaz.vision.geometry import clip_bbox_xyxy  # noqa: PLC0415

        obs = next((o for o in result.observations if o.observation_id == decision.observation_id), None)
        if obs is None:
            return
        box = clip_bbox_xyxy(obs.bbox_xyxy, frame.width, frame.height)
        if box is None:
            return
        target = self._domain.database.path.parent / "evidence" / f"{decision.decision_id}.png"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            x1, y1, x2, y2 = box
            if not cv2.imwrite(str(target), frame.image_bgr[y1:y2, x1:x2]):
                raise OSError("Nije moguće spremiti izrez odluke.")
            with self._domain.database.transaction() as conn:
                conn.execute("UPDATE observations SET evidence_crop_path=? WHERE id=?",
                             (str(target), decision.observation_id))
        except Exception as exc:
            logger.warning("Dokaz odluke %s nije spremljen: %s", decision.decision_id, exc)
            self.toast_message.emit(f"Odluka je zabilježena, ali izrez nije spremljen: {exc}")

    def _on_barrier_event(self, event: BarrierEvent) -> None:
        can_pass = event.state == BarrierState.OPEN and event.command_id is not None
        cmd_id = self._barrier.active_command_id
        cmd_dir = self._active_command_meta[1] if (self._active_command_meta and self._active_command_meta[0] == cmd_id) else None
        cmd_plate = self._active_command_meta[2] if (self._active_command_meta and self._active_command_meta[0] == cmd_id) else None

        if event.state in {BarrierState.CLOSED, BarrierState.FAULT} and cmd_id is None:
            self._active_command_meta = None

        banner_map = {
            BarrierState.CLOSED: "Simulirana rampa zatvorena",
            BarrierState.OPENING: "Simulirana rampa se otvara…",
            BarrierState.OPEN: "Rampa je otvorena (simulacija). Potvrdite simulirani prolazak.",
            BarrierState.CLOSING: "Simulirana rampa se zatvara…",
            BarrierState.FAULT: f"Simulirani kvar rampe: {event.detail}",
        }
        notice = event.detail if event.event_type in {"NO_PASSAGE", "FAULT", "RESET"} else self._state.last_banner_notice_hr
        self._update_state(
            barrier_state=event.state,
            active_command_id=cmd_id,
            active_command_direction=cmd_dir,
            active_command_plate=cmd_plate,
            can_confirm_passage=can_pass,
            barrier_banner_hr=banner_map.get(event.state, event.state.value),
            last_banner_notice_hr=notice,
        )
        if event.event_type in {"FAULT", "RESET"}:
            self._recompute_health(extra_reason=event.detail if event.event_type == "FAULT" else None)
        if event.event_type in {"NO_PASSAGE", "CYCLE_COMPLETED", "OPEN_ACK", "FAULT"}:
            self.data_changed.emit()

    def _on_policy_changed(self) -> None:
        self._context_changed_ns = self._clock.monotonic_ns()
        self._update_state(
            current_status=AccessStatus.STABILIZING if self._state.source_running else AccessStatus.NO_PLATE,
            current_reason_hr="Dopuštenje je promijenjeno — potrebna su nova opažanja.",
            current_votes=0,
            current_window_size=0,
        )
        self.data_changed.emit()
        if self._barrier.state in {BarrierState.OPENING, BarrierState.OPEN}:
            self._update_state(
                last_banner_notice_hr=(
                    "Dopuštenje je izmijenjeno: promjena vrijedi za iduću odluku i ne poništava već započeti ciklus rampe."
                )
            )

    # --- Eksplicitne korisničke radnje ---

    def confirm_simulated_passage(self) -> PassageConfirmationResult | None:
        if not self._state.can_confirm_passage or self._state.active_command_id is None:
            return None
        cmd_id = self._state.active_command_id
        cmd_dir = self._state.active_command_direction or self._state.direction
        res = self._domain.confirm_passage(cmd_id, direction=cmd_dir, origin=PassageOrigin.UI_SIMULATED)
        open_cnt = len(self._domain.list_visits(status="OPEN"))
        self._update_state(
            can_confirm_passage=False,
            open_visits_count=open_cnt,
            last_banner_notice_hr=res.message_hr,
        )
        self.data_changed.emit()
        self.toast_message.emit(res.message_hr)
        return res

    def manual_override_open(self, reason: str, plate_key: str | None = None) -> AccessDecision:
        dec, _ = self._domain.manual_override_open(reason=reason, plate_key=plate_key)
        if dec.barrier_command_id is not None:
            self._active_command_meta = (dec.barrier_command_id, dec.direction, dec.plate_key)
        self._update_state(last_decision=dec, last_banner_notice_hr=dec.reason_hr)
        self.data_changed.emit()
        return dec

    def trigger_barrier_fault(self, reason: str = "Simulirani kvar rampe") -> None:
        self._barrier.trigger_fault(reason)

    def reset_barrier_simulation(self) -> None:
        self._barrier.reset_simulation()

    def create_permission(self, *args, **kwargs) -> PlatePermissionRecord:
        rec = self._domain.permission_service.create(*args, **kwargs)
        self.data_changed.emit()
        return rec

    def update_permission(self, *args, **kwargs) -> PlatePermissionRecord:
        rec = self._domain.permission_service.update(*args, **kwargs)
        self.data_changed.emit()
        return rec

    def deactivate_permission(self, permission_id: int, reason: str = "Deaktivacija iz UI-a") -> PlatePermissionRecord:
        rec = self._domain.permission_service.deactivate(permission_id, reason=reason)
        self.data_changed.emit()
        return rec

    def reactivate_permission(self, permission_id: int, reason: str = "Ponovna aktivacija iz UI-a") -> PlatePermissionRecord:
        rec = self._domain.permission_service.reactivate(permission_id, reason=reason)
        self.data_changed.emit()
        return rec

    def manual_close_visit(self, visit_id: str, reason: str) -> VisitRecord:
        rec = self._domain.manual_close_visit(visit_id, reason=reason)
        open_cnt = len(self._domain.list_visits(status="OPEN"))
        self._update_state(open_visits_count=open_cnt)
        self.data_changed.emit()
        return rec

    def list_permissions(self, **kwargs) -> list[PlatePermissionRecord]:
        return self._domain.list_permissions(**kwargs)

    def list_events(self, **kwargs) -> list[AccessEventRecord]:
        return self._domain.list_events(**kwargs)

    def list_visits(self, **kwargs) -> list[VisitRecord]:
        return self._domain.list_visits(**kwargs)
