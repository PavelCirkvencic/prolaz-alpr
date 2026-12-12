"""Serijalizirani domenski izvršitelj: jedan vlasnik SQLite konekcije, trackera, prava i odluka (APP-002)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from prolaz.barrier.dispatcher import DispatchResult, OutboxDispatcher
from prolaz.barrier.interface import BarrierAdapter
from prolaz.config import AppConfig
from prolaz.domain.access import AccessDecisionContext, AccessService
from prolaz.domain.clock import Clock, SystemClock
from prolaz.domain.consensus import ConsensusResult, TemporalConsensus
from prolaz.domain.episodes import EpisodeManager
from prolaz.domain.models import (
    AccessDecision,
    AccessStatus,
    Direction,
    FramePacket,
    PassageOrigin,
)
from prolaz.domain.permissions import PermissionService, PolicyChangeEvent
from prolaz.domain.visits import PassageConfirmationResult, PassageService
from prolaz.persistence.database import Database
from prolaz.persistence.repositories import (
    AccessEventRecord,
    EventAndOutboxRepository,
    PlatePermissionRecord,
    VisitRecord,
    VisitRepository,
)
from prolaz.run_metadata import RunMetadata, create_run_metadata
from prolaz.vision.engine import EngineInferenceResult


@dataclass(frozen=True)
class DomainStepOutcome:
    """Rezultat jedne serijalizirane domenske obrade kadra."""

    consensus: ConsensusResult
    decision: AccessDecision | None
    dispatch: DispatchResult | None
    ignored_stale_epoch: bool = False


class DomainCoordinator:
    """Jedini vlasnik SQLite baze, trackera, konsenzusa, dopuštenja, outboxa i boravaka (APP-002).

    Sve operacije (obrada opažanja, izmjena dopuštenja, potvrda prolaska, ručni override,
    ručni ispravak boravka) izvršavaju se serijski nad istom konekcijom bez utrke dretvi.
    """

    def __init__(
        self,
        db_path: Path | str,
        config: AppConfig,
        barrier_adapter: BarrierAdapter,
        *,
        clock: Clock | None = None,
        source_type: str = "camera",
        model_manifest_hash: str | None = None,
    ) -> None:
        self._config = config
        self._clock = clock or SystemClock()
        self._barrier = barrier_adapter
        self._db = Database(db_path, clock=self._clock)
        self._db.apply_migrations()

        self._run_meta: RunMetadata = create_run_metadata(
            config,
            source_type=source_type,
            model_manifest_hash=model_manifest_hash,
            clock=self._clock,
        )

        self._consensus = TemporalConsensus(
            config.consensus,
            ocr_score_threshold=config.vision.ocr_score_threshold,
            char_min_score_threshold=config.vision.char_min_score_threshold,
            max_observation_age_ms=config.vision.max_observation_age_ms,
        )
        self._episodes = EpisodeManager(cooldown_ms=config.consensus.cooldown_ms)
        self._permissions = PermissionService(
            self._db,
            clock=self._clock,
            on_policy_changed=self._on_policy_changed,
        )
        self._access = AccessService(self._db, clock=self._clock)
        self._dispatcher = OutboxDispatcher(self._db, self._barrier, clock=self._clock)
        self._passages = PassageService(self._db, clock=self._clock)
        self._event_repo = EventAndOutboxRepository(self._db)
        self._visit_repo = VisitRepository(self._db)

        # BARRIER-008: pri startu označi stare nedovršene naredbe INTERRUPTED (bez replay-a!)
        self._interrupted_on_startup: list[str] = self._dispatcher.recover_on_startup()

        self._active_source_epoch: str = ""
        self._active_source_type: str = source_type
        self._direction: Direction = Direction(config.access.direction)
        self._profile: str = config.access.profile
        self._namespace: str = config.access.namespace
        self._roi_key: str = "FULL"
        self._system_healthy: bool = True
        self._system_error_reason: str | None = None
        self._policy_listeners: list = []

    @property
    def database(self) -> Database:
        return self._db

    @property
    def run_metadata(self) -> RunMetadata:
        return self._run_meta

    @property
    def interrupted_on_startup(self) -> list[str]:
        return list(self._interrupted_on_startup)

    @property
    def permission_service(self) -> PermissionService:
        return self._permissions

    @property
    def direction(self) -> Direction:
        return self._direction

    @property
    def profile(self) -> str:
        return self._profile

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def active_source_epoch(self) -> str:
        return self._active_source_epoch

    @property
    def active_source_type(self) -> str:
        return self._active_source_type

    def add_policy_listener(self, cb) -> None:
        self._permissions.add_policy_listener(cb)

    def _on_policy_changed(self, event: PolicyChangeEvent) -> None:
        # TRACK-009: promjena prava poništava prikupljene glasove, ali NE stvara novu fizičku epizodu!
        self._consensus.clear_votes_for_policy_change(f"POLICY_{event.action}")

    def set_health(self, healthy: bool, reason: str | None = None) -> None:
        if self._system_healthy and not healthy:
            self._consensus.reset("HEALTH_ERROR", keep_tracks=True)
        self._system_healthy = bool(healthy)
        self._system_error_reason = None if healthy else (reason or "Greška sustava.")

    def set_source_context(self, *, source_epoch: str, source_type: str) -> None:
        self._active_source_epoch = source_epoch
        self._active_source_type = source_type
        self._consensus.reset("SOURCE_CHANGED")
        self._episodes.reset_for_new_source()

    def set_direction(self, direction: Direction) -> None:
        if direction != self._direction:
            self._direction = direction
            self._consensus.reset("DIRECTION_CHANGED", keep_tracks=True)

    def set_profile_and_namespace(self, profile: str, namespace: str | None = None) -> None:
        ns = namespace or profile
        if profile != self._profile or ns != self._namespace:
            self._profile = profile
            self._namespace = ns
            self._consensus.reset("PROFILE_CHANGED", keep_tracks=True)

    def set_roi_key(self, roi_key: str) -> None:
        if roi_key != self._roi_key:
            self._roi_key = roi_key
            self._consensus.reset("ROI_CHANGED", keep_tracks=True)

    def _build_context(self) -> AccessDecisionContext:
        return AccessDecisionContext(
            source_type=self._active_source_type,
            active_source_epoch=self._active_source_epoch,
            namespace=self._namespace,
            direction=self._direction,
            run_id=self._run_meta.run_id,
            config_hash=self._run_meta.config_hash,
            system_healthy=self._system_healthy,
            system_error_reason=self._system_error_reason,
            barrier_state=self._barrier.state,
            has_active_command=self._barrier.active_command_id is not None,
            allow_exit_for_open_visit=self._config.access.allow_exit_for_open_visit,
            automatic_open_for_file_sources=self._config.access.automatic_open_for_file_sources,
            max_observation_age_ms=self._config.vision.max_observation_age_ms,
        )

    def process_inference(
        self,
        frame: FramePacket,
        result: EngineInferenceResult,
    ) -> DomainStepOutcome:
        """Serijalizirana obrada jednog rezultata inferencije -> konsenzus -> odluka -> outbox."""
        # APP-007: odbaci zakašnjele kadrove prethodne epohe izvora
        if self._active_source_epoch and frame.source_epoch != self._active_source_epoch:
            empty_cons = ConsensusResult(
                status=AccessStatus.NO_PLATE,
                stable_reading=None,
                leading_key=None,
                leading_votes=0,
                window_size=0,
                agreement_ratio=0.0,
                active_track_count=0,
                closed_track_ids=(),
                reason_code="IGNORED_STALE_EPOCH",
            )
            return DomainStepOutcome(
                consensus=empty_cons,
                decision=None,
                dispatch=None,
                ignored_stale_epoch=True,
            )

        now_mono_ns = self._clock.monotonic_ns()
        ctx = self._build_context()

        # Pojedinačna slika ne prolazi kroz vremenski konsenzus (SDD §11.5)
        if frame.source_kind == "image":
            return self._process_single_image_result(frame, result, ctx)

        cons = self._consensus.update(
            result.observations,
            source_epoch=frame.source_epoch,
            now_monotonic_ns=now_mono_ns,
            profile=self._profile,
            direction=self._direction.value,
            roi_key=self._roi_key,
        )
        self._episodes.on_tracks_closed(cons.closed_track_ids)

        if cons.stable_reading is None:
            decision = self._access.decide(cons, ctx)
            return DomainStepOutcome(consensus=cons, decision=decision, dispatch=None)

        # Provjeri epizodu i ponovno naoružavanje (TRACK-011)
        reading = cons.stable_reading
        rearm = self._episodes.check_rearm(
            source_epoch=reading.source_epoch,
            track_id=reading.track_id,
            namespace=self._namespace,
            plate_key=reading.normalized_key,
            direction=self._direction,
            now_monotonic_ns=now_mono_ns,
            barrier_cycle_active=(self._barrier.active_command_id is not None),
        )
        if not rearm.allowed_to_decide:
            # Vrati postojeću odluku ako je ista epizoda već odlučena, bez novog eventa/naredbe
            existing = self._event_repo.get_event_by_episode_key(rearm.episode_key)
            if existing is not None:
                existing_cmd = self._event_repo.get_command_by_event_id(existing.id)
                dup_dec = AccessDecision(
                    decision_id=existing.id,
                    episode_key=existing.episode_key,
                    namespace=existing.namespace,
                    plate_key=existing.plate_key,
                    source_type=ctx.source_type,
                    direction=Direction(existing.direction),
                    status=AccessStatus(existing.decision),
                    reason_code=rearm.reason_code,
                    reason_hr="Epizoda je već obrađena — uklonite tablicu pa je ponovno prikažite za novi ciklus.",
                    permission_id=existing.permission_id,
                    permission_revision=existing.permission_revision,
                    observation_id=existing.observation_id,
                    occurred_at_ms=existing.occurred_at_ms,
                    run_id=existing.run_id,
                    barrier_command_id=existing_cmd.id if existing_cmd is not None else None,
                    is_duplicate_episode=True,
                    persisted=True,
                )
                return DomainStepOutcome(consensus=cons, decision=dup_dec, dispatch=None)
            wait_dec = AccessDecision(
                decision_id="cooldown",
                episode_key=rearm.episode_key,
                namespace=ctx.namespace,
                plate_key=reading.normalized_key,
                source_type=ctx.source_type,
                direction=ctx.direction,
                status=AccessStatus.STABILIZING,
                reason_code=rearm.reason_code,
                reason_hr="Čekanje završetka prethodnog ciklusa ili cooldowna…",
                permission_id=None,
                permission_revision=None,
                observation_id=reading.last_observation.observation_id,
                occurred_at_ms=self._clock.utc_ms(),
                run_id=ctx.run_id,
                persisted=False,
            )
            return DomainStepOutcome(consensus=cons, decision=wait_dec, dispatch=None)

        decision = self._access.decide_stable_reading(reading, ctx)
        dispatch: DispatchResult | None = None
        if decision.persisted and not decision.is_duplicate_episode:
            self._episodes.record_decision(
                episode_key=decision.episode_key,
                track_id=reading.track_id,
                namespace=self._namespace,
                plate_key=reading.normalized_key,
                direction=self._direction,
                decided_monotonic_ns=now_mono_ns,
            )
            if decision.barrier_command_id is not None:
                dispatch = self._dispatcher.dispatch_command(decision.barrier_command_id)

        return DomainStepOutcome(consensus=cons, decision=decision, dispatch=dispatch)

    def _process_single_image_result(
        self,
        frame: FramePacket,
        result: EngineInferenceResult,
        ctx: AccessDecisionContext,
    ) -> DomainStepOutcome:
        """Jedna učitana slika daje pojedinačno očitanje bez vremenskog konsenzusa i bez auto-OPEN-a."""
        obs_list = result.observations
        if not obs_list:
            cons = ConsensusResult(
                status=AccessStatus.NO_PLATE, stable_reading=None, leading_key=None,
                leading_votes=0, window_size=0, agreement_ratio=0.0, active_track_count=0,
                closed_track_ids=(), reason_code="SINGLE_IMAGE_NO_PLATE",
            )
            return DomainStepOutcome(consensus=cons, decision=self._access.decide(cons, ctx), dispatch=None)

        if len(obs_list) > 1:
            cons = ConsensusResult(
                status=AccessStatus.AMBIGUOUS, stable_reading=None, leading_key=None,
                leading_votes=0, window_size=1, agreement_ratio=0.0, active_track_count=len(obs_list),
                closed_track_ids=(), reason_code="SINGLE_IMAGE_MULTIPLE_PLATES", latest_observation=obs_list[0],
            )
            return DomainStepOutcome(consensus=cons, decision=self._access.decide(cons, ctx), dispatch=None)

        obs = obs_list[0]
        if (
            not obs.valid_format or not obs.normalized_key or obs.profile != self._profile
            or obs.ocr_score is None or obs.ocr_score < self._config.vision.ocr_score_threshold
            or (self._config.vision.char_min_score_threshold is not None
                and obs.char_min_score is not None
                and obs.char_min_score < self._config.vision.char_min_score_threshold)
            or "NO_AUTO_APPROVAL_MISSING_OCR_SCORE" in obs.quality_flags
        ):
            cons = ConsensusResult(
                status=AccessStatus.UNREADABLE, stable_reading=None, leading_key=obs.normalized_key,
                leading_votes=0, window_size=1, agreement_ratio=0.0, active_track_count=1,
                closed_track_ids=(), reason_code="SINGLE_IMAGE_UNREADABLE", latest_observation=obs,
            )
            return DomainStepOutcome(consensus=cons, decision=self._access.decide(cons, ctx), dispatch=None)

        from prolaz.domain.consensus import StableReading  # noqa: PLC0415

        single_reading = StableReading(
            source_id=obs.source_id,
            source_epoch=obs.source_epoch,
            track_id=1,
            normalized_key=obs.normalized_key,
            profile=obs.profile,
            votes=1,
            window_size=1,
            agreement_ratio=1.0,
            span_ms=0.0,
            last_observation=obs,
            last_captured_monotonic_ns=obs.captured_monotonic_ns,
            last_captured_utc_ms=obs.captured_utc_ms,
        )
        cons = ConsensusResult(
            status=AccessStatus.STABILIZING, stable_reading=single_reading,
            leading_key=obs.normalized_key, leading_votes=1, window_size=1,
            agreement_ratio=1.0, active_track_count=1, closed_track_ids=(),
            reason_code="SINGLE_IMAGE_READ", latest_observation=obs,
        )
        decision = self._access.decide_stable_reading(single_reading, ctx)
        return DomainStepOutcome(consensus=cons, decision=decision, dispatch=None)

    def confirm_passage(
        self,
        command_id: str,
        direction: Direction | None = None,
        origin: PassageOrigin = PassageOrigin.UI_SIMULATED,
    ) -> PassageConfirmationResult:
        """Potvrđuje simulirani prolazak za aktivnu otvorenu naredbu i javlja simulatoru zatvaranje."""
        dir_to_use = direction or self._direction
        res = self._passages.confirm(command_id, dir_to_use, origin=origin)
        self._barrier.notify_passage_confirmed(command_id)
        return res

    def manual_override_open(self, *, reason: str, plate_key: str | None = None) -> tuple[AccessDecision, DispatchResult | None]:
        ctx = self._build_context()
        dec = self._access.manual_override_open(reason=reason, context=ctx, plate_key=plate_key)
        disp = self._dispatcher.dispatch_command(dec.barrier_command_id) if dec.barrier_command_id else None
        return dec, disp

    def manual_close_visit(self, visit_id: str, *, reason: str) -> VisitRecord:
        return self._passages.manual_close_visit(visit_id, reason=reason)

    def list_permissions(
        self,
        *,
        namespace: str | None = None,
        search: str | None = None,
        enabled: bool | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[PlatePermissionRecord]:
        return self._permissions.list(
            namespace=namespace, search=search, enabled=enabled, limit=limit, offset=offset
        )

    def list_events(
        self,
        *,
        namespace: str | None = None,
        plate_search: str | None = None,
        decision: str | None = None,
        direction: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AccessEventRecord]:
        return self._event_repo.list_events(
            namespace=namespace,
            plate_search=plate_search,
            decision=decision,
            direction=direction,
            limit=limit,
            offset=offset,
        )

    def list_visits(
        self,
        *,
        namespace: str | None = None,
        status: str | None = None,
        plate_search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[VisitRecord]:
        return self._visit_repo.list_visits(
            namespace=namespace, status=status, plate_search=plate_search, limit=limit, offset=offset
        )

    def close(self) -> None:
        self._db.close()
