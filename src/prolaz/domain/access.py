"""Odluke o pristupu, transakcijski outbox i politika izlaska/ručni override (PERM-006, GATE-001..010)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from enum import StrEnum

from prolaz import __version__
from prolaz.domain.clock import Clock, SystemClock
from prolaz.domain.consensus import ConsensusResult, StableReading
from prolaz.domain.episodes import make_episode_key
from prolaz.domain.models import AccessDecision, AccessStatus, BarrierState, Direction
from prolaz.persistence.database import Database
from prolaz.persistence.repositories import (
    EventAndOutboxRepository,
    PermissionRepository,
    PlatePermissionRecord,
    VisitRepository,
)


class PermissionValidity(StrEnum):
    ACTIVE = "ACTIVE"
    UNKNOWN = "UNKNOWN"
    BLOCKED = "BLOCKED"
    EXPIRED = "EXPIRED"
    WRONG_DIRECTION = "WRONG_DIRECTION"


@dataclass(frozen=True)
class PermissionCheckResult:
    validity: PermissionValidity
    access_status: AccessStatus
    reason_code: str
    reason_hr: str


def evaluate_permission_validity(
    permission: PlatePermissionRecord | None,
    direction: Direction,
    now_utc_ms: int,
) -> PermissionCheckResult:
    """Čista deterministička provjera prava za zadani UTC trenutak i smjer (SDD §12.2, PERM-006).

    Interval valjanosti je poluotvoren: `[valid_from_ms, valid_until_ms)`.
    - Točno na `valid_from_ms` pravo vrijedi.
    - Točno na `valid_until_ms` pravo više NE vrijedi (isteklo).
    - `None` znači otvorenu granicu.
    - `ENTRY` i `EXIT` provjeravaju se zasebno.
    """
    if permission is None:
        return PermissionCheckResult(
            validity=PermissionValidity.UNKNOWN,
            access_status=AccessStatus.UNKNOWN,
            reason_code="NOT_ON_ALLOWLIST",
            reason_hr="Oznaka nije pronađena na popisu dopuštenja.",
        )

    if not permission.enabled:
        return PermissionCheckResult(
            validity=PermissionValidity.BLOCKED,
            access_status=AccessStatus.BLOCKED,
            reason_code="PERMISSION_DISABLED",
            reason_hr="Pravo pristupa za ovu oznaku je deaktivirano.",
        )

    if permission.valid_from_ms is not None and now_utc_ms < permission.valid_from_ms:
        return PermissionCheckResult(
            validity=PermissionValidity.EXPIRED,
            access_status=AccessStatus.EXPIRED,
            reason_code="NOT_YET_VALID",
            reason_hr="Dopuštenje još nije stupilo na snagu.",
        )

    if permission.valid_until_ms is not None and now_utc_ms >= permission.valid_until_ms:
        return PermissionCheckResult(
            validity=PermissionValidity.EXPIRED,
            access_status=AccessStatus.EXPIRED,
            reason_code="VALIDITY_EXPIRED",
            reason_hr="Vremenska valjanost dopuštenja je istekla.",
        )

    if direction == Direction.ENTRY and not permission.entry_allowed:
        return PermissionCheckResult(
            validity=PermissionValidity.WRONG_DIRECTION,
            access_status=AccessStatus.BLOCKED,
            reason_code="ENTRY_NOT_ALLOWED",
            reason_hr="Dopuštenje ne odobrava ulazak u ovom smjeru.",
        )

    if direction == Direction.EXIT and not permission.exit_allowed:
        return PermissionCheckResult(
            validity=PermissionValidity.WRONG_DIRECTION,
            access_status=AccessStatus.BLOCKED,
            reason_code="EXIT_NOT_ALLOWED",
            reason_hr="Dopuštenje ne odobrava izlazak u ovom smjeru.",
        )

    return PermissionCheckResult(
        validity=PermissionValidity.ACTIVE,
        access_status=AccessStatus.ALLOWED,
        reason_code="PERMISSION_ACTIVE",
        reason_hr="Važeće aktivno dopuštenje za odabrani smjer.",
    )


@dataclass(frozen=True)
class AccessDecisionContext:
    """Kontekst donošenja odluke u trenutku ocjenjivanja."""

    source_type: str  # "camera" | "video" | "image" | "synthetic"
    active_source_epoch: str
    namespace: str
    direction: Direction
    run_id: str
    config_hash: str = "unspecified"
    system_healthy: bool = True
    system_error_reason: str | None = None
    barrier_state: BarrierState = BarrierState.CLOSED
    has_active_command: bool = False
    allow_exit_for_open_visit: bool = True
    automatic_open_for_file_sources: bool = False
    max_observation_age_ms: int = 500
    evidence_crop_path: str | None = None


class AccessService:
    """Transakcijski donositelj odluka o pristupu i tvorac PENDING naredbi rampe (GATE-002..010)."""

    def __init__(self, db: Database, *, clock: Clock | None = None) -> None:
        self._db = db
        self._clock = clock or SystemClock()
        self._perm_repo = PermissionRepository(db)
        self._event_repo = EventAndOutboxRepository(db)
        self._visit_repo = VisitRepository(db)

    def _ephemeral_decision(
        self,
        *,
        status: AccessStatus,
        reason_code: str,
        reason_hr: str,
        context: AccessDecisionContext,
        plate_key: str | None = None,
        episode_key: str = "ephemeral",
        observation_id: str | None = None,
    ) -> AccessDecision:
        return AccessDecision(
            decision_id=str(uuid.uuid4()),
            episode_key=episode_key,
            namespace=context.namespace,
            plate_key=plate_key,
            source_type=context.source_type,
            direction=context.direction,
            status=status,
            reason_code=reason_code,
            reason_hr=reason_hr,
            permission_id=None,
            permission_revision=None,
            observation_id=observation_id,
            occurred_at_ms=self._clock.utc_ms(),
            run_id=context.run_id,
            barrier_command_id=None,
            persisted=False,
        )

    def decide(
        self,
        consensus: ConsensusResult,
        context: AccessDecisionContext,
    ) -> AccessDecision:
        """Ocjenjuje rezultat konsenzusa; samo stabilno svježe opažanje ulazi u lookup i trajni zapis."""
        # 0. Zdravlje sustava (fail-closed za nove automatske naredbe)
        if not context.system_healthy:
            return self._ephemeral_decision(
                status=AccessStatus.SYSTEM_ERROR,
                reason_code="SYSTEM_NOT_READY",
                reason_hr=context.system_error_reason or "Sustav trenutačno nije spreman.",
                context=context,
            )

        # 1. Razlikuj NO_PLATE / UNREADABLE / STABILIZING / AMBIGUOUS PRIJE lookup-a prava (GATE-002)
        if consensus.stable_reading is None:
            status = consensus.status
            hr_map = {
                AccessStatus.NO_PLATE: "Nema tablice u kadru.",
                AccessStatus.UNREADABLE: "Tablica je uočena, ali tekst nije dovoljno čitljiv.",
                AccessStatus.STABILIZING: "Prikupljam vremensku potvrdu oznake…",
                AccessStatus.AMBIGUOUS: "Više tablica u aktivnoj zoni — odluka je odgođena.",
            }
            return self._ephemeral_decision(
                status=status,
                reason_code=consensus.reason_code,
                reason_hr=hr_map.get(status, "Odluka još nije donesena."),
                context=context,
                plate_key=consensus.leading_key,
                observation_id=(
                    consensus.latest_observation.observation_id
                    if consensus.latest_observation is not None
                    else None
                ),
            )

        return self.decide_stable_reading(consensus.stable_reading, context)

    def decide_stable_reading(
        self,
        reading: StableReading,
        context: AccessDecisionContext,
    ) -> AccessDecision:
        """Provodi konačnu provjeru svježine, konteksta, prava i transakcijski upis eventa + PENDING naredbe."""
        if not context.system_healthy:
            return self._ephemeral_decision(
                status=AccessStatus.SYSTEM_ERROR,
                reason_code="SYSTEM_NOT_READY",
                reason_hr=context.system_error_reason or "Sustav trenutačno nije spreman.",
                context=context,
                plate_key=reading.normalized_key,
                observation_id=reading.last_observation.observation_id,
            )

        # GATE-003: ponovna provjera svježine i epohe neposredno prije odluke (čak i nakon reda radnika!)
        if reading.source_epoch != context.active_source_epoch:
            return self._ephemeral_decision(
                status=AccessStatus.STABILIZING,
                reason_code="STALE_SOURCE_EPOCH",
                reason_hr="Opažanje pripada prethodnoj epohi izvora i odbačeno je.",
                context=context,
                plate_key=reading.normalized_key,
                observation_id=reading.last_observation.observation_id,
            )

        now_mono_ns = self._clock.monotonic_ns()
        age_ns = now_mono_ns - reading.last_captured_monotonic_ns
        if context.source_type != "image" and age_ns > int(context.max_observation_age_ms) * 1_000_000:
            return self._ephemeral_decision(
                status=AccessStatus.STABILIZING,
                reason_code="STALE_OBSERVATION_AT_DECISION",
                reason_hr="Opažanje je zastarjelo prije donošenja odluke.",
                context=context,
                plate_key=reading.normalized_key,
                observation_id=reading.last_observation.observation_id,
            )

        # Null OCR score ne smije automatski odobriti (GATE-011 / SDD §10.6)
        if reading.last_observation.ocr_score is None:
            return self._ephemeral_decision(
                status=AccessStatus.UNREADABLE,
                reason_code="OCR_SCORE_MISSING",
                reason_hr="Rezultat OCR modela nije dostupan za automatsku odluku.",
                context=context,
                plate_key=reading.normalized_key,
                observation_id=reading.last_observation.observation_id,
            )

        episode_key = make_episode_key(reading.source_epoch, reading.track_id, context.direction)
        now_utc_ms = self._clock.utc_ms()

        # GATE-004..009: sve provjere prava i upis odluke + PENDING naredbe u JEDNOJ transakciji
        with self._db.transaction() as conn:
            # GATE-009: idempotentni povrat postojeće odluke za istu epizodu bez novog eventa/naredbe
            existing = self._event_repo.get_event_by_episode_key(episode_key)
            if existing is not None:
                existing_cmd = self._event_repo.get_command_by_event_id(existing.id)
                return AccessDecision(
                    decision_id=existing.id,
                    episode_key=existing.episode_key,
                    namespace=existing.namespace,
                    plate_key=existing.plate_key,
                    source_type=context.source_type,
                    direction=Direction(existing.direction),
                    status=AccessStatus(existing.decision),
                    reason_code=existing.reason,
                    reason_hr="Već donesena odluka za ovu epizodu (bez ponovnog slanja naredbe).",
                    permission_id=existing.permission_id,
                    permission_revision=existing.permission_revision,
                    observation_id=existing.observation_id,
                    occurred_at_ms=existing.occurred_at_ms,
                    run_id=existing.run_id,
                    barrier_command_id=existing_cmd.id if existing_cmd is not None else None,
                    is_duplicate_episode=True,
                    persisted=True,
                )

            # GATE-004: svježe čitanje trenutačne revizije prava unutar transakcije
            perm = self._perm_repo.get_permission(context.namespace, reading.normalized_key)
            perm_check = evaluate_permission_validity(perm, context.direction, now_utc_ms)

            final_status = perm_check.access_status
            reason_code = perm_check.reason_code
            reason_hr = perm_check.reason_hr

            # GATE-005: eksplicitna iznimka izlaska za postojeći otvoreni boravak (samo EXIT!)
            if (
                context.direction == Direction.EXIT
                and context.allow_exit_for_open_visit
                and final_status != AccessStatus.ALLOWED
            ):
                open_visit = self._visit_repo.get_open_visit(context.namespace, reading.normalized_key)
                if open_visit is not None:
                    final_status = AccessStatus.ALLOWED
                    reason_code = "EXIT_ALLOWED_FOR_OPEN_VISIT"
                    reason_hr = "Izlaz dopušten za postojeći otvoreni boravak."

            # GATE-006 i GATE-007: provjeri smije li nastati PENDING naredba rampe
            should_create_command = False
            if final_status == AccessStatus.ALLOWED:
                is_file_source = context.source_type in {"image", "video"}
                if is_file_source and not context.automatic_open_for_file_sources:
                    reason_code = f"{reason_code}:FILE_SOURCE_NO_AUTO_OPEN"
                    reason_hr = f"{reason_hr} (Automatsko otvaranje za datotečni izvor je isključeno.)"
                elif context.barrier_state != BarrierState.CLOSED or context.has_active_command:
                    reason_code = f"{reason_code}:BARRIER_NOT_READY"
                    reason_hr = f"{reason_hr} (Rampa je zauzeta ili u kvaru — nova naredba nije poslana.)"
                else:
                    should_create_command = True

            # Zapiši run_metadata, observation, access_event i (samo kad treba) barrier_command u ISTOJ transakciji
            self._event_repo.ensure_run_metadata(
                conn,
                run_id=context.run_id,
                started_at_ms=now_utc_ms,
                app_version=__version__,
                config_hash=context.config_hash,
                source_type=context.source_type,
            )
            obs = reading.last_observation
            self._event_repo.insert_observation(
                conn,
                observation_id=obs.observation_id,
                source_id=obs.source_id,
                source_epoch=obs.source_epoch,
                frame_id=obs.frame_id,
                captured_monotonic_ns=obs.captured_monotonic_ns,
                captured_at_ms=obs.captured_utc_ms,
                raw_text=obs.raw_text,
                plate_key=obs.normalized_key,
                profile=obs.profile,
                bbox_xyxy=obs.bbox_xyxy,
                detection_score=obs.detection_score,
                ocr_score=obs.ocr_score,
                char_scores=obs.char_scores,
                valid_format=obs.valid_format,
                quality_flags=obs.quality_flags,
                evidence_crop_path=context.evidence_crop_path,
            )

            decision_id = str(uuid.uuid4())
            self._event_repo.insert_access_event(
                conn,
                event_id=decision_id,
                episode_key=episode_key,
                observation_id=obs.observation_id,
                permission_id=perm.id if perm is not None else None,
                permission_revision=perm.revision if perm is not None else None,
                plate_key=reading.normalized_key,
                namespace=context.namespace,
                direction=context.direction.value,
                decision=final_status.value,
                reason=reason_code,
                occurred_at_ms=now_utc_ms,
                run_id=context.run_id,
            )

            command_id: str | None = None
            if should_create_command:
                command_id = str(uuid.uuid4())
                self._event_repo.insert_barrier_command(
                    conn,
                    command_id=command_id,
                    access_event_id=decision_id,
                    created_at_ms=now_utc_ms,
                    state="PENDING",
                )

        return AccessDecision(
            decision_id=decision_id,
            episode_key=episode_key,
            namespace=context.namespace,
            plate_key=reading.normalized_key,
            source_type=context.source_type,
            direction=context.direction,
            status=final_status,
            reason_code=reason_code,
            reason_hr=reason_hr,
            permission_id=perm.id if perm is not None else None,
            permission_revision=perm.revision if perm is not None else None,
            observation_id=obs.observation_id,
            occurred_at_ms=now_utc_ms,
            run_id=context.run_id,
            barrier_command_id=command_id,
            is_duplicate_episode=False,
            is_manual_override=False,
            persisted=True,
        )

    def manual_override_open(
        self,
        *,
        reason: str,
        context: AccessDecisionContext,
        plate_key: str | None = None,
    ) -> AccessDecision:
        """Auditirano ručno otvaranje simulatora rampe (GATE-010, SDD §12.5).

        - Zahtijeva eksplicitan ne-prazan razlog.
        - Bilježi se kao `MANUAL_OVERRIDE` (NE pribraja se automatskim ALPR odobrenjima).
        - Ne stvara boravak bez zasebne potvrde simuliranog prolaska (`passage`).
        """
        clean_reason = reason.strip()
        if not clean_reason:
            raise ValueError("Ručno otvaranje zahtijeva eksplicitan razlog.")
        if context.barrier_state != BarrierState.CLOSED or context.has_active_command:
            raise RuntimeError("Rampa je zauzeta ili u kvaru; ručno otvaranje nije dopušteno.")

        now_utc_ms = self._clock.utc_ms()
        decision_id = str(uuid.uuid4())
        episode_key = f"manual:{decision_id}:{context.direction.value}"
        command_id = str(uuid.uuid4())

        with self._db.transaction() as conn:
            self._event_repo.ensure_run_metadata(
                conn,
                run_id=context.run_id,
                started_at_ms=now_utc_ms,
                app_version=__version__,
                config_hash=context.config_hash,
                source_type="manual_override",
            )
            self._event_repo.insert_access_event(
                conn,
                event_id=decision_id,
                episode_key=episode_key,
                observation_id=None,
                permission_id=None,
                permission_revision=None,
                plate_key=plate_key,
                namespace=context.namespace,
                direction=context.direction.value,
                decision="MANUAL_OVERRIDE",
                reason=f"MANUAL_OVERRIDE:{clean_reason}",
                occurred_at_ms=now_utc_ms,
                run_id=context.run_id,
            )
            self._event_repo.insert_barrier_command(
                conn,
                command_id=command_id,
                access_event_id=decision_id,
                created_at_ms=now_utc_ms,
                state="PENDING",
            )
            self._perm_repo.append_audit_log(
                conn,
                action="MANUAL_OVERRIDE",
                entity_type="access_event",
                entity_id=decision_id,
                before=None,
                after={
                    "decision_id": decision_id,
                    "command_id": command_id,
                    "direction": context.direction.value,
                    "plate_key": plate_key,
                    "namespace": context.namespace,
                },
                reason=clean_reason,
                created_at_ms=now_utc_ms,
            )

        return AccessDecision(
            decision_id=decision_id,
            episode_key=episode_key,
            namespace=context.namespace,
            plate_key=plate_key,
            source_type="manual_override",
            direction=context.direction,
            status=AccessStatus.ALLOWED,
            reason_code=f"MANUAL_OVERRIDE:{clean_reason}",
            reason_hr=f"Ručno otvaranje (simulacija): {clean_reason}",
            permission_id=None,
            permission_revision=None,
            observation_id=None,
            occurred_at_ms=now_utc_ms,
            run_id=context.run_id,
            barrier_command_id=command_id,
            is_duplicate_episode=False,
            is_manual_override=True,
            persisted=True,
        )
