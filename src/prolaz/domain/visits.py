"""Potvrda simuliranog prolaska (passage) i transakcijska evidencija boravaka (VISIT-002..008)."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from prolaz.domain.clock import Clock, SystemClock
from prolaz.domain.models import Direction, PassageOrigin
from prolaz.persistence.database import Database
from prolaz.persistence.repositories import (
    EventAndOutboxRepository,
    PassageRecord,
    PermissionRepository,
    VisitRecord,
    VisitRepository,
)


class PassageOutcome(StrEnum):
    ENTRY_VISIT_OPENED = "ENTRY_VISIT_OPENED"
    ALREADY_INSIDE = "ALREADY_INSIDE"
    EXIT_VISIT_CLOSED = "EXIT_VISIT_CLOSED"
    EXIT_CLOCK_ANOMALY = "EXIT_CLOCK_ANOMALY"
    EXIT_WITHOUT_ENTRY = "EXIT_WITHOUT_ENTRY"
    DUPLICATE_PASSAGE_IGNORED = "DUPLICATE_PASSAGE_IGNORED"
    MANUAL_OVERRIDE_PASSED = "MANUAL_OVERRIDE_PASSED"


@dataclass(frozen=True)
class PassageConfirmationResult:
    outcome: PassageOutcome
    passage: PassageRecord
    visit: VisitRecord | None
    message_hr: str
    already_confirmed: bool = False


class PassageValidationError(ValueError):
    """Pokušaj potvrde prolaska za nepostojeću, pogrešnu ili neotvorenu naredbu."""


class PassageService:
    """Atomarna potvrda prolaska i upravljanje boravcima (SDD §13, §14.3, VISIT-002..008).

    Pravila:
    - Samo zasebna potvrda simuliranog prolaska (`confirm`) smije stvoriti ili zatvoriti boravak.
    - Upis `passages` i izmjena `visits` odvijaju se u ISTOJ SQLite transakciji.
    - Ponovljena potvrda za isti `barrier_command_id` idempotentno vraća prethodni rezultat.
    - Skok UTC sata unatrag pri izlasku označava se kao `CLOCK_ANOMALY` (duration_s=None),
      nikada kao negativno valjano trajanje.
    - Ručno zatvaranje boravka (`manual_close_visit`) zahtijeva razlog i čuva before/after audit.
    """

    def __init__(
        self,
        db: Database,
        *,
        clock: Clock | None = None,
        after_passage_insert_hook: Callable[[], None] | None = None,
    ) -> None:
        self._db = db
        self._clock = clock or SystemClock()
        self._event_repo = EventAndOutboxRepository(db)
        self._visit_repo = VisitRepository(db)
        self._perm_repo = PermissionRepository(db)
        # Opcionalni testni hook za simulaciju kvara između upisa passagea i boravka (VISIT-010)
        self._after_passage_insert_hook = after_passage_insert_hook

    def confirm(
        self,
        command_id: str,
        direction: Direction,
        origin: PassageOrigin | str = PassageOrigin.UI_SIMULATED,
    ) -> PassageConfirmationResult:
        """Potvrđuje simulirani prolazak za točno jednu odobrenu i otvorenu naredbu rampe."""
        origin_val = origin.value if isinstance(origin, PassageOrigin) else str(origin)
        now_ms = self._clock.utc_ms()

        with self._db.transaction() as conn:
            cmd = self._event_repo.get_command_by_id(command_id)
            if cmd is None:
                raise PassageValidationError(f"Naredba rampe '{command_id}' ne postoji.")

            event = self._event_repo.get_event_by_id(cmd.access_event_id)
            if event is None:
                raise PassageValidationError(f"Povezana odluka za naredbu '{command_id}' ne postoji.")

            if event.decision not in {"ALLOWED", "MANUAL_OVERRIDE"}:
                raise PassageValidationError(
                    f"Prolazak nije dopušten za odluku sa statusom '{event.decision}'."
                )

            if event.direction != direction.value:
                raise PassageValidationError(
                    f"Smjer potvrde ({direction.value}) ne odgovara smjeru odobrene odluke ({event.direction})."
                )

            # VISIT-003: idempotentni povrat ako je passage za ovu naredbu već potvrđen
            existing_passage = self._visit_repo.get_passage_by_command_id(command_id)
            if existing_passage is not None:
                existing_visit = None
                if event.plate_key:
                    existing_visit = self._visit_repo.get_open_visit(event.namespace, event.plate_key)
                return PassageConfirmationResult(
                    outcome=PassageOutcome.DUPLICATE_PASSAGE_IGNORED,
                    passage=existing_passage,
                    visit=existing_visit,
                    message_hr="Prolazak za ovu naredbu već je ranije potvrđen (bez duplikata).",
                    already_confirmed=True,
                )

            # Za prvu potvrdu naredba mora biti u potvrđenom OPEN_ACK stanju
            if cmd.state != "OPEN_ACK":
                raise PassageValidationError(
                    f"Prolazak se može potvrditi tek kada rampa potvrdi otvaranje (OPEN_ACK); "
                    f"trenutno stanje naredbe je '{cmd.state}'."
                )

            passage = self._visit_repo.insert_passage(
                conn,
                passage_id=str(uuid.uuid4()),
                barrier_command_id=command_id,
                direction=direction.value,
                confirmed_at_ms=now_ms,
                origin=origin_val,
            )

            # Testni hook za injekciju greške između passage i visit upisa (VISIT-010)
            if self._after_passage_insert_hook is not None:
                self._after_passage_insert_hook()

            # Ako je ručni override bez poznate oznake, bilježi samo prolazak bez boravka
            if not event.plate_key:
                return PassageConfirmationResult(
                    outcome=PassageOutcome.MANUAL_OVERRIDE_PASSED,
                    passage=passage,
                    visit=None,
                    message_hr="Ručni simulirani prolazak zabilježen (bez povezane oznake vozila).",
                )

            # ENTRY grana (VISIT-004)
            if direction == Direction.ENTRY:
                open_visit = self._visit_repo.get_open_visit(event.namespace, event.plate_key)
                if open_visit is not None:
                    self._perm_repo.append_audit_log(
                        conn,
                        action="ALREADY_INSIDE",
                        entity_type="visit",
                        entity_id=open_visit.id,
                        before=open_visit.to_dict(),
                        after=open_visit.to_dict(),
                        reason=f"Ponovni ulazak dok već postoji otvoren boravak (passage {passage.id}).",
                        created_at_ms=now_ms,
                    )
                    return PassageConfirmationResult(
                        outcome=PassageOutcome.ALREADY_INSIDE,
                        passage=passage,
                        visit=open_visit,
                        message_hr=f"Vozilo {event.plate_key} već ima otvoren boravak — drugi boravak nije stvoren.",
                    )

                new_visit = self._visit_repo.insert_open_visit(
                    conn,
                    visit_id=str(uuid.uuid4()),
                    namespace=event.namespace,
                    plate_key=event.plate_key,
                    entry_passage_id=passage.id,
                    entry_at_ms=now_ms,
                )
                return PassageConfirmationResult(
                    outcome=PassageOutcome.ENTRY_VISIT_OPENED,
                    passage=passage,
                    visit=new_visit,
                    message_hr=f"Evidentiran simulirani ulazak i otvoren boravak za {event.plate_key}.",
                )

            # EXIT grana (VISIT-005, VISIT-006)
            open_visit = self._visit_repo.get_open_visit(event.namespace, event.plate_key)
            if open_visit is None:
                self._perm_repo.append_audit_log(
                    conn,
                    action="EXIT_WITHOUT_ENTRY",
                    entity_type="passage",
                    entity_id=passage.id,
                    before=None,
                    after={
                        "passage_id": passage.id,
                        "namespace": event.namespace,
                        "plate_key": event.plate_key,
                        "confirmed_at_ms": now_ms,
                    },
                    reason="Potvrđen simulirani izlazak bez otvorenog boravka.",
                    created_at_ms=now_ms,
                )
                return PassageConfirmationResult(
                    outcome=PassageOutcome.EXIT_WITHOUT_ENTRY,
                    passage=passage,
                    visit=None,
                    message_hr=f"Izlazak bez otvorenog ulaska (EXIT_WITHOUT_ENTRY) za {event.plate_key}.",
                )

            delta_ms = now_ms - open_visit.entry_at_ms
            if delta_ms < 0:
                closed_anom = self._visit_repo.close_visit(
                    conn,
                    visit_id=open_visit.id,
                    exit_passage_id=passage.id,
                    exit_at_ms=now_ms,
                    duration_s=None,
                    status="CLOCK_ANOMALY",
                    notes=f"Anomalija sata: exit_at_ms ({now_ms}) < entry_at_ms ({open_visit.entry_at_ms}).",
                )
                return PassageConfirmationResult(
                    outcome=PassageOutcome.EXIT_CLOCK_ANOMALY,
                    passage=passage,
                    visit=closed_anom,
                    message_hr=f"Otkrivena anomalija sistemskog sata pri izlasku {event.plate_key} (CLOCK_ANOMALY).",
                )

            duration_s = round(delta_ms / 1000.0, 3)
            closed = self._visit_repo.close_visit(
                conn,
                visit_id=open_visit.id,
                exit_passage_id=passage.id,
                exit_at_ms=now_ms,
                duration_s=duration_s,
                status="CLOSED",
            )
            return PassageConfirmationResult(
                outcome=PassageOutcome.EXIT_VISIT_CLOSED,
                passage=passage,
                visit=closed,
                message_hr=f"Evidentiran simulirani izlazak za {event.plate_key} (trajanje: {int(round(duration_s))} s).",
            )

    def manual_close_visit(
        self,
        visit_id: str,
        *,
        reason: str,
    ) -> VisitRecord:
        """VISIT-008: auditirano ručno zatvaranje otvorenog boravka sa statusom MANUAL_CORRECTION."""
        clean_reason = reason.strip()
        if not clean_reason:
            raise ValueError("Ručno zatvaranje boravka zahtijeva ne-prazan razlog.")

        now_ms = self._clock.utc_ms()
        with self._db.transaction() as conn:
            existing = self._visit_repo.get_visit_by_id(visit_id)
            if existing is None:
                raise PassageValidationError(f"Boravak '{visit_id}' ne postoji.")
            if existing.status != "OPEN":
                raise PassageValidationError(
                    f"Boravak '{visit_id}' već je zatvoren (status: {existing.status})."
                )

            delta_ms = now_ms - existing.entry_at_ms
            duration_s = round(delta_ms / 1000.0, 3) if delta_ms >= 0 else None
            updated = self._visit_repo.close_visit(
                conn,
                visit_id=existing.id,
                exit_passage_id=None,
                exit_at_ms=now_ms,
                duration_s=duration_s,
                status="MANUAL_CORRECTION",
                notes=f"MANUAL_CORRECTION: {clean_reason}",
            )
            self._perm_repo.append_audit_log(
                conn,
                action="MANUAL_CORRECTION",
                entity_type="visit",
                entity_id=updated.id,
                before=existing.to_dict(),
                after=updated.to_dict(),
                reason=clean_reason,
                created_at_ms=now_ms,
            )
            return updated
