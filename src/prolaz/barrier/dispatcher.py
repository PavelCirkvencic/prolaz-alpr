"""Trajni izlazni red naredbi (OutboxDispatcher) s idempotentnim slanjem i restart oporavkom (BARRIER-006..008)."""

from __future__ import annotations

from dataclasses import dataclass

from prolaz.barrier.interface import (
    BarrierAckStatus,
    BarrierAdapter,
    BarrierEvent,
    BarrierOpenResult,
)
from prolaz.domain.clock import Clock, SystemClock
from prolaz.persistence.database import Database
from prolaz.persistence.repositories import BarrierCommandRecord, EventAndOutboxRepository


@dataclass(frozen=True)
class DispatchResult:
    command_id: str
    dispatched: bool
    final_state: str
    attempts: int
    ack_status: BarrierAckStatus | None = None
    error: str | None = None


class OutboxDispatcher:
    """Predaje simulatoru isključivo potvrđeno upisane PENDING naredbe i vodi njihov trajni status.

    Pravila (SDD §12.3, BARRIER-006..008):
    - Pri novom pokretanju `recover_on_startup()` sve zatečene `PENDING`/`SENT` naredbe iz
      prethodne sesije označava kao `INTERRUPTED` — NIKADA ih ne reproducira automatski!
    - Za aktivnu potvrđenu naredbu šalje njezin isti UUID simulatoru, uz ograničeni broj
      pokušaja (`max_attempts`) i provjeru `status(command_id)` prije ponovnog slanja.
    - Sluša `BarrierEvent` događaje simulatora i trajno zapisuje `OPEN_ACK`, `NO_PASSAGE`,
      `COMPLETED` i `FAILED`.
    """

    def __init__(
        self,
        db: Database,
        adapter: BarrierAdapter,
        *,
        clock: Clock | None = None,
        max_attempts: int = 3,
    ) -> None:
        self._db = db
        self._adapter = adapter
        self._clock = clock or SystemClock()
        self._repo = EventAndOutboxRepository(db)
        self._max_attempts = max(1, int(max_attempts))
        self._adapter.add_listener(self._on_barrier_event)

    def recover_on_startup(self) -> list[str]:
        """BARRIER-008: označava nedovršene stare PENDING/SENT naredbe kao INTERRUPTED bez slanja."""
        stale = self._repo.list_commands_by_states(("PENDING", "SENT", "OPEN_ACK"))
        if not stale:
            return []
        now_ms = self._clock.utc_ms()
        interrupted_ids: list[str] = []
        with self._db.transaction() as conn:
            for cmd in stale:
                self._repo.update_command_state(
                    conn,
                    command_id=cmd.id,
                    state="INTERRUPTED",
                    completed_at_ms=now_ms,
                    error="Prekinuto ponovnim pokretanjem aplikacije (bez automatskog replay-a).",
                )
                interrupted_ids.append(cmd.id)
        return interrupted_ids

    def dispatch_command(self, command_id: str) -> DispatchResult:
        """Predaje jednu već commitanu PENDING/SENT naredbu simulatoru uz ograničeni retry istog UUID-a."""
        cmd: BarrierCommandRecord | None = self._repo.get_command_by_id(command_id)
        if cmd is None:
            raise ValueError(f"Naredba '{command_id}' ne postoji u bazi (nije commitana).")

        if cmd.state in {"OPEN_ACK", "COMPLETED", "NO_PASSAGE", "INTERRUPTED"}:
            return DispatchResult(
                command_id=cmd.id,
                dispatched=False,
                final_state=cmd.state,
                attempts=cmd.attempts,
            )

        if cmd.attempts >= self._max_attempts:
            with self._db.transaction() as conn:
                updated = self._repo.update_command_state(
                    conn,
                    command_id=cmd.id,
                    state="FAILED",
                    completed_at_ms=self._clock.utc_ms(),
                    error=f"Dosegnut maksimalan broj pokušaja slanja ({self._max_attempts}).",
                )
            return DispatchResult(
                command_id=updated.id,
                dispatched=False,
                final_state=updated.state,
                attempts=updated.attempts,
                error=updated.error,
            )

        # Prije ponovnog slanja provjeri status istog UUID-a na simulatoru (BARRIER-007)
        existing_status: BarrierOpenResult | None = self._adapter.status(cmd.id)
        now_ms = self._clock.utc_ms()

        if existing_status is not None:
            res = existing_status
        else:
            with self._db.transaction() as conn:
                cmd = self._repo.update_command_state(
                    conn,
                    command_id=cmd.id,
                    state="SENT",
                    sent_at_ms=now_ms,
                    increment_attempts=True,
                    error=None,
                )
            try:
                res = self._adapter.open(cmd.id)
            except Exception as exc:
                err_msg = str(exc)
                next_state = "FAILED" if cmd.attempts >= self._max_attempts else "SENT"
                with self._db.transaction() as conn:
                    updated = self._repo.update_command_state(
                        conn,
                        command_id=cmd.id,
                        state=next_state,
                        completed_at_ms=self._clock.utc_ms() if next_state == "FAILED" else None,
                        error=err_msg,
                    )
                return DispatchResult(
                    command_id=updated.id,
                    dispatched=False,
                    final_state=updated.state,
                    attempts=updated.attempts,
                    error=err_msg,
                )

        if res.ack_status in {BarrierAckStatus.ACCEPTED, BarrierAckStatus.DUPLICATE_IGNORED}:
            return DispatchResult(
                command_id=cmd.id,
                dispatched=True,
                final_state=cmd.state,
                attempts=cmd.attempts,
                ack_status=res.ack_status,
            )

        # BUSY ili FAULT -> zabilježi grešku; ako je dosegnut limit pokušaja, trajno označi FAILED
        next_state = "FAILED" if (cmd.attempts >= self._max_attempts or res.ack_status == BarrierAckStatus.FAULT) else "PENDING"
        with self._db.transaction() as conn:
            updated = self._repo.update_command_state(
                conn,
                command_id=cmd.id,
                state=next_state,
                completed_at_ms=self._clock.utc_ms() if next_state == "FAILED" else None,
                error=res.message,
            )
        return DispatchResult(
            command_id=updated.id,
            dispatched=False,
            final_state=updated.state,
            attempts=updated.attempts,
            ack_status=res.ack_status,
            error=res.message,
        )

    def _on_barrier_event(self, event: BarrierEvent) -> None:
        if not event.command_id:
            return
        cmd = self._repo.get_command_by_id(event.command_id)
        if cmd is None:
            return

        if event.event_type == "OPEN_ACK":
            with self._db.transaction() as conn:
                self._repo.update_command_state(
                    conn,
                    command_id=cmd.id,
                    state="OPEN_ACK",
                    ack_at_ms=event.occurred_at_ms,
                    error=None,
                )
        elif event.event_type == "NO_PASSAGE":
            with self._db.transaction() as conn:
                self._repo.update_command_state(
                    conn,
                    command_id=cmd.id,
                    state="NO_PASSAGE",
                    completed_at_ms=event.occurred_at_ms,
                    error=event.detail,
                )
        elif event.event_type == "CYCLE_COMPLETED":
            if cmd.state not in {"NO_PASSAGE", "FAILED", "INTERRUPTED"}:
                with self._db.transaction() as conn:
                    self._repo.update_command_state(
                        conn,
                        command_id=cmd.id,
                        state="COMPLETED",
                        completed_at_ms=event.occurred_at_ms,
                        error=None,
                    )
        elif event.event_type == "FAULT":
            with self._db.transaction() as conn:
                self._repo.update_command_state(
                    conn,
                    command_id=cmd.id,
                    state="FAILED",
                    completed_at_ms=event.occurred_at_ms,
                    error=event.detail,
                )
