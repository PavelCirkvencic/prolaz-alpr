"""Stroj stanja softverskog simulatora rampe (BARRIER-002..005, SDD §12.4).

VAŽNA NAPOMENA:
Ovo je isključivo softverski simulator za laboratorijsku demonstraciju, NE sigurnosni
kontroler stvarne električne rampe. Svi prijelazi koriste ne-blokirajuće timere (Qt QTimer
u aplikaciji ili VirtualTimerScheduler u brzim jediničnim testovima).
"""

from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from prolaz.barrier.interface import (
    BarrierAckStatus,
    BarrierEvent,
    BarrierEventListener,
    BarrierOpenResult,
)
from prolaz.domain.clock import Clock, SystemClock
from prolaz.domain.models import BarrierState


class TimerHandle(Protocol):
    def cancel(self) -> None:
        ...


class TimerScheduler(Protocol):
    def schedule_once(self, delay_ms: int, callback: Callable[[], None]) -> TimerHandle:
        ...


class _QtTimerHandle:
    def __init__(self, timer) -> None:
        self._timer = timer

    def cancel(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer.deleteLater()
            self._timer = None


class QtTimerScheduler:
    """Ne-blokirajući QTimer scheduler za Qt UI dretvu (nikad ne koristi time.sleep)."""

    def schedule_once(self, delay_ms: int, callback: Callable[[], None]) -> TimerHandle:
        from PySide6.QtCore import QTimer  # noqa: PLC0415

        timer = QTimer()
        timer.setSingleShot(True)
        timer.setInterval(max(0, int(delay_ms)))
        timer.timeout.connect(callback)
        timer.start()
        return _QtTimerHandle(timer)


@dataclass
class _VirtualEntry:
    fire_at_ms: int
    seq: int
    callback: Callable[[], None]
    cancelled: bool = False


class _VirtualHandle:
    def __init__(self, entry: _VirtualEntry) -> None:
        self._entry = entry

    def cancel(self) -> None:
        self._entry.cancelled = True


class VirtualTimerScheduler:
    """Deterministički virtualni scheduler za trenutne testove bez stvarnog čekanja (sleep)."""

    def __init__(self, clock: Clock | None = None) -> None:
        self._clock = clock
        self._now_ms: int = 0
        self._seq: int = 0
        self._heap: list[tuple[int, int, _VirtualEntry]] = []

    def schedule_once(self, delay_ms: int, callback: Callable[[], None]) -> TimerHandle:
        self._seq += 1
        entry = _VirtualEntry(
            fire_at_ms=self._now_ms + max(0, int(delay_ms)),
            seq=self._seq,
            callback=callback,
        )
        heapq.heappush(self._heap, (entry.fire_at_ms, entry.seq, entry))
        return _VirtualHandle(entry)

    def advance_ms(self, delta_ms: int) -> int:
        """Pomiče virtualno vrijeme i okida sve zakazane timere po točnom redoslijedu."""
        if delta_ms < 0:
            raise ValueError("delta_ms ne smije biti negativan.")
        target = self._now_ms + int(delta_ms)
        fired = 0
        while self._heap and self._heap[0][0] <= target:
            fire_at, _, entry = heapq.heappop(self._heap)
            if entry.cancelled:
                continue
            step = fire_at - self._now_ms
            self._now_ms = fire_at
            if self._clock is not None and hasattr(self._clock, "advance_ms") and step > 0:
                self._clock.advance_ms(step)
            entry.callback()
            fired += 1
        rem = target - self._now_ms
        self._now_ms = target
        if self._clock is not None and hasattr(self._clock, "advance_ms") and rem > 0:
            self._clock.advance_ms(rem)
        return fired


class BarrierSimulator:
    """Idempotentni stroj stanja simulatora rampe: CLOSED -> OPENING -> OPEN -> CLOSING -> CLOSED."""

    def __init__(
        self,
        *,
        opening_ms: int = 800,
        passage_timeout_ms: int = 10_000,
        closing_ms: int = 800,
        scheduler: TimerScheduler | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._opening_ms = int(opening_ms)
        self._passage_timeout_ms = int(passage_timeout_ms)
        self._closing_ms = int(closing_ms)
        self._scheduler: TimerScheduler = scheduler or QtTimerScheduler()
        self._clock: Clock = clock or SystemClock()

        self._state: BarrierState = BarrierState.CLOSED
        self._active_command_id: str | None = None
        self._active_timer: TimerHandle | None = None
        self._listeners: list[BarrierEventListener] = []
        self._handled_commands: dict[str, BarrierOpenResult] = {}
        self._cycles_started: int = 0
        self._fault_reason: str | None = None

    @property
    def state(self) -> BarrierState:
        return self._state

    @property
    def active_command_id(self) -> str | None:
        return self._active_command_id

    @property
    def cycles_started(self) -> int:
        return self._cycles_started

    @property
    def fault_reason(self) -> str | None:
        return self._fault_reason

    def add_listener(self, listener: BarrierEventListener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def _emit(self, event_type: str, command_id: str | None, detail: str = "") -> None:
        ev = BarrierEvent(
            event_type=event_type,
            command_id=command_id,
            state=self._state,
            occurred_at_ms=self._clock.utc_ms(),
            detail=detail,
        )
        for listener in list(self._listeners):
            listener(ev)

    def _cancel_timer(self) -> None:
        if self._active_timer is not None:
            self._active_timer.cancel()
            self._active_timer = None

    def status(self, command_id: str) -> BarrierOpenResult | None:
        return self._handled_commands.get(command_id)

    def open(self, command_id: str) -> BarrierOpenResult:
        """Pokreće simulirani ciklus otvaranja; idempotentno vraća spremljeni ishod za isti command_id."""
        if not command_id or not command_id.strip():
            raise ValueError("command_id ne smije biti prazan.")

        # BARRIER-003: ponovljeni open za isti command_id nikad ne pokreće drugi ciklus!
        if command_id in self._handled_commands:
            prev = self._handled_commands[command_id]
            return BarrierOpenResult(
                command_id=command_id,
                ack_status=BarrierAckStatus.DUPLICATE_IGNORED,
                barrier_state=self._state,
                message=f"Ponovljeni zahtjev za već obrađenu naredbu '{command_id}' (izvorni status: {prev.ack_status.value}).",
            )

        if self._state == BarrierState.FAULT:
            return BarrierOpenResult(
                command_id=command_id,
                ack_status=BarrierAckStatus.FAULT,
                barrier_state=self._state,
                message=f"Simulirani kvar rampe: {self._fault_reason or 'potreban ručni reset simulatora'}.",
            )

        if self._state != BarrierState.CLOSED or self._active_command_id is not None:
            return BarrierOpenResult(
                command_id=command_id,
                ack_status=BarrierAckStatus.BUSY,
                barrier_state=self._state,
                message=f"Simulator rampe je zauzet u stanju {self._state.value}.",
            )

        self._active_command_id = command_id
        self._state = BarrierState.OPENING
        self._cycles_started += 1

        result = BarrierOpenResult(
            command_id=command_id,
            ack_status=BarrierAckStatus.ACCEPTED,
            barrier_state=self._state,
            message="Simulirana naredba otvaranja prihvaćena.",
        )
        self._handled_commands[command_id] = result
        self._emit("STATE_CHANGED", command_id, "Simulirana rampa se otvara.")

        self._cancel_timer()
        self._active_timer = self._scheduler.schedule_once(
            self._opening_ms,
            lambda cid=command_id: self._on_opened(cid),
        )
        return result

    def _on_opened(self, command_id: str) -> None:
        if self._state != BarrierState.OPENING or self._active_command_id != command_id:
            return
        self._state = BarrierState.OPEN
        self._emit("OPEN_ACK", command_id, "Simulirana rampa je otvorena — čeka potvrdu prolaska.")
        self._emit("STATE_CHANGED", command_id, "Rampa je otvorena (simulacija).")

        self._cancel_timer()
        self._active_timer = self._scheduler.schedule_once(
            self._passage_timeout_ms,
            lambda cid=command_id: self._on_passage_timeout(cid),
        )

    def _on_passage_timeout(self, command_id: str) -> None:
        """BARRIER-004: istek čekanja bez potvrde prolaska šalje NO_PASSAGE i zatvara rampu (ne dira boravak)."""
        if self._state != BarrierState.OPEN or self._active_command_id != command_id:
            return
        self._emit("NO_PASSAGE", command_id, "Isteklo čekanje prolaska — boravak nije promijenjen.")
        self._start_closing(command_id, reason="Zatvaranje nakon isteka čekanja prolaska (simulacija).")

    def notify_passage_confirmed(self, command_id: str) -> bool:
        """Zatvara simuliranu rampu tek nakon što je PassageService potvrdio prolazak za ovaj command_id."""
        if self._state != BarrierState.OPEN or self._active_command_id != command_id:
            return False
        self._start_closing(command_id, reason="Potvrđen simulirani prolazak — rampa se zatvara.")
        return True

    def shutdown(self) -> None:
        """Otkazuje sve aktivne timere simulatora i odjavljuje slušatelje pri gašenju aplikacije."""
        self._cancel_timer()
        self._listeners.clear()

    def _start_closing(self, command_id: str, *, reason: str) -> None:
        self._cancel_timer()
        self._state = BarrierState.CLOSING
        self._emit("STATE_CHANGED", command_id, reason)
        self._active_timer = self._scheduler.schedule_once(
            self._closing_ms,
            lambda cid=command_id: self._on_closed(cid),
        )

    def _on_closed(self, command_id: str) -> None:
        if self._state != BarrierState.CLOSING or self._active_command_id != command_id:
            return
        self._cancel_timer()
        self._state = BarrierState.CLOSED
        self._active_command_id = None
        self._emit("CYCLE_COMPLETED", command_id, "Simulirani ciklus rampe je završen.")
        self._emit("STATE_CHANGED", command_id, "Rampa je zatvorena (simulacija).")

    def trigger_fault(self, reason: str = "Simulirani kvar rampe") -> None:
        """BARRIER-005: prebacuje simulator u FAULT bez stvaranja passagea ni novih OPEN naredbi."""
        self._cancel_timer()
        cid = self._active_command_id
        self._state = BarrierState.FAULT
        self._fault_reason = reason
        self._emit("FAULT", cid, reason)
        self._emit("STATE_CHANGED", cid, f"Simulirani kvar: {reason}")

    def reset_simulation(self) -> None:
        """BARRIER-005: eksplicitni reset softverskog simulatora (nije sigurnosni kontroler fizičke rampe)."""
        self._cancel_timer()
        prev_cid = self._active_command_id
        self._state = BarrierState.CLOSED
        self._active_command_id = None
        self._fault_reason = None
        self._emit("RESET", prev_cid, "Softverski simulator rampe je resetiran u stanje CLOSED.")
        self._emit("STATE_CHANGED", None, "Rampa je zatvorena (simulacija).")
