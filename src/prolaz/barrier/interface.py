"""Ugovor adaptera rampe (BARRIER-001, SDD §12.4, §15.2)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from prolaz.domain.models import BarrierState


class BarrierAckStatus(StrEnum):
    ACCEPTED = "ACCEPTED"
    DUPLICATE_IGNORED = "DUPLICATE_IGNORED"
    BUSY = "BUSY"
    FAULT = "FAULT"


@dataclass(frozen=True)
class BarrierOpenResult:
    """Rezultat poziva open(command_id) s očuvanom vezom na ID naredbe."""

    command_id: str
    ack_status: BarrierAckStatus
    barrier_state: BarrierState
    message: str


@dataclass(frozen=True)
class BarrierEvent:
    """Događaj promjene stanja simulatora rampe vezan uz konkretnu naredbu."""

    event_type: str  # STATE_CHANGED | OPEN_ACK | NO_PASSAGE | CYCLE_COMPLETED | FAULT | RESET
    command_id: str | None
    state: BarrierState
    occurred_at_ms: int
    detail: str = ""


BarrierEventListener = Callable[[BarrierEvent], None]


class BarrierAdapter(Protocol):
    """Sučelje simulatora rampe — uvijek jasno označeno kao softverska simulacija."""

    @property
    def state(self) -> BarrierState:
        ...

    @property
    def active_command_id(self) -> str | None:
        ...

    def add_listener(self, listener: BarrierEventListener) -> None:
        ...

    def open(self, command_id: str) -> BarrierOpenResult:
        ...

    def status(self, command_id: str) -> BarrierOpenResult | None:
        ...

    def notify_passage_confirmed(self, command_id: str) -> bool:
        ...

    def trigger_fault(self, reason: str = "Simulirani kvar rampe") -> None:
        ...

    def reset_simulation(self) -> None:
        ...
