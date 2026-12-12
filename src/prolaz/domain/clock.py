"""Zamjenjivi izvori vremena (UTC milisekunde + monoton sat u nanosekundama)."""

from __future__ import annotations

import datetime
import time
from typing import Protocol
from zoneinfo import ZoneInfo

ZAGREB_TZ = ZoneInfo("Europe/Zagreb")


class Clock(Protocol):
    """Ugovor sata koji odvaja zidno UTC vrijeme od monotonog sata za latencije i timeoutove."""

    def utc_ms(self) -> int:
        """Trenutno UTC vrijeme kao cijeli broj milisekundi od Unix epohe."""
        ...

    def monotonic_ns(self) -> int:
        """Monotono vrijeme u nanosekundama (neovisno o promjenama sistemskog sata)."""
        ...


class SystemClock:
    """Produkcijska implementacija sata temeljena na sistemskom vremenu."""

    def utc_ms(self) -> int:
        return time.time_ns() // 1_000_000

    def monotonic_ns(self) -> int:
        return time.monotonic_ns()


class FakeClock:
    """Kontrolirani deterministički sat za testove; UTC i monoton sat pomiču se neovisno."""

    def __init__(
        self,
        utc_ms: int = 1_796_115_600_000,  # 2026-12-01T09:00:00Z
        monotonic_ns: int = 1_000_000_000,
    ) -> None:
        self._utc_ms = int(utc_ms)
        self._monotonic_ns = int(monotonic_ns)

    def utc_ms(self) -> int:
        return self._utc_ms

    def monotonic_ns(self) -> int:
        return self._monotonic_ns

    def advance_ms(self, delta_ms: int) -> None:
        """Pomiče oba sata naprijed za zadani broj milisekundi (simulacija normalnog protoka)."""
        if delta_ms < 0:
            raise ValueError("Normalno napredovanje sata ne smije biti negativno.")
        self._utc_ms += int(delta_ms)
        self._monotonic_ns += int(delta_ms) * 1_000_000

    def jump_utc_ms(self, delta_ms: int) -> None:
        """Pomiče samo UTC zidni sat (simulacija NTP/DST/korisničke promjene sistemskog sata)."""
        self._utc_ms += int(delta_ms)

    def set_utc_ms(self, value_ms: int) -> None:
        self._utc_ms = int(value_ms)

    def advance_monotonic_ns(self, delta_ns: int) -> None:
        if delta_ns < 0:
            raise ValueError("Monoton sat ne može ići unatrag.")
        self._monotonic_ns += int(delta_ns)


def format_utc_iso(utc_ms: int) -> str:
    """Pretvara UTC milisekunde u ISO 8601 zapis sa sufiksom Z."""
    dt = datetime.datetime.fromtimestamp(utc_ms / 1000.0, tz=datetime.UTC)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def format_local_zagreb(utc_ms: int) -> str:
    """Pretvara UTC milisekunde u čitljivo lokalno vrijeme u zoni Europe/Zagreb."""
    dt = datetime.datetime.fromtimestamp(utc_ms / 1000.0, tz=datetime.UTC).astimezone(ZAGREB_TZ)
    return dt.strftime("%d.%m.%Y. %H:%M:%S %Z")
