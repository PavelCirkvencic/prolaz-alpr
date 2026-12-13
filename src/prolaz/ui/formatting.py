"""Hrvatski prikaz datuma, lokalnog vremena (Europe/Zagreb s DST-om) i trajanja boravka (VISIT-007)."""

from __future__ import annotations

import datetime
from zoneinfo import ZoneInfo

ZAGREB_TZ = ZoneInfo("Europe/Zagreb")


def format_utc_ms_local(utc_ms: int | None, *, include_tz: bool = True) -> str:
    """Pretvara UTC milisekunde u čitljivo lokalno vrijeme Europe/Zagreb (ispravno rukuje CET/CEST)."""
    if utc_ms is None:
        return "—"
    dt = datetime.datetime.fromtimestamp(utc_ms / 1000.0, tz=datetime.UTC).astimezone(ZAGREB_TZ)
    if include_tz:
        return dt.strftime("%d.%m.%Y. %H:%M:%S %Z")
    return dt.strftime("%d.%m.%Y. %H:%M:%S")


def format_duration_hr(duration_s: float | None, *, visit_status: str = "CLOSED") -> str:
    """Oblikuje trajanje boravka na aktivnom jeziku bez skrivanja otvorenog stanja ili anomalije sata."""
    from prolaz.ui.i18n import t  # noqa: PLC0415

    if visit_status == "OPEN":
        return t("U tijeku", "In progress")
    if visit_status == "CLOCK_ANOMALY":
        return t("Anomalija sata", "Clock anomaly")
    if duration_s is None:
        return "—"
    if duration_s < 0:
        return t("Anomalija sata", "Clock anomaly")

    total = int(round(duration_s))
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours > 0:
        return f"{hours} h {minutes:02d} min {seconds:02d} s"
    if minutes > 0:
        return f"{minutes} min {seconds:02d} s"
    return f"{seconds} s"


def format_visit_status_hr(status: str) -> str:
    from prolaz.ui.i18n import is_english  # noqa: PLC0415

    if is_english():
        en_map = {
            "OPEN": "In progress",
            "CLOSED": "Closed",
            "MANUAL_CORRECTION": "Manual correction",
            "CLOCK_ANOMALY": "Clock anomaly",
        }
        return en_map.get(status, status)
    mapping = {
        "OPEN": "U tijeku",
        "CLOSED": "Završen",
        "MANUAL_CORRECTION": "Ručni ispravak",
        "CLOCK_ANOMALY": "Anomalija sata",
    }
    return mapping.get(status, status)


def format_score_hr(score: float | None) -> str:
    """Prikazuje sirovi rezultat modela bez lažne tvrdnje o kalibriranoj vjerojatnosti (SDD §10.6)."""
    from prolaz.ui.i18n import is_english  # noqa: PLC0415

    if score is None:
        return "Unavailable" if is_english() else "Nedostupno"
    return f"{score:.2f}" if is_english() else f"{score:.2f}".replace(".", ",")
