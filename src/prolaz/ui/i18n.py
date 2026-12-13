"""Lokalizacija grafičkog sučelja aplikacije Prolaz (Hrvatski / English)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from prolaz.domain.models import (
    BARRIER_STATE_LABELS_HR,
    AccessStatus,
    BarrierState,
    Direction,
    status_label_hr,
)

SUPPORTED_LANGUAGES: tuple[str, str] = ("hr", "en")
UI_LANGUAGE_STATE_KEY = "ui_language"

_CURRENT_LANG: str = "hr"

ACCESS_STATUS_LABELS_EN: dict[AccessStatus, str] = {
    AccessStatus.ALLOWED: "Access granted",
    AccessStatus.UNKNOWN: "Plate not on allowlist",
    AccessStatus.BLOCKED: "Access deactivated",
    AccessStatus.EXPIRED: "Permission expired",
    AccessStatus.SYSTEM_ERROR: "System error",
    AccessStatus.STABILIZING: "Confirming reading…",
    AccessStatus.UNREADABLE: "Plate not readable enough",
    AccessStatus.AMBIGUOUS: "Multiple plates in zone",
    AccessStatus.NO_PLATE: "No plate in frame",
}

BARRIER_STATE_LABELS_EN: dict[BarrierState, str] = {
    BarrierState.CLOSED: "Closed (simulation)",
    BarrierState.OPENING: "Opening (simulation)…",
    BarrierState.OPEN: "Open — awaiting passage (simulation)",
    BarrierState.CLOSING: "Closing (simulation)…",
    BarrierState.FAULT: "Simulated barrier fault",
}

_RUNTIME_EXACT_EN: dict[str, str] = {
    "Izvor nije pokrenut": "Source not started",
    "IZVOR: NIJE POKRENUTO": "SOURCE: NOT STARTED",
    "Izvor zaustavljen": "Source stopped",
    "Kraj datoteke (EOF)": "End of file (EOF)",
    "Učitavanje modela…": "Loading models…",
    "Model: pokretanje…": "Model: starting…",
    "Model spreman": "Model ready",
    "Simulirana rampa zatvorena": "Simulated barrier closed",
    "Simulirana rampa se otvara…": "Simulated barrier opening…",
    "Rampa je otvorena (simulacija). Potvrdite simulirani prolazak.": (
        "Barrier is open (simulation). Confirm simulated passage."
    ),
    "Simulirana rampa se zatvara…": "Simulated barrier closing…",
    "Čeka odobrenu oznaku i potvrdu otvaranja.": "Waiting for an authorized plate and open confirmation.",
    "Usmjerite tablicu prema kameri ili učitajte sliku.": "Point a license plate at the camera or open an image.",
    "Važeće aktivno dopuštenje za odabrani smjer.": "Valid active permission for the selected direction.",
    "Oznaka nije pronađena na popisu dopuštenja.": "Plate not found on the allowlist.",
    "Pravo pristupa za ovu oznaku je deaktivirano.": "Access permission for this plate is deactivated.",
    "Dopuštenje još nije stupilo na snagu.": "Permission is not yet valid.",
    "Vremenska valjanost dopuštenja je istekla.": "Permission validity period has expired.",
    "Dopuštenje ne odobrava ulazak u ovom smjeru.": "Permission does not allow entry in this direction.",
    "Dopuštenje ne odobrava izlazak u ovom smjeru.": "Permission does not allow exit in this direction.",
    "Tablica je uočena, ali tekst nije dovoljno čitljiv.": "Plate detected, but text is not sufficiently legible.",
    "Nema detektirane tablice u kadru.": "No license plate detected in frame.",
    "Izvor je zaustavljen. Pokrenite kameru ili učitajte datoteku.": "Source stopped. Start the camera or load a file.",
    "Smjer promijenjen — prikupljaju se nova opažanja.": "Direction changed — collecting new observations.",
    "Epizoda je već obrađena — uklonite tablicu pa je ponovno prikažite za novi ciklus.": (
        "Episode already decided — remove the plate and present it again for a new cycle."
    ),
    "Čekanje završetka prethodnog ciklusa ili cooldowna…": "Waiting for previous cycle or cooldown to finish…",
    "Sustav trenutačno nije spreman.": "System is currently not ready.",
    "Približi tablicu": "Move plate closer",
    "Smanji odsjaj": "Reduce glare",
    "Drži mobitel mirno": "Hold phone steady",
    "Pomakni tablicu u označeno područje": "Move plate inside the ROI box",
    "Dopuštenje je izmijenjeno: promjena vrijedi za iduću odluku i ne poništava već započeti ciklus rampe.": (
        "Permission updated: applies to the next decision without canceling an active barrier cycle."
    ),
}

_RE_CAM_DEVICE = re.compile(r"^Indeks (\d+) \(([^)]+)\) — mogući Qt uređaj: (.+?)(?: \[provjeri.*\])?$")
_RE_CAM_SIMPLE = re.compile(r"^Indeks (\d+) \(([^)]+)\)$")
_RE_SIM_EXIT = re.compile(r"^Evidentiran simulirani izlazak za ([A-Z0-9]+) \(trajanje: (.+)\)\.$")
_RE_SIM_ENTRY = re.compile(r"^Evidentiran simulirani ulazak za ([A-Z0-9]+)\.$")
_RE_SIM_FAULT = re.compile(r"^Simulirani kvar rampe: (.+)$")
_RE_PROFILE_MISMATCH = re.compile(
    r"^Očitano „([^”]+)”, ali ne odgovara aktivnom profilu \(([^)]+)\)\."
)


def get_language() -> str:
    """Vraća aktivni jezik sučelja ('hr' ili 'en')."""
    return _CURRENT_LANG


def is_english() -> bool:
    return _CURRENT_LANG == "en"


def set_language(lang: str) -> str:
    """Postavlja aktivni jezik sučelja ('hr' ili 'en')."""
    global _CURRENT_LANG  # noqa: PLW0603
    normalized = str(lang).strip().lower()
    if normalized not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language: {lang!r} (expected one of {SUPPORTED_LANGUAGES})")
    _CURRENT_LANG = normalized
    return _CURRENT_LANG


def t(hr_text: str, en_text: str) -> str:
    """Vraća tekst na aktivnom jeziku sučelja."""
    return en_text if _CURRENT_LANG == "en" else hr_text


def status_label(status: AccessStatus) -> str:
    if _CURRENT_LANG == "en":
        return ACCESS_STATUS_LABELS_EN.get(status, status.value)
    return status_label_hr(status)


def barrier_state_label(state: BarrierState) -> str:
    if _CURRENT_LANG == "en":
        return BARRIER_STATE_LABELS_EN.get(state, state.value)
    return BARRIER_STATE_LABELS_HR.get(state, state.value)


def direction_label(direction: Direction | str) -> str:
    val = direction.value if isinstance(direction, Direction) else str(direction)
    if val == "ENTRY":
        return t("Ulaz", "Entry")
    return t("Izlaz", "Exit")


def translate_runtime_message(text: str | None) -> str:
    """Prevodi poznate domenske / statusne poruke u engleski kad je aktivan EN način."""
    if not text:
        return ""
    if _CURRENT_LANG != "en":
        return text
    if text in _RUNTIME_EXACT_EN:
        return _RUNTIME_EXACT_EN[text]

    m = _RE_CAM_DEVICE.match(text)
    if m:
        return f"Camera {m.group(1)} ({m.group(2)}) — {m.group(3)}"
    m = _RE_CAM_SIMPLE.match(text)
    if m:
        return f"Camera {m.group(1)} ({m.group(2)})"
    m = _RE_SIM_EXIT.match(text)
    if m:
        return f"Recorded simulated exit for {m.group(1)} (duration: {m.group(2)})."
    m = _RE_SIM_ENTRY.match(text)
    if m:
        return f"Recorded simulated entry for {m.group(1)}."
    m = _RE_SIM_FAULT.match(text)
    if m:
        return f"Simulated barrier fault: {m.group(1)}"
    m = _RE_PROFILE_MISMATCH.match(text)
    if m:
        return (
            f'Read "{m.group(1)}", but it does not match active profile ({m.group(2)}). '
            "Switch profile to General Latin (LATIN_GENERAL) or HR_ALL."
        )
    if text.startswith("Greška izvora: "):
        return f"Source error: {text.removeprefix('Greška izvora: ')}"
    if text.startswith("Greška modela: "):
        return f"Model error: {text.removeprefix('Greška modela: ')}"
    return text


def load_ui_language(state_path: Path) -> str:
    """Učitava spremljeni jezik iz ui_state.json (zadano 'hr' radi kompatibilnosti)."""
    if not state_path.exists():
        return "hr"
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        lang = str(data.get(UI_LANGUAGE_STATE_KEY, "hr")).lower()
        return lang if lang in SUPPORTED_LANGUAGES else "hr"
    except Exception:
        return "hr"


def save_ui_language(state_path: Path, lang: str) -> None:
    """Sprema odabrani jezik u ui_state.json (atomarno, odvojeno od config hasha)."""
    if lang not in SUPPORTED_LANGUAGES:
        return
    state: dict = {}
    if state_path.exists():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state = loaded
        except Exception:
            state = {}
    state[UI_LANGUAGE_STATE_KEY] = lang
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(state_path)
