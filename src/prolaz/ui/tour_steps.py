"""Konfiguracija koraka i trajnog stanja za uvodni i kontekstne Spotlight vodiče (Product Tour)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TOUR_ID_MAIN = "main"
TOUR_ID_EVENTS = "events"
TOUR_ID_EVALUATION = "evaluation"

TOUR_VERSION_KEY = "tour_completed_v1"
TOUR_EVENTS_VERSION_KEY = "tour_events_completed_v1"
TOUR_EVALUATION_VERSION_KEY = "tour_evaluation_completed_v1"


@dataclass(frozen=True)
class TourStep:
    """Jedan korak Spotlight vodiča odvojen od UI widgeta."""

    step_id: str
    target_tour_id: str
    section_index: int
    title_hr: str
    body_hr: str
    preferred_side: str = "auto"  # auto | right | left | bottom | top
    padding_px: int = 10
    sub_tab_index: int | None = None


DEFAULT_TOUR_STEPS: tuple[TourStep, ...] = (
    TourStep(
        step_id="source_and_direction",
        target_tour_id="live-controls-bar",
        section_index=0,
        title_hr="Izvor slike i smjer",
        body_hr=(
            "Odaberite kameru i kliknite Pokreni kameru, ili učitajte probnu sliku/videozapis. "
            "Desno birate radi li sustav kao ULAZ ili IZLAZ."
        ),
        preferred_side="bottom",
        padding_px=8,
    ),
    TourStep(
        step_id="live_video_roi",
        target_tour_id="live-video-canvas",
        section_index=0,
        title_hr="Kamera i zona prepoznavanja",
        body_hr=(
            "Prikažite registarsku tablicu na mobitelu unutar isprekidanog okvira (30–60 cm). "
            "Detekcija i OCR izvode se 100 % lokalno, bez interneta."
        ),
        preferred_side="right",
        padding_px=8,
    ),
    TourStep(
        step_id="plate_and_status",
        target_tour_id="live-decision-block",
        section_index=0,
        title_hr="Potvrda oznake i odluka",
        body_hr=(
            "Sustav prikuplja više uzastopnih glasova (≥ 5) i provjerava točno podudaranje u bazi. "
            "Nepoznatu oznaku možete jednim klikom dodati u dopuštenja."
        ),
        preferred_side="left",
        padding_px=10,
    ),
    TourStep(
        step_id="simulated_barrier",
        target_tour_id="live-barrier-block",
        section_index=0,
        title_hr="Simulirana rampa i prolazak",
        body_hr=(
            "Odobrena oznaka otvara softverski simuliranu rampu (SIMULACIJA). "
            "Klikom na Simuliraj prolazak evidentira se ulazak ili izlazak i računa trajanje boravka."
        ),
        preferred_side="left",
        padding_px=10,
    ),
    TourStep(
        step_id="permissions_section",
        target_tour_id="nav-permissions",
        section_index=1,
        title_hr="Upravljanje dopuštenjima",
        body_hr=(
            "Ovdje dodajete, uređujete, vremenski ograničavate ili deaktivirate registarske oznake. "
            "Deaktivacija čuva kompletnu povijest ranijih prolazaka."
        ),
        preferred_side="right",
        padding_px=8,
    ),
    TourStep(
        step_id="events_eval_and_replay",
        target_tour_id="topbar-tour-button",
        section_index=2,
        title_hr="Prolasci, evaluacija i pomoć",
        body_hr=(
            "U lijevom izborniku pratite Prolaske/boravke (CSV/JSON izvoz), offline Evaluaciju i Postavke. "
            "Ovaj vodič uvijek možete ponovno pokrenuti klikom na ? Vodič."
        ),
        preferred_side="bottom",
        padding_px=8,
    ),
)

EVENTS_TOUR_STEPS: tuple[TourStep, ...] = (
    TourStep(
        step_id="events_vs_visits_tabs",
        target_tour_id="events-tabs-bar",
        section_index=2,
        sub_tab_index=0,
        title_hr="Događaji naspram Boravaka",
        body_hr=(
            "Kartica „Događaji (odluke)” bilježi svaku odluku sustava (odobreno, nepoznato, blokirano), "
            "dok kartica „Boravci (nakon prolaska)” prati samo stvarno potvrđene ulaske, izlaske i trajanje boravka."
        ),
        preferred_side="bottom",
        padding_px=8,
    ),
    TourStep(
        step_id="events_filter_and_export",
        target_tour_id="events-filters-export",
        section_index=2,
        sub_tab_index=0,
        title_hr="Filtriranje i izvoz dnevnika",
        body_hr=(
            "Pretražujte zapise po oznaci, razdoblju, smjeru (Ulaz/Izlaz) ili ishodu. "
            "Gumbima „Izvezi CSV…” i „Izvezi JSON…” spremate upravo filtrirane podatke za izvještaj ili obranu."
        ),
        preferred_side="bottom",
        padding_px=8,
    ),
    TourStep(
        step_id="events_audit_details",
        target_tour_id="events-detail-card",
        section_index=2,
        sub_tab_index=0,
        title_hr="Revizijski detalji odluke",
        body_hr=(
            "Klikom na bilo koji redak u tablici ovdje dobivate potpuni trag: ID odluke, fizičku epizodu, "
            "reviziju dopuštenja u trenutku odluke i status naredbe simulirane rampe."
        ),
        preferred_side="top",
        padding_px=8,
    ),
    TourStep(
        step_id="visits_tracking_and_close",
        target_tour_id="visits-controls-bar",
        section_index=2,
        sub_tab_index=1,
        title_hr="Evidencija boravaka i ručno zatvaranje",
        body_hr=(
            "Ovdje vidite vozila koja su trenutačno unutra (Otvoreni) i završene posjete s trajanjem. "
            "Ako vozilo nije potvrdilo izlazak, odaberite redak i kliknite „Ručno zatvori boravak…”."
        ),
        preferred_side="bottom",
        padding_px=8,
    ),
)

EVALUATION_TOUR_STEPS: tuple[TourStep, ...] = (
    TourStep(
        step_id="eval_manifest_setup",
        target_tour_id="eval-manifest-block",
        section_index=3,
        title_hr="Skup podataka i provjera manifesta",
        body_hr=(
            "Odaberite JSONL manifest i mapu slika, pa kliknite „Provjeri manifest”. "
            "Sustav prije pokretanja provjerava ispravnost putanja, anotacija, porijekla i licenci."
        ),
        preferred_side="bottom",
        padding_px=8,
    ),
    TourStep(
        step_id="eval_mode_and_run",
        target_tour_id="eval-run-controls",
        section_index=3,
        title_hr="Režim evaluacije i pozadinska obrada",
        body_hr=(
            "„Cijeli kadar (image_e2e)” mjeri cijeli sustav (detekcija + OCR), a „OCR-oracle” izolira samo OCR nad GT izrezom. "
            "Pokretanje radi u pozadini bez zamrzavanja sučelja i može se sigurno prekinuti."
        ),
        preferred_side="bottom",
        padding_px=8,
    ),
    TourStep(
        step_id="eval_metrics_and_saved",
        target_tour_id="eval-metrics-block",
        section_index=3,
        title_hr="Sažetak metrika i spremljeni pokusi",
        body_hr=(
            "Prikazuje E2E točnost, preciznost i odziv detekcije, mikro CER, pokrivenost te p50/p95 latenciju. "
            "Gumbom „Otvori spremljeni pokus…” gore desno možete učitati ranije rezultate bez ponovnog pokretanja modela."
        ),
        preferred_side="bottom",
        padding_px=8,
    ),
    TourStep(
        step_id="eval_sample_inspector",
        target_tour_id="eval-inspect-split",
        section_index=3,
        title_hr="Vizualna inspekcija uzoraka i pogrešaka",
        body_hr=(
            "Klikom na bilo koji redak u tablici s desne se strane otvara izvorna slika sa stvarnim GT okvirom (zeleno) "
            "i predikcijom modela (crveno), što olakšava analizu uzroka pogrešaka."
        ),
        preferred_side="top",
        padding_px=8,
    ),
)

TOUR_REGISTRY: dict[str, tuple[str, tuple[TourStep, ...]]] = {
    TOUR_ID_MAIN: (TOUR_VERSION_KEY, DEFAULT_TOUR_STEPS),
    TOUR_ID_EVENTS: (TOUR_EVENTS_VERSION_KEY, EVENTS_TOUR_STEPS),
    TOUR_ID_EVALUATION: (TOUR_EVALUATION_VERSION_KEY, EVALUATION_TOUR_STEPS),
}

SECTION_CONTEXTUAL_TOURS: dict[int, str] = {
    2: TOUR_ID_EVENTS,
    3: TOUR_ID_EVALUATION,
}


def get_tour_steps(tour_id: str) -> tuple[TourStep, ...]:
    if tour_id not in TOUR_REGISTRY:
        raise ValueError(f"Nepoznat tour_id: '{tour_id}'.")
    return TOUR_REGISTRY[tour_id][1]


def get_tour_state_key(tour_id: str) -> str:
    if tour_id not in TOUR_REGISTRY:
        raise ValueError(f"Nepoznat tour_id: '{tour_id}'.")
    return TOUR_REGISTRY[tour_id][0]


def load_ui_state(state_path: Path) -> dict[str, Any]:
    """Učitava korisničko UI stanje (npr. dovršetak vodiča) bez utjecaja na config hash."""
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def is_tour_completed(state_path: Path, tour_id: str = TOUR_ID_MAIN) -> bool:
    key = get_tour_state_key(tour_id)
    return bool(load_ui_state(state_path).get(key, False))


def mark_tour_completed(
    state_path: Path,
    completed: bool = True,
    tour_id: str = TOUR_ID_MAIN,
) -> None:
    key = get_tour_state_key(tour_id)
    state = load_ui_state(state_path)
    state[key] = bool(completed)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(state_path)
