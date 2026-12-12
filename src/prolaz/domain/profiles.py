"""Profili formata i imenski prostori (namespace) registarskih oznaka.

SDD §10.4:
- HR_DEMO: deklarirani demonstracijski podskup hrvatskih tablica (ZG/ST/RI/OS/PU + 3 ili 4 znamenke + 1 ili 2 A-Z slova).
  Ne proglašava podržanima dijakritičke (ČK, ŠI, ŽU), diplomatske, povijesne, personalizirane ni višeredne tablice.
- LATIN_GENERAL: opći latinični profil (ASCII A-Z/0-9, duljina 3..10) bez HR prefiksa, namijenjen RodoSol i sličnim skupovima.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ASCII_ALNUM = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
HR_DEMO_PREFIXES = ("ZG", "ST", "RI", "OS", "PU")
HR_ALL_ASCII_PREFIXES = (
    "BJ", "BM", "CK", "DA", "DE", "DJ", "DU", "GS", "IM", "KA", "KC",
    "KR", "KT", "KZ", "MA", "NA", "NG", "OG", "OS", "PU", "PZ", "RI",
    "SB", "SI", "SK", "SL", "ST", "VK", "VT", "VU", "VZ", "ZD", "ZG", "ZU",
)


@dataclass(frozen=True)
class PlateProfile:
    """Specifikacija profila normalizacije i imenskog prostora dopuštenja."""

    name: str
    namespace: str
    description_hr: str
    allowed_alphabet: frozenset[str]
    allowed_separators: frozenset[str]
    min_length: int
    max_length: int
    pattern: re.Pattern[str]
    max_raw_length: int = 32
    fold_latin_diacritics: bool = False

    def matches_syntax(self, key: str) -> bool:
        return self.min_length <= len(key) <= self.max_length and bool(self.pattern.fullmatch(key))


HR_DEMO_PROFILE = PlateProfile(
    name="HR_DEMO",
    namespace="HR_DEMO",
    description_hr=(
        "Deklarirani demonstracijski podskup: prefiksi ZG/ST/RI/OS/PU + 3 ili 4 znamenke + "
        "1 ili 2 ASCII A-Z slova. Dijakritičke, diplomatske, personalizirane i višeredne tablice "
        "nisu podržane ovim profilom."
    ),
    allowed_alphabet=ASCII_ALNUM,
    allowed_separators=frozenset({" ", "-", "\t"}),
    min_length=6,  # npr. ZG123A (2 + 3 + 1)
    max_length=8,  # npr. ZG1234AB (2 + 4 + 2)
    pattern=re.compile(r"^(ZG|ST|RI|OS|PU)[0-9]{3,4}[A-Z]{1,2}$"),
)

HR_ALL_PROFILE = PlateProfile(
    name="HR_ALL",
    namespace="HR_ALL",
    description_hr=(
        "Konfigurirani hrvatski prefiksi (uključujući ASCII preslikavanja ČK, KŽ, PŽ, ŠI, VŽ, ŽU). "
        "Dijakritici se pri unosu mapiraju na ASCII ključ; OCR ne ispisuje dijakritike. "
        "Ovaj profil nije jamstvo prepoznavanja svih stvarnih i posebnih tablica."
    ),
    allowed_alphabet=ASCII_ALNUM,
    allowed_separators=frozenset({" ", "-", "\t", "·"}),
    min_length=6,
    max_length=8,
    pattern=re.compile(
        r"^(BJ|BM|CK|DA|DE|DJ|DU|GS|IM|KA|KC|KR|KT|KZ|MA|NA|NG|OG|OS|PU|PZ|RI|SB|SI|SK|SL|ST|VK|VT|VU|VZ|ZD|ZG|ZU)[0-9]{3,4}[A-Z]{1,2}$"
    ),
    fold_latin_diacritics=True,
)

LATIN_GENERAL_PROFILE = PlateProfile(
    name="LATIN_GENERAL",
    namespace="LATIN_GENERAL",
    description_hr=(
        "Opći profil ASCII slova i znamenki (2–10 znakova). Latinični dijakritici u ručnom unosu "
        "preslikavaju se na ASCII ključ; model ih ne može izravno ispisati. Prihvaćen format nije "
        "dokaz kvalitete za državu ili tablicu. Nelatinična pisma ostaju odbijena."
    ),
    allowed_alphabet=ASCII_ALNUM,
    allowed_separators=frozenset({" ", "-", "\t", "·"}),
    min_length=2,
    max_length=10,
    pattern=re.compile(r"^[A-Z0-9]{2,10}$"),
    fold_latin_diacritics=True,
)

PROFILES: dict[str, PlateProfile] = {
    HR_DEMO_PROFILE.name: HR_DEMO_PROFILE,
    HR_ALL_PROFILE.name: HR_ALL_PROFILE,
    LATIN_GENERAL_PROFILE.name: LATIN_GENERAL_PROFILE,
}


def get_profile(name: str) -> PlateProfile:
    """Dohvaća profil po stabilnom nazivu ili baca ValueError za nepoznat profil."""
    try:
        return PROFILES[name]
    except KeyError as exc:
        raise ValueError(
            f"Nepoznat profil oznake '{name}'. Podržani profili: {', '.join(sorted(PROFILES))}."
        ) from exc
