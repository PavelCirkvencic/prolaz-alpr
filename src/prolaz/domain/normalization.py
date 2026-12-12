"""Deterministička normalizacija i validacija registarskih oznaka (SDD §10.5).

Pravila:
- Nikada ne provodi fuzzy zamjene (O<->0, I<->1, B<->8, S<->5).
- Nikada ne briše nepoznate znakove poput '?' ili '_'; padding se uklanja isključivo u OCR adapteru.
- Profili koji eksplicitno uključuju `fold_latin_diacritics=True` (LATIN_GENERAL, HR_ALL)
  deterministički i transparentno mapiraju isključivo latinične znakove s dijakriticima
  (npr. Č/Ć->C, Š->S, Ž->Z, Đ->D, Ä->A, Ö->O, Ü->U, Ł->L, Ø->O) na ASCII OCR abecedu modela,
  dok nelatinična pisma (ćirilica, grčko, arapsko, CJK) uvijek odbijaju.
- Strogi profil `HR_DEMO` ne skida dijakritike (`fold_latin_diacritics=False`).
- Vraća nepromjenjivi `NormalizationResult` sa sirovim tekstom, ključem (samo kad je valjan),
  statusom valjanosti, oznakom jesu li dijakritici mapirani i stabilnim kodom razloga odbijanja.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from prolaz.domain.profiles import PlateProfile, get_profile

# Latinična slova čije se dijakritičke crte ne rastavljaju Unicode NFD dekompozicijom
_NON_DECOMPOSING_LATIN_MAP: dict[str, str] = {
    "Đ": "D",  # hrvatski / južnoslavenski Đ
    "Ð": "D",  # islandski ETH
    "Ł": "L",  # poljski Ł
    "Ø": "O",  # skandinavski Ø
    "Ħ": "H",  # malteški Ħ
    "Ŧ": "T",  # sami Ŧ
}


def _fold_single_latin_char(ch: str) -> tuple[str, bool]:
    """Mapira isključivo latinično slovo s dijakritikom u odgovarajuće ASCII A-Z slovo.

    Nelatinična pisma (ćirilica, grčko, arapsko, CJK) i simboli vraćaju se nepromijenjeni
    kako bi ih provjera abecede strogo odbila kao UNSUPPORTED_CHARACTER.
    """
    if "A" <= ch <= "Z" or "0" <= ch <= "9":
        return ch, False
    if ch in _NON_DECOMPOSING_LATIN_MAP:
        return _NON_DECOMPOSING_LATIN_MAP[ch], True
    name = unicodedata.name(ch, "")
    if not name.startswith("LATIN "):
        return ch, False
    decomposed = unicodedata.normalize("NFD", ch)
    base_chars = [c for c in decomposed if unicodedata.category(c) != "Mn"]
    if len(base_chars) == 1 and "A" <= base_chars[0] <= "Z":
        return base_chars[0], True
    return ch, False


@dataclass(frozen=True)
class NormalizationResult:
    raw_text: str | None
    normalized_key: str | None
    valid: bool
    reason: str
    profile: str
    namespace: str
    diacritics_folded: bool = False


def _resolve_profile(profile: str | PlateProfile) -> PlateProfile:
    return profile if isinstance(profile, PlateProfile) else get_profile(profile)


def normalize_plate(
    raw: str | None,
    profile: str | PlateProfile = "HR_DEMO",
) -> NormalizationResult:
    """Deterministički normalizira i validira tekst oznake za zadani profil."""
    prof = _resolve_profile(profile)

    if raw is None:
        return NormalizationResult(
            raw_text=None,
            normalized_key=None,
            valid=False,
            reason="EMPTY_INPUT",
            profile=prof.name,
            namespace=prof.namespace,
        )

    if not isinstance(raw, str):
        return NormalizationResult(
            raw_text=str(raw),
            normalized_key=None,
            valid=False,
            reason="INVALID_TYPE",
            profile=prof.name,
            namespace=prof.namespace,
        )

    if len(raw) > prof.max_raw_length:
        return NormalizationResult(
            raw_text=raw,
            normalized_key=None,
            valid=False,
            reason="INPUT_TOO_LONG",
            profile=prof.name,
            namespace=prof.namespace,
        )

    # 1. Unicode NFKC + uppercase
    nfkc = unicodedata.normalize("NFKC", raw).upper()

    # 2. Ukloni samo dopuštene separatore profila; nepoznati znakovi ostaju netaknuti
    stripped_chars = [ch for ch in nfkc if ch not in prof.allowed_separators]
    diacritics_folded = False
    if prof.fold_latin_diacritics:
        folded_chars: list[str] = []
        for ch in stripped_chars:
            mapped, was_folded = _fold_single_latin_char(ch)
            folded_chars.append(mapped)
            if was_folded:
                diacritics_folded = True
        candidate = "".join(folded_chars)
    else:
        candidate = "".join(stripped_chars)

    if not candidate:
        return NormalizationResult(
            raw_text=raw,
            normalized_key=None,
            valid=False,
            reason="EMPTY_AFTER_STRIP",
            profile=prof.name,
            namespace=prof.namespace,
        )

    # 3. Provjeri pripadnost podržanoj abecedi profila (bez brisanja nepoznatih znakova)
    unsupported = [ch for ch in candidate if ch not in prof.allowed_alphabet]
    if unsupported:
        return NormalizationResult(
            raw_text=raw,
            normalized_key=None,
            valid=False,
            reason="UNSUPPORTED_CHARACTER",
            profile=prof.name,
            namespace=prof.namespace,
        )

    # 4. Provjeri duljinu
    if len(candidate) < prof.min_length:
        return NormalizationResult(
            raw_text=raw,
            normalized_key=None,
            valid=False,
            reason="TOO_SHORT",
            profile=prof.name,
            namespace=prof.namespace,
        )
    if len(candidate) > prof.max_length:
        return NormalizationResult(
            raw_text=raw,
            normalized_key=None,
            valid=False,
            reason="TOO_LONG",
            profile=prof.name,
            namespace=prof.namespace,
        )

    # 5. Provjeri sintaksu profila (npr. HR_DEMO prefiks + znamenke + slova)
    if not prof.matches_syntax(candidate):
        return NormalizationResult(
            raw_text=raw,
            normalized_key=None,
            valid=False,
            reason="INVALID_PROFILE_SYNTAX",
            profile=prof.name,
            namespace=prof.namespace,
        )

    return NormalizationResult(
        raw_text=raw,
        normalized_key=candidate,
        valid=True,
        reason="OK",
        profile=prof.name,
        namespace=prof.namespace,
        diacritics_folded=diacritics_folded,
    )


class PlateNormalizer:
    """Servisni omotač prema ugovoru iz SDD §15.2."""

    def normalize(
        self,
        raw: str | None,
        profile: str | PlateProfile = "HR_DEMO",
    ) -> NormalizationResult:
        return normalize_plate(raw, profile=profile)
