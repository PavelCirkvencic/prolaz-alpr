"""Jedinični testovi normalizacije, profila i zabrane fuzzy ispravaka (CORE-009..011)."""

from __future__ import annotations

import pytest

from prolaz.domain.normalization import PlateNormalizer, normalize_plate
from prolaz.domain.profiles import HR_DEMO_PROFILE, LATIN_GENERAL_PROFILE, get_profile


# T-01: valjani HR_DEMO primjeri, separatori i NFKC normalizacija
@pytest.mark.parametrize(
    "raw, expected_key",
    [
        ("zg 1234-ab", "ZG1234AB"),
        ("ZG1234AB", "ZG1234AB"),
        ("  st 4821 km  ", "ST4821KM"),
        ("RI-731-MN", "RI731MN"),
        ("os\t8402\ttk", "OS8402TK"),
        ("pu 619 a", "PU619A"),
        # Full-width ASCII znakovi normaliziraju se kroz NFKC u obični ASCII
        ("ＺＧ １２３４ ＡＢ", "ZG1234AB"),
    ],
)
def test_t01_valid_hr_demo_normalization(raw: str, expected_key: str) -> None:
    res = normalize_plate(raw, profile="HR_DEMO")
    assert res.valid is True
    assert res.normalized_key == expected_key
    assert res.raw_text == raw
    assert res.reason == "OK"
    assert res.namespace == "HR_DEMO"


# T-02: nepodržani znakovi, dijakritici i nepodržani prefiksi ne gube znakove i ne prolaze
@pytest.mark.parametrize(
    "raw, expected_reason",
    [
        (None, "EMPTY_INPUT"),
        ("", "EMPTY_AFTER_STRIP"),
        ("   ---  ", "EMPTY_AFTER_STRIP"),
        ("ZG12?4AB", "UNSUPPORTED_CHARACTER"),
        ("ZG_1234_AB", "UNSUPPORTED_CHARACTER"),  # padding se skida samo u OCR adapteru!
        ("ČK123AB", "UNSUPPORTED_CHARACTER"),     # ne smije postati CK123AB
        ("ŠI456CD", "UNSUPPORTED_CHARACTER"),
        ("ŽU789EF", "UNSUPPORTED_CHARACTER"),
        ("ZG1234AB" * 5, "INPUT_TOO_LONG"),
        ("CD1234AB", "INVALID_PROFILE_SYNTAX"),   # diplomatske nisu u HR_DEMO
        ("ZD1234AB", "INVALID_PROFILE_SYNTAX"),   # prefiks nije u deklariranom HR_DEMO podskupu
        ("ZG12A", "TOO_SHORT"),                   # ispod minimalne duljine (6)
        ("ZG12AB", "INVALID_PROFILE_SYNTAX"),     # premalo znamenki (2 umjesto 3-4)
        ("ZG12345AB", "TOO_LONG"),                # previše znamenki
        ("ZG1234ABC", "TOO_LONG"),                # previše slova
        ("ZG1234", "INVALID_PROFILE_SYNTAX"),     # nedostaju završna slova
    ],
)
def test_t02_invalid_hr_demo_rejected_strictly(raw: str | None, expected_reason: str) -> None:
    res = normalize_plate(raw, profile="HR_DEMO")
    assert res.valid is False
    assert res.normalized_key is None
    assert res.reason == expected_reason


# T-03: zabrana globalnih fuzzy zamjena (O/0, I/1, B/8, S/5) — različiti nizovi ostaju različiti ključevi
def test_t03_no_fuzzy_confusable_substitution() -> None:
    normalizer = PlateNormalizer()
    pairs = [
        ("ABC0123", "ABCO123"),
        ("ABC1234", "ABCI234"),
        ("AB81234", "ABB1234"),
        ("AB51234", "ABS1234"),
    ]
    for a, b in pairs:
        ra = normalizer.normalize(a, profile="LATIN_GENERAL")
        rb = normalizer.normalize(b, profile="LATIN_GENERAL")
        assert ra.valid and rb.valid
        assert ra.normalized_key != rb.normalized_key

    # U HR_DEMO slovo 'O' umjesto znamenke '0' na poziciji znamenke mora biti odbačeno, ne popravljeno
    bad_zero = normalizer.normalize("ZG1O34AB", profile="HR_DEMO")
    assert bad_zero.valid is False
    assert bad_zero.normalized_key is None


def test_latin_general_profile_distinct_namespace_and_limits() -> None:
    assert HR_DEMO_PROFILE.namespace == "HR_DEMO"
    assert LATIN_GENERAL_PROFILE.namespace == "LATIN_GENERAL"
    assert HR_DEMO_PROFILE.namespace != LATIN_GENERAL_PROFILE.namespace

    # Europa (EU + Balkan), SAD, Kanada, RodoSol i kratke latinične tablice prolaze LATIN_GENERAL
    for raw, expected in [
        ("abc-1234", "ABC1234"),       # Brazil / US / CA
        ("ABC1D23", "ABC1D23"),        # Mercosur
        ("BJ·1576-AH", "BJ1576AH"),    # Hrvatska sa srednjom točkom
        ("ČK 181-Z", "CK181Z"),        # Hrvatska dijakritika Č
        ("VŽ 431-SR", "VZ431SR"),      # Hrvatska dijakritika Ž
        ("ŠI 123-AB", "SI123AB"),      # Hrvatska dijakritika Š
        ("PŽ 456-CD", "PZ456CD"),      # Hrvatska dijakritika Ž
        ("KŽ 789-EF", "KZ789EF"),      # Hrvatska dijakritika Ž
        ("ŽU 321-GH", "ZU321GH"),      # Hrvatska dijakritika Ž
        ("Đ123AB", "D123AB"),          # Hrvatski/balkanski Đ
        ("MÜ-AB 123", "MUAB123"),      # Njemačka Ü
        ("KÖ-999", "KO999"),           # Njemačka Ö
        ("ŁÓ 12345", "LO12345"),       # Poljska Ł/Ó
        ("7ABC123", "7ABC123"),        # SAD (Kalifornija)
        ("ABCD 123", "ABCD123"),       # Kanada (Ontario)
        ("A1", "A1"),                  # Kratka personalizirana tablica
    ]:
        res = normalize_plate(raw, profile="LATIN_GENERAL")
        assert res.valid is True, f"Očekivano valjano za {raw}: {res}"
        assert res.normalized_key == expected

    # Oznaka diacritics_folded mora biti True za dijakritike i False za čisti ASCII
    assert normalize_plate("ČK 181-Z", profile="LATIN_GENERAL").diacritics_folded is True
    assert normalize_plate("ZG 1234-AB", profile="LATIN_GENERAL").diacritics_folded is False

    # HR_ALL prihvaća sva 34 hrvatska područja uključujući dijakritike
    for raw_hr, exp_hr in [
        ("ČK 181-Z", "CK181Z"),
        ("VŽ 431-SR", "VZ431SR"),
        ("ŠI 123-AB", "SI123AB"),
        ("PŽ 456-CD", "PZ456CD"),
        ("KŽ 789-EF", "KZ789EF"),
        ("ŽU 321-GH", "ZU321GH"),
    ]:
        res_hr = normalize_plate(raw_hr, profile="HR_ALL")
        assert res_hr.valid is True and res_hr.normalized_key == exp_hr and res_hr.diacritics_folded is True

    # Preko 10 znakova i 1 znak odbijeni
    assert normalize_plate("ABCDEFGHIJK", profile="LATIN_GENERAL").valid is False
    assert normalize_plate("A", profile="LATIN_GENERAL").valid is False

    # Nelatinična pisma (ćirilica, grčko, arapsko, kinesko, japansko, korejsko) i simboli STROGO odbijeni
    for non_latin in ("АБ123ВГ", "ΑΒΓ1234", "١٢٣٤", "京A12345", "品川300", "서울12가", "ZG12?4AB"):
        bad = normalize_plate(non_latin, profile="LATIN_GENERAL")
        assert bad.valid is False and bad.reason == "UNSUPPORTED_CHARACTER", f"Mora odbiti {non_latin}: {bad}"

    with pytest.raises(ValueError, match="Nepoznat profil"):
        get_profile("NEPOSTOJI")
