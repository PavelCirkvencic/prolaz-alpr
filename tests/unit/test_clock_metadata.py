"""Jedinični testovi sata, konfiguracijskog hasha, modela, putanja i logiranja (CORE-004..008, 012..014)."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from prolaz.config import load_config
from prolaz.domain.clock import FakeClock, SystemClock, format_local_zagreb, format_utc_iso
from prolaz.domain.models import (
    AccessStatus,
    BarrierState,
    Direction,
    FramePacket,
    PlateObservation,
    status_label_hr,
)
from prolaz.logging_setup import configure_logging, get_component_logger
from prolaz.paths import resource_path, writable_data_dir, writable_log_dir
from prolaz.run_metadata import compute_config_hash, create_run_metadata


def test_fake_clock_utc_jump_does_not_affect_monotonic() -> None:
    clock = FakeClock(utc_ms=1_796_115_600_000, monotonic_ns=10_000_000_000)
    m0 = clock.monotonic_ns()
    u0 = clock.utc_ms()

    # Simuliraj skok sistemskog UTC sata unatrag za 1 sat (npr. NTP korekcija)
    clock.jump_utc_ms(-3_600_000)
    assert clock.utc_ms() == u0 - 3_600_000
    assert clock.monotonic_ns() == m0

    # Normalno napredovanje pomiče oba za 250 ms
    clock.advance_ms(250)
    assert clock.monotonic_ns() == m0 + 250_000_000
    assert clock.utc_ms() == u0 - 3_600_000 + 250

    # SystemClock daje integer ms i monotonic_ns
    sys_clock = SystemClock()
    assert isinstance(sys_clock.utc_ms(), int)
    assert isinstance(sys_clock.monotonic_ns(), int)
    assert format_utc_iso(1_796_115_600_000).endswith("Z")
    assert "CET" in format_local_zagreb(1_796_115_600_000) or "CEST" in format_local_zagreb(1_796_115_600_000)


def test_config_hash_deterministic_and_sensitive_to_changes() -> None:
    cfg1 = load_config(resource_path("config/defaults.toml"))
    cfg2 = load_config(resource_path("config/defaults.toml"))
    assert compute_config_hash(cfg1) == compute_config_hash(cfg2)

    # Neovisnost o redoslijedu ključeva u dictu
    h_a = compute_config_hash({"b": 2, "a": {"y": 1, "x": 0}})
    h_b = compute_config_hash({"a": {"x": 0, "y": 1}, "b": 2})
    assert h_a == h_b

    # Promjena bilo koje postavke mijenja hash
    cfg_changed = replace(cfg1, consensus=replace(cfg1.consensus, minimum_votes=6))
    assert compute_config_hash(cfg1) != compute_config_hash(cfg_changed)

    clock = FakeClock(utc_ms=1_796_115_600_000)
    meta = create_run_metadata(cfg1, source_type="unit_test", clock=clock)
    assert meta.started_at_ms == 1_796_115_600_000
    assert meta.config_hash == compute_config_hash(cfg1)
    assert len(meta.run_id) >= 32


def test_frame_packet_identity_and_immutability() -> None:
    raw_img = np.zeros((48, 64, 3), dtype=np.uint8)
    raw_img[0, 0] = [10, 20, 30]
    pkt1 = FramePacket(
        source_id="cam0",
        source_epoch="epoch-1",
        frame_id=1,
        captured_monotonic_ns=100,
        captured_utc_ms=1000,
        image_bgr=raw_img,
    )
    pkt2 = FramePacket(
        source_id="cam0",
        source_epoch="epoch-2",
        frame_id=1,
        captured_monotonic_ns=200,
        captured_utc_ms=2000,
        image_bgr=raw_img,
    )
    # Promjena epohe stvara novi identitet iako je frame_id isti
    assert pkt1.identity != pkt2.identity

    # Mutacija izvornog buffera ne mijenja sliku u paketu
    raw_img[0, 0] = [255, 255, 255]
    assert tuple(pkt1.image_bgr[0, 0]) == (10, 20, 30)
    assert pkt1.image_bgr.flags.writeable is False


def test_plate_observation_json_roundtrip_preserves_none_and_no_numpy_scalars() -> None:
    obs = PlateObservation(
        observation_id="obs-1",
        source_id="cam0",
        source_epoch="ep-1",
        frame_id=np.int64(7),  # type: ignore[arg-type]
        captured_monotonic_ns=np.int64(5000),  # type: ignore[arg-type]
        captured_utc_ms=np.int64(1_796_115_600_000),  # type: ignore[arg-type]
        bbox_xyxy=(np.int32(10), np.int32(20), np.int32(110), np.int32(60)),  # type: ignore[arg-type]
        detection_score=np.float32(0.875),  # type: ignore[arg-type]
        raw_text="ZG1234AB",
        normalized_key="ZG1234AB",
        profile="HR_DEMO",
        ocr_score=None,
        char_scores=None,
        valid_format=True,
        quality_flags=("NO_OCR_SCORE",),
    )
    d = obs.to_dict()
    encoded = json.dumps(d)
    decoded = PlateObservation.from_dict(json.loads(encoded))
    assert decoded == obs
    assert decoded.ocr_score is None
    assert decoded.char_scores is None
    assert decoded.char_min_score is None


def test_status_enums_and_hr_labels_separated() -> None:
    for st in AccessStatus:
        label = status_label_hr(st)
        assert isinstance(label, str) and label
        assert label != st.value
    assert Direction.ENTRY.value == "ENTRY"
    assert Direction.EXIT.value == "EXIT"
    assert BarrierState.CLOSED.value == "CLOSED"


def test_paths_with_spaces_and_cwd_independence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spaced = tmp_path / "mapa s razmacima i čćžšđ"
    spaced.mkdir()
    monkeypatch.chdir(spaced)

    # Read-only resource_path radi neovisno o cwd-u
    defaults = resource_path("config/defaults.toml")
    assert defaults.exists()

    # Writable data dir koristi override s razmacima
    data_d = writable_data_dir(override=spaced / "podaci")
    log_d = writable_log_dir(override=spaced / "logovi")
    assert data_d.exists() and log_d.exists()
    assert ".app" not in str(data_d)


def test_structured_rotating_logging(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs s razmakom"
    _, log_file = configure_logging(run_id="run-test-123", log_dir=log_dir)
    comp_log = get_component_logger("camera")
    comp_log.error("Simulirana greška kamere", extra={"decision_id": "dec-99"})

    # Zatvori handlere kako bi zapis bio na disku
    root_logger = logging.getLogger("prolaz")
    for h in list(root_logger.handlers):
        h.flush()

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["level"] == "ERROR"
    assert entry["component"] == "prolaz.camera"
    assert entry["run_id"] == "run-test-123"
    assert entry["decision_id"] == "dec-99"
    assert entry["time_utc"].endswith("Z")
