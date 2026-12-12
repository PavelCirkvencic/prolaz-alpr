"""Jedinični testovi učitavanja, spajanja i stroge validacije konfiguracije (CORE-001..003)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from prolaz.config import ConfigError, load_config, validate_config
from prolaz.paths import resource_path


def test_defaults_toml_valid_and_safe_defaults() -> None:
    cfg = load_config(resource_path("config/defaults.toml"))
    assert cfg.consensus.minimum_votes == 5
    assert cfg.consensus.max_samples == 8
    assert cfg.consensus.minimum_agreement == pytest.approx(0.75)
    assert cfg.consensus.window_ms == 2000
    assert cfg.consensus.minimum_span_ms == 400
    assert cfg.vision.max_observation_age_ms == 500
    assert cfg.access.automatic_open_for_file_sources is False
    assert cfg.storage.save_full_video is False
    assert cfg.presenter.enabled is False


def test_missing_optional_override_does_not_fail(tmp_path: Path) -> None:
    missing = tmp_path / "nepostoji.toml"
    cfg = load_config(resource_path("config/defaults.toml"), overrides_path=missing)
    assert cfg.vision.provider == "CPUExecutionProvider"


def test_override_merges_only_specified_keys(tmp_path: Path) -> None:
    ov = tmp_path / "override.toml"
    ov.write_text(
        '[camera]\nmirror_preview = true\n[consensus]\nminimum_votes = 6\n',
        encoding="utf-8",
    )
    cfg = load_config(resource_path("config/defaults.toml"), overrides_path=ov)
    assert cfg.camera.mirror_preview is True
    assert cfg.camera.requested_width == 1280
    assert cfg.consensus.minimum_votes == 6
    assert cfg.consensus.max_samples == 8


def test_unknown_key_and_malformed_toml_give_croatian_error(tmp_path: Path) -> None:
    bad_key = tmp_path / "bad_key.toml"
    bad_key.write_text("[vision]\nnepoznati_kljuc = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Nepoznata postavka"):
        load_config(resource_path("config/defaults.toml"), overrides_path=bad_key)

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("[vision\nprofile = 'balanced'", encoding="utf-8")
    with pytest.raises(ConfigError, match="Neispravan TOML"):
        load_config(resource_path("config/defaults.toml"), overrides_path=bad_toml)


@pytest.mark.parametrize(
    "mutator, expected_msg",
    [
        (lambda c: replace(c, consensus=replace(c.consensus, minimum_votes=9, max_samples=8)), "minimum_votes"),
        (lambda c: replace(c, consensus=replace(c.consensus, minimum_agreement=1.5)), "minimum_agreement"),
        (lambda c: replace(c, consensus=replace(c.consensus, minimum_agreement=0.0)), "minimum_agreement"),
        (lambda c: replace(c, consensus=replace(c.consensus, cooldown_ms=-1)), "negativna"),
        (lambda c: replace(c, consensus=replace(c.consensus, minimum_span_ms=3000, window_ms=2000)), "minimum_span_ms"),
        (lambda c: replace(c, barrier=replace(c.barrier, opening_ms=-10)), "negativna"),
        (lambda c: replace(c, barrier=replace(c.barrier, passage_timeout_ms=0)), "pozitivna"),
        (lambda c: replace(c, camera=replace(c.camera, requested_width=0)), "pozitivne"),
        (lambda c: replace(c, camera=replace(c.camera, requested_height=-720)), "pozitivne"),
        (lambda c: replace(c, vision=replace(c.vision, provider="CUDAExecutionProvider")), "Nepodržan vision.provider"),
        (lambda c: replace(c, vision=replace(c.vision, profile="ultra_vlm")), "Nepoznat vision.profile"),
        (lambda c: replace(c, vision=replace(c.vision, max_observation_age_ms=0)), "pozitivna"),
        (lambda c: replace(c, access=replace(c.access, profile="NON_EXISTENT")), "Nepoznat access.profile"),
    ],
)
def test_invalid_config_rejected_without_silent_clamping(mutator, expected_msg: str) -> None:
    base = load_config(resource_path("config/defaults.toml"))
    mutated = mutator(base)
    with pytest.raises(ConfigError, match=expected_msg):
        validate_config(mutated)
