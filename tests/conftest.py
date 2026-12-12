"""Zajednički pytest fixturei izolirani od korisničkog podatkovnog direktorija."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture()
def temp_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Osigurava privremeni podatkovni direktorij da testovi nikad ne diraju demo/korisničku bazu."""
    data_dir = tmp_path / "prolaz data dir"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PROLAZ_DATA_DIR", str(data_dir))
    return data_dir
