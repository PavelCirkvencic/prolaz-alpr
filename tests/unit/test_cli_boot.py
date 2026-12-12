"""Početni jedinični testovi CLI-a i dijagnostike bez kamere i mreže."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from prolaz import __version__
from prolaz.diagnostics import collect_diagnostics


def test_diagnostics_json_serializable_without_camera(temp_data_dir: Path) -> None:
    report = collect_diagnostics(data_dir=temp_data_dir)
    serialized = json.dumps(report, ensure_ascii=False)
    parsed = json.loads(serialized)

    assert parsed["app"]["version"] == __version__
    assert parsed["camera_checked"] is False
    assert parsed["model_download_triggered"] is False
    assert parsed["opencv_distribution_conflict"] is False
    assert parsed["data_dir_check"]["writable"] is True
    assert "CPUExecutionProvider" in parsed["onnxruntime"]["available_providers"]


def test_cli_doctor_and_help_without_gui(temp_data_dir: Path) -> None:
    help_res = subprocess.run(
        [sys.executable, "-m", "prolaz", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_res.returncode == 0
    assert "doctor" in help_res.stdout

    doc_res = subprocess.run(
        [sys.executable, "-m", "prolaz", "doctor", "--json", "--data-dir", str(temp_data_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert doc_res.returncode == 0, doc_res.stderr
    payload = json.loads(doc_res.stdout)
    assert payload["camera_checked"] is False
    assert payload["imports"]["PySide6"]["importable"] is True
    assert payload["imports"]["cv2"]["importable"] is True
    assert payload["imports"]["fast_alpr"]["importable"] is True
    assert payload["imports"]["onnxruntime"]["importable"] is True
