"""Integracijski offline smoke-test stvarnog ALPR enginea bez mrežnog pristupa (MODEL-016)."""

from __future__ import annotations

import datetime
import json
import socket

import cv2
import pytest

from prolaz.domain.models import FramePacket
from prolaz.paths import resource_path
from prolaz.vision.fastalpr_adapter import LocalFastAlprEngine


def test_offline_local_fastalpr_engine_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blokira sav mrežni socket promet i pokreće stvarne lokalne ONNX modele nad fixtureom."""
    fixture_path = resource_path("tests/fixtures/engine/plate_zg1234ab.png")
    assert fixture_path.exists(), f"Nedostaje fixture: {fixture_path}"
    img_bgr = cv2.imread(str(fixture_path), cv2.IMREAD_COLOR)
    assert img_bgr is not None and img_bgr.shape[2] == 3

    # Stroga blokada mrežnog pristupa u testnom procesu
    def _blocked_network(*args, **kwargs):
        raise RuntimeError("Mrežni pristup je blokiran u offline smoke-testu!")

    monkeypatch.setattr(socket, "create_connection", _blocked_network)
    monkeypatch.setattr(socket.socket, "connect", _blocked_network)

    engine = LocalFastAlprEngine(
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="cct-s-v2-global-model",
        provider="CPUExecutionProvider",
        detection_threshold=0.25,
    )
    warmup_info = engine.warmup()
    meta = engine.metadata()

    assert meta.is_test_double is False
    assert meta.offline_only is True
    assert "CPUExecutionProvider" in meta.detector_actual_providers
    assert "CPUExecutionProvider" in meta.ocr_actual_providers

    frame = FramePacket(
        source_id="fixture_engine",
        source_epoch="smoke-1",
        frame_id=1,
        captured_monotonic_ns=1_000_000,
        captured_utc_ms=1_796_115_600_000,
        image_bgr=img_bgr,
        source_kind="image",
    )
    res_full = engine.predict(frame, profile="HR_DEMO")
    # Provjeri i ROI mapiranje natrag na koordinate originalnog kadra
    roi = (80, 100, 560, 300)
    res_roi = engine.predict(frame, roi_xyxy=roi, profile="HR_DEMO")

    evidence = {
        "recorded_at": datetime.datetime.now(datetime.UTC).astimezone().isoformat(),
        "network_blocked_in_process": True,
        "fixture_path": "tests/fixtures/engine/plate_zg1234ab.png",
        "fixture_note": "Sintetski generirani fixture za offline smoke-test (nije stvarna prometna fotografija).",
        "warmup": warmup_info,
        "metadata": {
            "engine_kind": meta.engine_kind,
            "detector_model": meta.detector_model,
            "ocr_model": meta.ocr_model,
            "requested_provider": meta.requested_provider,
            "detector_actual_providers": list(meta.detector_actual_providers),
            "ocr_actual_providers": list(meta.ocr_actual_providers),
            "detector_sha256": meta.detector_sha256,
            "ocr_sha256": meta.ocr_sha256,
            "ocr_config_sha256": meta.ocr_config_sha256,
        },
        "full_frame_result": {
            "detect_ms": round(res_full.detect_ms, 3),
            "ocr_ms": round(res_full.ocr_ms, 3),
            "total_ms": round(res_full.total_ms, 3),
            "observations": [o.to_dict() for o in res_full.observations],
        },
        "roi_result": {
            "roi_xyxy": list(roi),
            "detect_ms": round(res_roi.detect_ms, 3),
            "ocr_ms": round(res_roi.ocr_ms, 3),
            "total_ms": round(res_roi.total_ms, 3),
            "observations": [o.to_dict() for o in res_roi.observations],
        },
    }
    out_path = resource_path("reports/checks/engine_smoke.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Stvarna provjera ishoda: barem 1 detekcija i ispravno pročitana oznaka ZG1234AB
    assert len(res_full.observations) >= 1, f"Detektor nije pronašao tablicu na fixtureu: {evidence}"
    top = res_full.observations[0]
    assert top.normalized_key == "ZG1234AB", f"Očekivano ZG1234AB, dobiveno: {top.raw_text} / {top.normalized_key}"
    assert top.ocr_score is not None and top.ocr_score > 0.5
    assert top.char_scores is not None and len(top.char_scores) == len("ZG1234AB")

    assert len(res_roi.observations) >= 1
    top_roi = res_roi.observations[0]
    assert top_roi.normalized_key == "ZG1234AB"
    # Provjeri da su koordinate ROI detekcije vraćene u originalni okvir (x1 >= 100, y1 >= 120)
    assert top_roi.bbox_xyxy[0] >= 100 and top_roi.bbox_xyxy[1] >= 120
