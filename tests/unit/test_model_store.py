"""Jedinični testovi model_store, YAML validacije, geometrije i score obrade (MODEL-002..004, 007, 011, 012, 014, TRACK-001)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from prolaz.vision.fastalpr_adapter import extract_unpadded_text_and_scores
from prolaz.vision.geometry import (
    DisplayTransform,
    clip_bbox_xyxy,
    compute_iou,
    roi_to_frame_bbox,
    unletterbox_bbox,
)
from prolaz.vision.model_registry import ARTIFACTS, MODEL_PROFILES
from prolaz.vision.model_store import (
    ModelStoreError,
    download_artifact_atomic,
    validate_ocr_config_file,
    verify_cached_artifact,
)


def test_registry_balanced_vs_fast_differs_only_in_ocr() -> None:
    bal = MODEL_PROFILES["balanced"]
    fast = MODEL_PROFILES["fast"]
    acc = MODEL_PROFILES["accurate"]
    assert bal.detector_model == fast.detector_model == "yolo-v9-t-384-license-plate-end2end"
    assert bal.ocr_model == "cct-s-v2-global-model"
    assert fast.ocr_model == "cct-xs-v2-global-model"
    assert acc.detector_model == "yolo-v9-t-512-license-plate-end2end"
    assert acc.is_additional_profile is True


def test_verify_cached_artifact_rejects_short_and_sha_mismatch(tmp_path: Path) -> None:
    spec = ARTIFACTS["yolo-v9-t-384-license-plate-end2end:onnx"]
    short_file = tmp_path / "short.onnx"
    short_file.write_bytes(b"too short")
    with pytest.raises(ModelStoreError, match="prekratak"):
        verify_cached_artifact(spec, short_file)

    yaml_spec = ARTIFACTS["cct-s-v2-global-model:yaml"]
    valid_yaml = tmp_path / "ok.yaml"
    valid_yaml.write_text(
        "max_plate_slots: 10\n"
        "alphabet: '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_'\n"
        "pad_char: '_'\n"
        "img_height: 64\n"
        "img_width: 128\n"
        "image_color_mode: rgb\n",
        encoding="utf-8",
    )
    sha, size = verify_cached_artifact(yaml_spec, valid_yaml)
    assert sha == hashlib.sha256(valid_yaml.read_bytes()).hexdigest()
    assert size == valid_yaml.stat().st_size

    # Pogrešan očekivani SHA-256 mora pasti
    with pytest.raises(ModelStoreError, match="SHA-256 nepodudaranje"):
        verify_cached_artifact(yaml_spec, valid_yaml, expected_sha256="0" * 64)


def test_atomic_download_interrupted_leaves_no_final_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "model.onnx"

    class _TruncatedResponse(io.BytesIO):
        def __init__(self) -> None:
            super().__init__(b"partial-bytes-only")
            self.headers = {"Content-Length": "1000"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=60.0: _TruncatedResponse())

    with pytest.raises(ModelStoreError, match="Nepotpuno preuzimanje"):
        download_artifact_atomic("https://example.invalid/model.onnx", dest, min_bytes=5)

    assert not dest.exists()
    assert list(tmp_path.glob("*.part")) == []


def test_atomic_download_rejects_bad_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dest = tmp_path / "model.onnx"
    payload = b"valid-complete-payload" * 10

    class _OkResponse(io.BytesIO):
        def __init__(self) -> None:
            super().__init__(payload)
            self.headers = {"Content-Length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=60.0: _OkResponse())

    with pytest.raises(ModelStoreError, match="SHA-256 nepodudaranje"):
        download_artifact_atomic(
            "https://example.invalid/model.onnx",
            dest,
            expected_sha256="f" * 64,
            min_bytes=5,
        )
    assert not dest.exists()


@pytest.mark.parametrize(
    "bad_yaml, match_text",
    [
        ("max_plate_slots: 10\nalphabet: 'ABC_'\npad_char: '_'\nimg_height: 64\nimg_width: 128\n", "ne-prazan"),
        ("max_plate_slots: 10\nalphabet: '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'\npad_char: '_'\nimg_height: 64\nimg_width: 128\n", "ne nalazi se u abecedi"),
        ("max_plate_slots: 10\nalphabet: '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'\npad_char: 'A'\nimg_height: 64\nimg_width: 128\n", "sukobljava se"),
        ("max_plate_slots: 0\nalphabet: '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_'\npad_char: '_'\nimg_height: 64\nimg_width: 128\n", "max_plate_slots"),
        ("max_plate_slots: 10\nalphabet: '0123456789ABCDEFGHIJKLMN_'\npad_char: '_'\nimg_height: 64\nimg_width: 128\n", "obvezni latinični"),
    ],
)
def test_validate_ocr_config_rejects_bad_yaml(tmp_path: Path, bad_yaml: str, match_text: str) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text(bad_yaml, encoding="utf-8")
    with pytest.raises(ModelStoreError, match=match_text):
        validate_ocr_config_file(p)


def test_unpad_scores_excludes_padding_and_preserves_none() -> None:
    # Padding slotovi s 0.999 NE smiju podići prosjek stvarnih znakova!
    text, mean_score, char_scores, flags = extract_unpadded_text_and_scores(
        "ZG1234AB__",
        [0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.999, 0.999],
        pad_char="_",
    )
    assert text == "ZG1234AB"
    assert char_scores is not None and len(char_scores) == 8
    assert mean_score == pytest.approx(0.80)
    assert flags == []

    # Nedostupni char_probs -> ocr_score ostaje None, ne 0.0!
    text2, mean2, chars2, flags2 = extract_unpadded_text_and_scores("ZG1234AB__", None, pad_char="_")
    assert text2 == "ZG1234AB"
    assert mean2 is None
    assert chars2 is None
    assert "OCR_SCORE_UNAVAILABLE" in flags2

    # None tekst ne ruši obradu
    text3, mean3, chars3, flags3 = extract_unpadded_text_and_scores(None, None, pad_char="_")
    assert text3 is None and mean3 is None and chars3 is None
    assert "OCR_RETURNED_NONE" in flags3


def test_geometry_iou_roi_clip_unletterbox_and_mirror() -> None:
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)
    assert compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50.0 / 150.0)

    assert clip_bbox_xyxy((-5, -5, 0, 0), 100, 100) is None
    assert clip_bbox_xyxy((-5, 10, 120, 50), 100, 100) == (0, 10, 100, 50)

    # ROI mapiranje natrag u izvorne piksele kadra
    mapped = roi_to_frame_bbox((10, 20, 60, 40), (100, 50, 300, 200), 640, 480)
    assert mapped == (110, 70, 160, 90)

    # Unletterbox
    orig = unletterbox_bbox((70, 50, 170, 100), scale=0.5, pad_x=20, pad_y=10, orig_width=640, orig_height=480)
    assert orig == (100, 80, 300, 180)

    # DisplayTransform s mirror_x=True i inverzija
    tf = DisplayTransform(frame_width=640, frame_height=480, canvas_width=640, canvas_height=480, mirror_x=True)
    dx1, dy1, dx2, dy2 = tf.frame_to_display_bbox((100, 50, 200, 150))
    assert (dx1, dy1, dx2, dy2) == pytest.approx((440.0, 50.0, 540.0, 150.0))
    fx, fy = tf.display_to_frame_point(dx1, dy1)
    assert (fx, fy) == pytest.approx((200.0, 50.0))
