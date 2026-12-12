"""Jedinični testovi za determinističke sintetske degradacije i anotaciju ekran-snimki (SYNTH-009, PHONE-006)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from prolaz.evaluation.manifest import PlateAnnotation
from prolaz.evaluation.transforms import (
    SEVERITIES,
    SYNTH_DEFAULT_SEED,
    TRANSFORM_FAMILIES,
    apply_synthetic_transform,
)


def _sample_scene() -> tuple[np.ndarray, tuple[PlateAnnotation, ...]]:
    img = np.full((360, 640, 3), 140, dtype=np.uint8)
    # Nacrtaj bijelu "tablicu" unutar bbox-a
    cv2.rectangle(img, (180, 140), (460, 210), (245, 245, 245), -1)
    cv2.putText(img, "ZG 1234 AB", (195, 192), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (15, 15, 15), 3)
    plate = PlateAnnotation(
        text_raw="ZG 1234 AB",
        text_key="ZG1234AB",
        bbox_xyxy=(180, 140, 460, 210),
        corners_xy=((180.0, 140.0), (460.0, 140.0), (460.0, 210.0), (180.0, 210.0)),
        readable=True,
        occluded_fraction=0.0,
    )
    return img, (plate,)


@pytest.mark.parametrize("family", TRANSFORM_FAMILIES)
@pytest.mark.parametrize("severity", SEVERITIES)
def test_all_transforms_deterministic_valid_dtype_and_preserve_provenance(
    family: str, severity: str
) -> None:
    img, plates = _sample_scene()
    r1 = apply_synthetic_transform(
        img,
        family=family,
        severity=severity,
        parent_id="base_01",
        parent_split="test",
        parent_group_id="veh_01",
        plates=plates,
        seed=SYNTH_DEFAULT_SEED,
    )
    r2 = apply_synthetic_transform(
        img,
        family=family,
        severity=severity,
        parent_id="base_01",
        parent_split="test",
        parent_group_id="veh_01",
        plates=plates,
        seed=SYNTH_DEFAULT_SEED,
    )

    # Identičan rezultat za isti seed i ulaz
    assert np.array_equal(r1.image_bgr, r2.image_bgr)
    assert r1.image_bgr.shape == img.shape
    assert r1.image_bgr.dtype == np.uint8

    # Porijeklo i roditeljski split/group strogo očuvani
    assert r1.origin_type == "synthetic"
    assert r1.parent_id == "base_01"
    assert r1.parent_split == "test"
    assert r1.parent_group_id == "veh_01"

    # Fotometrijske/maskirane transformacije čuvaju GT tekst i geometriju
    assert len(r1.plates) == 1
    assert r1.plates[0].text_key == "ZG1234AB"
    assert r1.plates[0].bbox_xyxy == plates[0].bbox_xyxy
    assert r1.plates[0].corners_xy == plates[0].corners_xy


def test_low_light_gamma_darkens_image_without_overflow() -> None:
    img, plates = _sample_scene()
    mod = apply_synthetic_transform(
        img,
        family="low_light_noise",
        severity="moderate",
        parent_id="b1",
        parent_split="dev",
        parent_group_id="g1",
        plates=plates,
    )
    sev = apply_synthetic_transform(
        img,
        family="low_light_noise",
        severity="severe",
        parent_id="b1",
        parent_split="dev",
        parent_group_id="g1",
        plates=plates,
    )
    assert mod.image_bgr.mean() < img.mean()
    assert sev.image_bgr.mean() < mod.image_bgr.mean()


def test_glare_is_spatially_bounded_and_not_global_brightening() -> None:
    img, plates = _sample_scene()
    res = apply_synthetic_transform(
        img,
        family="glare",
        severity="moderate",
        parent_id="b1",
        parent_split="dev",
        parent_group_id="g1",
        plates=plates,
    )
    # Daleki gornji lijevi kut mora ostati netaknut
    assert np.array_equal(res.image_bgr[:20, :20], img[:20, :20])
    assert res.params["spatially_bounded"] is True


def test_occlusion_fraction_is_relative_to_plate_bbox() -> None:
    img, plates = _sample_scene()
    r15 = apply_synthetic_transform(
        img,
        family="occlusion",
        severity="moderate",
        parent_id="b1",
        parent_split="test",
        parent_group_id="g1",
        plates=plates,
    )
    r30 = apply_synthetic_transform(
        img,
        family="occlusion",
        severity="severe",
        parent_id="b1",
        parent_split="test",
        parent_group_id="g1",
        plates=plates,
    )
    assert 0.12 <= r15.plates[0].occluded_fraction <= 0.18
    assert 0.27 <= r30.plates[0].occluded_fraction <= 0.33
    assert r15.occlusion_mask is not None


def test_annotate_capture_builder_enforces_screen_capture_and_readable_flag(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(Path("scripts").resolve()))
    import annotate_capture

    img, _ = _sample_scene()
    p = tmp_path / "phone_dev_01__glare.png"
    cv2.imwrite(str(p), img)
    sample = annotate_capture.build_screen_capture_sample(
        image_path=p,
        dataset_root=tmp_path,
        sample_id="phone_dev_01__glare",
        group_id="phone_dev_01",
        split="dev",
        condition="glare",
        expected_text="ZG 2104 KL",
        bbox_xyxy=(180, 140, 460, 210),
        readable=False,
    )
    assert sample.origin_type == "screen_capture"
    assert sample.plates[0].readable is False
    assert sample.plates[0].text_key == "ZG2104KL"
