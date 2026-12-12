"""Jedinični testovi geometrije prikaza, letterboxa, zrcaljenja, ROI-a, QImage i kvalitete (CAM-009..013)."""

from __future__ import annotations

import numpy as np
import pytest

from prolaz.ui.image_utils import bgr_to_qimage
from prolaz.vision.geometry import (
    DEFAULT_DEMO_ROI,
    DisplayTransform,
    NormalizedROI,
    clip_bbox_xyxy,
    roi_to_frame_bbox,
)
from prolaz.vision.quality import compute_plate_quality


def test_bgr_to_qimage_preserves_channels_and_owns_memory() -> None:
    # BGR: plava=(255,0,0), crvena=(0,0,255)
    img = np.zeros((20, 40, 3), dtype=np.uint8)
    img[:, :20] = (255, 0, 0)   # lijevo PLAVA u BGR
    img[:, 20:] = (0, 0, 255)   # desno CRVENA u BGR

    qimg = bgr_to_qimage(img, mirror_x=False)
    # Mutiraj izvorni NumPy buffer odmah nakon pretvorbe
    img[:, :] = (0, 255, 0)

    left_px = qimg.pixelColor(5, 5)
    right_px = qimg.pixelColor(30, 5)
    assert (left_px.red(), left_px.green(), left_px.blue()) == (0, 0, 255)
    assert (right_px.red(), right_px.green(), right_px.blue()) == (255, 0, 0)

    # Zrcaljenje prikaza zamjenjuje lijevu i desnu stranu samo na QImage-u
    img2 = np.zeros((20, 40, 3), dtype=np.uint8)
    img2[:, :20] = (255, 0, 0)
    img2[:, 20:] = (0, 0, 255)
    qimg_m = bgr_to_qimage(img2, mirror_x=True)
    # Izvorni img2 ostaje nepromijenjen za inferenciju!
    assert tuple(img2[5, 5]) == (255, 0, 0)
    assert qimg_m.pixelColor(5, 5).red() == 255
    assert qimg_m.pixelColor(30, 5).blue() == 255


@pytest.mark.parametrize(
    "canvas_w, canvas_h, mirror",
    [
        (1280, 720, False),
        (800, 600, False),   # 4:3 letterbox top/bottom
        (800, 600, True),
        (1600, 600, False),  # ultra-wide pillarbox left/right
        (1600, 600, True),
        (500, 500, True),
    ],
)
def test_display_transform_roundtrip_16_9_and_mirror(canvas_w: int, canvas_h: int, mirror: bool) -> None:
    tf = DisplayTransform(
        frame_width=1280,
        frame_height=720,
        canvas_width=canvas_w,
        canvas_height=canvas_h,
        mirror_x=mirror,
    )
    orig_box = (210.0, 140.0, 530.0, 260.0)
    disp_box = tf.frame_to_display_bbox(orig_box)
    recovered = tf.display_to_frame_bbox(disp_box)
    assert recovered == pytest.approx(orig_box, abs=1e-6)


def test_normalized_roi_resolution_invariance_and_validation() -> None:
    # DEFAULT_DEMO_ROI čuva relativne omjere pri promjeni rezolucije
    r720 = DEFAULT_DEMO_ROI.to_frame_xyxy(1280, 720)
    r1080 = DEFAULT_DEMO_ROI.to_frame_xyxy(1920, 1080)
    assert r720 == (128, 126, 1152, 594)
    assert r1080 == (192, 189, 1728, 891)

    # Prazan ili izokrenut ROI mora biti odbijen
    for bad in [(0.5, 0.2, 0.5, 0.8), (0.6, 0.2, 0.4, 0.8), (-0.1, 0.2, 0.5, 0.8), (0.1, 0.2, 1.2, 0.8)]:
        with pytest.raises(ValueError, match="Nevaljani normalizirani ROI"):
            NormalizedROI(*bad)

    # ROI offset + clipping na granice izvornog kadra
    mapped = roi_to_frame_bbox((10, 15, 2000, 80), r720, 1280, 720)
    assert mapped is not None
    assert mapped[0] == 138 and mapped[1] == 141
    assert mapped[2] <= 1280 and mapped[3] <= 720
    assert clip_bbox_xyxy((1500, 800, 1600, 900), 1280, 720) is None


def test_plate_quality_metrics_finite_and_empty_handling() -> None:
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    # Prazan / izvan kadra -> available=False
    empty_q = compute_plate_quality(img, None)
    assert empty_q.available is False
    assert empty_q.mean_luminance is None

    # Preeksponiran izrez -> "Smanji odsjaj"
    glare = np.full((240, 320, 3), 252, dtype=np.uint8)
    q_glare = compute_plate_quality(glare, (50, 50, 220, 120))
    assert q_glare.available is True
    assert q_glare.overexposed_ratio == pytest.approx(1.0)
    assert q_glare.guidance_code == "REDUCE_GLARE"

    # Premalena tablica -> "Približi tablicu"
    q_small = compute_plate_quality(img, (50, 50, 90, 65))
    assert q_small.available is True
    assert q_small.guidance_code == "MOVE_CLOSER"
