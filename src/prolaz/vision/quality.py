"""Mali dijagnostički pokazatelji kvalitete izreza tablice (CAM-012, SDD §9.6).

Pokazatelji služe isključivo za razumljivu uputu korisniku (najviše jedna glavna uputa)
i dijagnostiku; NE predstavljaju univerzalnu mjeru čitljivosti bez usklađenih dimenzija.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from prolaz.vision.geometry import BBoxXYXY, clip_bbox_xyxy

STANDARD_METRIC_WIDTH = 128
STANDARD_METRIC_HEIGHT = 64


@dataclass(frozen=True)
class PlateQualityMetrics:
    available: bool
    crop_width: int
    crop_height: int
    norm_width: int
    norm_height: int
    mean_luminance: float | None
    overexposed_ratio: float | None
    laplacian_variance: float | None
    guidance_code: str | None
    guidance_hr: str | None


def compute_plate_quality(
    frame_bgr: np.ndarray,
    bbox_xyxy: BBoxXYXY | None,
    *,
    roi_xyxy: BBoxXYXY | None = None,
    min_width_px: int = 80,
    min_height_px: int = 22,
    overexposed_threshold: int = 245,
    max_overexposed_ratio: float = 0.25,
    min_laplacian_variance: float = 45.0,
) -> PlateQualityMetrics:
    """Izračunava dimenzije, luminanciju, udio preeksponiranih piksela i oštrinu (Laplacian)."""
    if frame_bgr is None or frame_bgr.size == 0 or bbox_xyxy is None:
        return PlateQualityMetrics(
            available=False,
            crop_width=0,
            crop_height=0,
            norm_width=STANDARD_METRIC_WIDTH,
            norm_height=STANDARD_METRIC_HEIGHT,
            mean_luminance=None,
            overexposed_ratio=None,
            laplacian_variance=None,
            guidance_code=None,
            guidance_hr=None,
        )

    fh, fw = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    clipped = clip_bbox_xyxy(bbox_xyxy, fw, fh)
    if clipped is None:
        return PlateQualityMetrics(
            available=False,
            crop_width=0,
            crop_height=0,
            norm_width=STANDARD_METRIC_WIDTH,
            norm_height=STANDARD_METRIC_HEIGHT,
            mean_luminance=None,
            overexposed_ratio=None,
            laplacian_variance=None,
            guidance_code=None,
            guidance_hr=None,
        )

    x1, y1, x2, y2 = clipped
    crop = frame_bgr[y1:y2, x1:x2]
    cw, ch = int(x2 - x1), int(y2 - y1)
    if crop.size == 0 or cw < 2 or ch < 2:
        return PlateQualityMetrics(
            available=False,
            crop_width=cw,
            crop_height=ch,
            norm_width=STANDARD_METRIC_WIDTH,
            norm_height=STANDARD_METRIC_HEIGHT,
            mean_luminance=None,
            overexposed_ratio=None,
            laplacian_variance=None,
            guidance_code=None,
            guidance_hr=None,
        )

    # Ujednačena veličina izreza (128x64) da Laplacian varijanca bude usporediva na fiksnoj skali
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray_std = cv2.resize(
        gray,
        (STANDARD_METRIC_WIDTH, STANDARD_METRIC_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )
    mean_lum = float(np.mean(gray_std))
    overexp = float(np.mean(gray_std >= overexposed_threshold))
    lap_var = float(cv2.Laplacian(gray_std, cv2.CV_64F).var())

    # Odaberi najviše JEDNU glavnu uputu prema prioritetu
    guidance_code: str | None = None
    guidance_hr: str | None = None

    if roi_xyxy is not None:
        rx1, ry1, rx2, ry2 = roi_xyxy
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
            guidance_code = "MOVE_INTO_ROI"
            guidance_hr = "Pomakni tablicu u označeno područje"

    if guidance_code is None and (cw < min_width_px or ch < min_height_px):
        guidance_code = "MOVE_CLOSER"
        guidance_hr = "Približi tablicu"
    elif guidance_code is None and overexp > max_overexposed_ratio:
        guidance_code = "REDUCE_GLARE"
        guidance_hr = "Smanji odsjaj"
    elif guidance_code is None and lap_var < min_laplacian_variance:
        guidance_code = "HOLD_STEADY"
        guidance_hr = "Drži mobitel mirno"

    return PlateQualityMetrics(
        available=True,
        crop_width=cw,
        crop_height=ch,
        norm_width=STANDARD_METRIC_WIDTH,
        norm_height=STANDARD_METRIC_HEIGHT,
        mean_luminance=round(mean_lum, 2),
        overexposed_ratio=round(overexp, 4),
        laplacian_variance=round(lap_var, 2),
        guidance_code=guidance_code,
        guidance_hr=guidance_hr,
    )
