"""Determinističke sintetske degradacije za stres-test ALPR sustava (SYNTH-001..008).

Sve transformacije proizvode `origin_type="synthetic"`, čuvaju roditeljski `parent_id`,
`split` i `group_id` bez stvaranja novih neovisnih vozila, i bilježe točne parametre i seed.
Sintetske degradacije služe kao kontrolirani stres-test, a ne kao fizički validirana atmosfera.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from prolaz.evaluation.manifest import PlateAnnotation

SYNTH_DEFAULT_SEED = 20261201
TRANSFORM_FAMILIES: tuple[str, ...] = (
    "fog",
    "rain",
    "snow",
    "glare",
    "low_light_noise",
    "motion_blur",
    "occlusion",
)
SEVERITIES: tuple[str, ...] = ("moderate", "severe")


@dataclass(frozen=True)
class TransformResult:
    """Izlaz determinističke sintetske transformacije s potpunim porijeklom i geometrijom."""

    image_bgr: np.ndarray
    family: str
    severity: str
    seed: int
    parent_id: str
    parent_split: str
    parent_group_id: str
    origin_type: str
    params: dict[str, Any]
    plates: tuple[PlateAnnotation, ...]
    occlusion_mask: np.ndarray | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "severity": self.severity,
            "seed": self.seed,
            "parent_id": self.parent_id,
            "parent_split": self.parent_split,
            "parent_group_id": self.parent_group_id,
            "origin_type": self.origin_type,
            "params": self.params,
        }


def _ensure_bgr_uint8(image_bgr: np.ndarray) -> np.ndarray:
    if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Ulazna slika mora biti BGR numpy polje oblika (H, W, 3).")
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"Ulazna slika mora biti uint8, dobiveno {image_bgr.dtype}.")
    return image_bgr


def _rng_for(seed: int, parent_id: str, family: str, severity: str) -> np.random.Generator:
    """Deterministički generator po (seed, parent_id, family, severity)."""
    key = f"{seed}:{parent_id}:{family}:{severity}".encode()
    derived = int.from_bytes(key[:8].ljust(8, b"\0"), "little") ^ (sum(b * (i + 1) for i, b in enumerate(key)))
    return np.random.default_rng(derived & 0xFFFFFFFFFFFFFFFF)


def _apply_fog(
    img: np.ndarray,
    *,
    severity: str,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray | None]:
    """SYNTH-002: I = t * I + (1 - t) * A, t in {0.75, 0.50}, svijetli A=235."""
    t = 0.75 if severity == "moderate" else 0.50
    atmospheric_light = 235.0
    out_f = t * img.astype(np.float32) + (1.0 - t) * atmospheric_light
    out = np.clip(np.rint(out_f), 0, 255).astype(np.uint8)
    params = {
        "model": "linear_haze_blend",
        "transmission_t": t,
        "atmospheric_light_A": atmospheric_light,
        "note": "Kontrolirani sintetski model magle bez tvrdnje o fizički validiranoj atmosferi.",
    }
    return out, params, None


def _apply_rain(
    img: np.ndarray,
    *,
    severity: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray | None]:
    """SYNTH-003: determinističke linije kiše i sitne kapljice u dvije jačine."""
    h, w = img.shape[:2]
    count = 140 if severity == "moderate" else 320
    length_min, length_max = (14, 30) if severity == "moderate" else (22, 46)
    alpha = 0.35 if severity == "moderate" else 0.55
    angle_deg = 12.0 if severity == "moderate" else 16.0
    angle_rad = np.deg2rad(angle_deg)

    overlay = img.copy()
    for _ in range(count):
        x1 = int(rng.integers(0, w))
        y1 = int(rng.integers(0, h))
        length = int(rng.integers(length_min, length_max + 1))
        x2 = int(np.clip(x1 + length * np.sin(angle_rad), 0, w - 1))
        y2 = int(np.clip(y1 + length * np.cos(angle_rad), 0, h - 1))
        brightness = int(rng.integers(205, 246))
        thickness = 1 if severity == "moderate" else int(rng.integers(1, 3))
        cv2.line(overlay, (x1, y1), (x2, y2), (brightness, brightness, brightness), thickness, cv2.LINE_AA)

    out = cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0)
    params = {
        "streak_count": count,
        "length_px_range": [length_min, length_max],
        "angle_deg": angle_deg,
        "alpha": alpha,
    }
    return out, params, None


def _apply_snow(
    img: np.ndarray,
    *,
    severity: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray | None]:
    """SYNTH-004: determinističke pahulje u dvije jačine uz spremljenu masku zaklona."""
    h, w = img.shape[:2]
    count = 160 if severity == "moderate" else 380
    radius_max = 3 if severity == "moderate" else 6
    alpha = 0.72 if severity == "moderate" else 0.88

    mask = np.zeros((h, w), dtype=np.uint8)
    snow_layer = img.copy()
    for _ in range(count):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        r = int(rng.integers(1, radius_max + 1))
        val = int(rng.integers(230, 256))
        cv2.circle(snow_layer, (cx, cy), r, (val, val, val), -1, cv2.LINE_AA)
        cv2.circle(mask, (cx, cy), r, 255, -1)

    out = cv2.addWeighted(snow_layer, alpha, img, 1.0 - alpha, 0.0)
    params = {
        "flake_count": count,
        "radius_px_range": [1, radius_max],
        "alpha": alpha,
        "frame_mask_coverage": round(float(np.count_nonzero(mask)) / float(h * w), 5),
    }
    return out, params, mask


def _apply_glare(
    img: np.ndarray,
    *,
    severity: str,
    plates: tuple[PlateAnnotation, ...],
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray | None]:
    """SYNTH-005: prostorno ograničeni lokalni odbljesak (Gaussova maska), bez posvjetljivanja cijelog kadra."""
    h, w = img.shape[:2]
    if plates:
        x1, y1, x2, y2 = plates[0].bbox_xyxy
        pw, ph = max(8, x2 - x1), max(8, y2 - y1)
        cx = float(x1 + pw * rng.uniform(0.25, 0.75))
        cy = float(y1 + ph * rng.uniform(0.25, 0.75))
        sigma_x = float(pw * (0.28 if severity == "moderate" else 0.45))
        sigma_y = float(ph * (0.42 if severity == "moderate" else 0.65))
    else:
        cx = float(w * rng.uniform(0.3, 0.7))
        cy = float(h * rng.uniform(0.3, 0.7))
        sigma_x = float(w * (0.08 if severity == "moderate" else 0.14))
        sigma_y = float(h * (0.08 if severity == "moderate" else 0.14))

    peak = 0.62 if severity == "moderate" else 0.90
    yy, xx = np.ogrid[:h, :w]
    gauss = np.exp(-(((xx - cx) ** 2) / (2.0 * sigma_x**2) + ((yy - cy) ** 2) / (2.0 * sigma_y**2)))
    # Strogo prostorno ograničenje maske: izvan 2.5 sigma efekt je 0
    spatial_mask = np.where(gauss >= 0.04, gauss * peak, 0.0).astype(np.float32)
    mask_3 = spatial_mask[:, :, None]

    out_f = img.astype(np.float32) * (1.0 - mask_3) + 255.0 * mask_3
    out = np.clip(np.rint(out_f), 0, 255).astype(np.uint8)
    bin_mask = (spatial_mask > 0.05).astype(np.uint8) * 255
    params = {
        "center_xy": [round(cx, 2), round(cy, 2)],
        "sigma_xy": [round(sigma_x, 2), round(sigma_y, 2)],
        "peak_intensity": peak,
        "spatially_bounded": True,
    }
    return out, params, bin_mask


def _apply_low_light_noise(
    img: np.ndarray,
    *,
    severity: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray | None]:
    """SYNTH-006: gamma zatamnjenje u [0,1] prostoru (1.8 / 2.4) + Gaussov šum bez uint8 overflowa."""
    gamma = 1.8 if severity == "moderate" else 2.4
    noise_std = 0.025 if severity == "moderate" else 0.055
    norm = img.astype(np.float32) / 255.0
    dark = np.power(np.clip(norm, 0.0, 1.0), gamma)
    noise = rng.normal(0.0, noise_std, size=dark.shape).astype(np.float32)
    noisy = np.clip(dark + noise, 0.0, 1.0)
    out = np.rint(noisy * 255.0).astype(np.uint8)
    params = {
        "gamma": gamma,
        "gaussian_noise_std_unit": noise_std,
        "space": "normalized_float32_0_1",
    }
    return out, params, None


def _apply_motion_blur(
    img: np.ndarray,
    *,
    severity: str,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray | None]:
    """SYNTH-007: linearni motion blur kernel 5 px ili 11 px s navedenim kutom i border paddingom."""
    ksize = 5 if severity == "moderate" else 11
    angle_deg = 15.0 if severity == "moderate" else 20.0
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    center = (ksize / 2.0 - 0.5, ksize / 2.0 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
    s = float(kernel.sum())
    if s > 0:
        kernel /= s
    out = cv2.filter2D(img, ddepth=-1, kernel=kernel, borderType=cv2.BORDER_REFLECT_101)
    params = {
        "kernel_size_px": ksize,
        "angle_deg": angle_deg,
        "border_mode": "BORDER_REFLECT_101",
    }
    return out, params, None


def _apply_occlusion(
    img: np.ndarray,
    *,
    severity: str,
    plates: tuple[PlateAnnotation, ...],
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray | None, tuple[PlateAnnotation, ...]]:
    """SYNTH-008: maska ~15% ili ~30% površine bbox-a tablice uz točno izračunani occluded_fraction."""
    target_frac = 0.15 if severity == "moderate" else 0.30
    h, w = img.shape[:2]
    out = img.copy()
    mask = np.zeros((h, w), dtype=np.uint8)

    updated_plates: list[PlateAnnotation] = []
    measured_fracs: list[float] = []
    rects_info: list[list[int]] = []

    for pl in plates:
        x1, y1, x2, y2 = pl.bbox_xyxy
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(w, x2), min(h, y2)
        pw, ph = max(1, x2c - x1c), max(1, y2c - y1c)

        # Pravokutna zakrivka po širini bbox-a tablice tako da površina bude točno ~target_frac bbox-a
        occ_w = max(1, int(round(pw * target_frac)))
        occ_h = ph
        side = int(rng.integers(0, 2))
        ox1 = x1c if side == 0 else max(x1c, x2c - occ_w)
        ox2 = min(x2c, ox1 + occ_w)
        oy1, oy2 = y1c, min(y2c, y1c + occ_h)

        color_val = int(rng.integers(25, 55))
        cv2.rectangle(out, (ox1, oy1), (ox2, oy2), (color_val, color_val, color_val), -1)
        cv2.rectangle(mask, (ox1, oy1), (ox2, oy2), 255, -1)

        plate_mask = mask[y1c:y2c, x1c:x2c]
        actual_frac = float(np.count_nonzero(plate_mask)) / float(pw * ph)
        measured_fracs.append(round(actual_frac, 4))
        rects_info.append([ox1, oy1, ox2, oy2])

        updated_plates.append(
            PlateAnnotation(
                text_raw=pl.text_raw,
                text_key=pl.text_key,
                bbox_xyxy=pl.bbox_xyxy,
                corners_xy=pl.corners_xy,
                readable=pl.readable,
                occluded_fraction=round(max(pl.occluded_fraction, actual_frac), 4),
            )
        )

    params = {
        "target_plate_bbox_fraction": target_frac,
        "measured_plate_bbox_fractions": measured_fracs,
        "occlusion_rects_xyxy": rects_info,
        "relative_to": "plate_bbox_xyxy",
    }
    return out, params, mask, tuple(updated_plates)


def apply_synthetic_transform(
    image_bgr: np.ndarray,
    *,
    family: str,
    severity: str,
    parent_id: str,
    parent_split: str,
    parent_group_id: str,
    plates: tuple[PlateAnnotation, ...] = (),
    seed: int = SYNTH_DEFAULT_SEED,
) -> TransformResult:
    """Primjenjuje jednu od 7 determinističkih sintetskih obitelji degradacija u zadanoj jačini."""
    if family not in TRANSFORM_FAMILIES:
        raise ValueError(f"Nepoznata transform obitelj '{family}'. Dopuštene: {TRANSFORM_FAMILIES}")
    if severity not in SEVERITIES:
        raise ValueError(f"Nepoznata jačina '{severity}'. Dopuštene: {SEVERITIES}")

    img = _ensure_bgr_uint8(image_bgr)
    rng = _rng_for(seed, parent_id, family, severity)
    out_plates = tuple(plates)

    if family == "fog":
        out_img, params, mask = _apply_fog(img, severity=severity)
    elif family == "rain":
        out_img, params, mask = _apply_rain(img, severity=severity, rng=rng)
    elif family == "snow":
        out_img, params, mask = _apply_snow(img, severity=severity, rng=rng)
    elif family == "glare":
        out_img, params, mask = _apply_glare(img, severity=severity, plates=plates, rng=rng)
    elif family == "low_light_noise":
        out_img, params, mask = _apply_low_light_noise(img, severity=severity, rng=rng)
    elif family == "motion_blur":
        out_img, params, mask = _apply_motion_blur(img, severity=severity)
    elif family == "occlusion":
        out_img, params, mask, out_plates = _apply_occlusion(
            img, severity=severity, plates=plates, rng=rng
        )
    else:  # pragma: no cover
        raise ValueError(family)

    return TransformResult(
        image_bgr=out_img,
        family=family,
        severity=severity,
        seed=int(seed),
        parent_id=parent_id,
        parent_split=parent_split,
        parent_group_id=parent_group_id,
        origin_type="synthetic",
        params=params,
        plates=out_plates,
        occlusion_mask=mask,
    )
