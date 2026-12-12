"""Registar kandidatskih službenih ALPR modela i profila (MODEL-002).

Svi URL-ovi i nazivi odgovaraju stvarno provjerenim službenim registrima instaliranih
paketa `open-image-models==0.6.0` i `fast-plate-ocr==1.1.0` (vidi reports/checks/model_api.json).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ArtifactSpec:
    """Specifikacija jedne službene model/config datoteke."""

    artifact_id: str
    model_name: str
    role: str  # "detector_onnx" | "ocr_onnx" | "ocr_config_yaml"
    filename: str
    source_url: str
    upstream_repo: str
    wrapper_package: str
    wrapper_license: str
    weights_license: str
    redistributable_in_repo: bool
    min_expected_bytes: int
    notes: str


@dataclass(frozen=True)
class ModelProfileSpec:
    """Profil koji spaja jedan detektor i jedan OCR model."""

    profile_name: str
    detector_model: str
    ocr_model: str
    description_hr: str
    is_additional_profile: bool = False


ARTIFACTS: dict[str, ArtifactSpec] = {
    "yolo-v9-t-384-license-plate-end2end:onnx": ArtifactSpec(
        artifact_id="yolo-v9-t-384-license-plate-end2end:onnx",
        model_name="yolo-v9-t-384-license-plate-end2end",
        role="detector_onnx",
        filename="yolo-v9-t-384-license-plates-end2end.onnx",
        source_url="https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-384-license-plates-end2end.onnx",
        upstream_repo="https://github.com/ankandrew/open-image-models",
        wrapper_package="open-image-models==0.6.0",
        wrapper_license="MIT",
        weights_license="unknown",
        redistributable_in_repo=False,
        min_expected_bytes=1_000_000,
        notes="End-to-end YOLOv9-t 384x384 ONNX detektor registarskih tablica (glavni detektor za balanced i fast profile).",
    ),
    "yolo-v9-t-512-license-plate-end2end:onnx": ArtifactSpec(
        artifact_id="yolo-v9-t-512-license-plate-end2end:onnx",
        model_name="yolo-v9-t-512-license-plate-end2end",
        role="detector_onnx",
        filename="yolo-v9-t-512-license-plates-end2end.onnx",
        source_url="https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-512-license-plates-end2end.onnx",
        upstream_repo="https://github.com/ankandrew/open-image-models",
        wrapper_package="open-image-models==0.6.0",
        wrapper_license="MIT",
        weights_license="unknown",
        redistributable_in_repo=False,
        min_expected_bytes=1_000_000,
        notes="Dodatni YOLOv9-t 512x512 ONNX detektor za usporedni accurate profil (veći ulaz za manje tablice).",
    ),
    "cct-s-v2-global-model:onnx": ArtifactSpec(
        artifact_id="cct-s-v2-global-model:onnx",
        model_name="cct-s-v2-global-model",
        role="ocr_onnx",
        filename="cct_s_v2_global.onnx",
        source_url="https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_s_v2_global.onnx",
        upstream_repo="https://github.com/ankandrew/fast-plate-ocr",
        wrapper_package="fast-plate-ocr==1.1.0",
        wrapper_license="MIT",
        weights_license="unknown",
        redistributable_in_repo=False,
        min_expected_bytes=1_000_000,
        notes="CCT-S v2 globalni latinični OCR ONNX model (glavni OCR za balanced i accurate profile).",
    ),
    "cct-s-v2-global-model:yaml": ArtifactSpec(
        artifact_id="cct-s-v2-global-model:yaml",
        model_name="cct-s-v2-global-model",
        role="ocr_config_yaml",
        filename="cct_s_v2_global_plate_config.yaml",
        source_url="https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_s_v2_global_plate_config.yaml",
        upstream_repo="https://github.com/ankandrew/fast-plate-ocr",
        wrapper_package="fast-plate-ocr==1.1.0",
        wrapper_license="MIT",
        weights_license="unknown",
        redistributable_in_repo=False,
        min_expected_bytes=50,
        notes="Službena YAML konfiguracija abecede, dimenzija i paddinga za cct-s-v2-global-model.",
    ),
    "cct-xs-v2-global-model:onnx": ArtifactSpec(
        artifact_id="cct-xs-v2-global-model:onnx",
        model_name="cct-xs-v2-global-model",
        role="ocr_onnx",
        filename="cct_xs_v2_global.onnx",
        source_url="https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_xs_v2_global.onnx",
        upstream_repo="https://github.com/ankandrew/fast-plate-ocr",
        wrapper_package="fast-plate-ocr==1.1.0",
        wrapper_license="MIT",
        weights_license="unknown",
        redistributable_in_repo=False,
        min_expected_bytes=500_000,
        notes="Manji i brži CCT-XS v2 globalni latinični OCR ONNX model (fast profil za usporedbu brzine i točnosti).",
    ),
    "cct-xs-v2-global-model:yaml": ArtifactSpec(
        artifact_id="cct-xs-v2-global-model:yaml",
        model_name="cct-xs-v2-global-model",
        role="ocr_config_yaml",
        filename="cct_xs_v2_global_plate_config.yaml",
        source_url="https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_xs_v2_global_plate_config.yaml",
        upstream_repo="https://github.com/ankandrew/fast-plate-ocr",
        wrapper_package="fast-plate-ocr==1.1.0",
        wrapper_license="MIT",
        weights_license="unknown",
        redistributable_in_repo=False,
        min_expected_bytes=50,
        notes="Službena YAML konfiguracija abecede, dimenzija i paddinga za cct-xs-v2-global-model.",
    ),
}

MODEL_PROFILES: dict[str, ModelProfileSpec] = {
    "balanced": ModelProfileSpec(
        profile_name="balanced",
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="cct-s-v2-global-model",
        description_hr="Osnovni uravnoteženi profil: YOLOv9-t 384 detektor + CCT-S v2 global OCR.",
        is_additional_profile=False,
    ),
    "fast": ModelProfileSpec(
        profile_name="fast",
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="cct-xs-v2-global-model",
        description_hr="Brži profil (razlikuje se od balanced samo po OCR modelu): YOLOv9-t 384 + CCT-XS v2 OCR.",
        is_additional_profile=False,
    ),
    "accurate": ModelProfileSpec(
        profile_name="accurate",
        detector_model="yolo-v9-t-512-license-plate-end2end",
        ocr_model="cct-s-v2-global-model",
        description_hr="Dodatni profil s većim ulazom detektora (512 px): YOLOv9-t 512 + CCT-S v2 OCR.",
        is_additional_profile=True,
    ),
}


def artifacts_for_model(model_name: str) -> list[ArtifactSpec]:
    """Vraća sve artefakte (ONNX i eventualni YAML) za zadani naziv modela."""
    matched = [spec for spec in ARTIFACTS.values() if spec.model_name == model_name]
    if not matched:
        known = sorted({spec.model_name for spec in ARTIFACTS.values()})
        raise ValueError(f"Nepoznat model '{model_name}'. Registrirani modeli: {known}.")
    return matched


def artifacts_for_profile(profile_name: str) -> list[ArtifactSpec]:
    """Vraća sve artefakte potrebne za odabrani profil (detektor + OCR)."""
    if profile_name not in MODEL_PROFILES:
        raise ValueError(
            f"Nepoznat profil modela '{profile_name}'. Podržano: {sorted(MODEL_PROFILES)}."
        )
    prof = MODEL_PROFILES[profile_name]
    return artifacts_for_model(prof.detector_model) + artifacts_for_model(prof.ocr_model)
