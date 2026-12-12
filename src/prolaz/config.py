"""Učitavanje, tipizacija i stroga validacija konfiguracije aplikacije Prolaz."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

SUPPORTED_PROVIDERS = frozenset({"CPUExecutionProvider", "CoreMLExecutionProvider"})
SUPPORTED_VISION_PROFILES = frozenset({"balanced", "fast", "accurate"})
SUPPORTED_BACKENDS = frozenset({"AVFOUNDATION", "ANY", "FILE", "VIDEO"})
SUPPORTED_DIRECTIONS = frozenset({"ENTRY", "EXIT"})
SUPPORTED_BARRIER_ADAPTERS = frozenset({"simulator"})
SUPPORTED_PLATE_PROFILES = frozenset({"HR_DEMO", "HR_ALL", "LATIN_GENERAL"})


class ConfigError(ValueError):
    """Greška pri učitavanju ili validaciji konfiguracije (s hrvatskom porukom)."""


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    backend: str = "AVFOUNDATION"
    requested_width: int = 1280
    requested_height: int = 720
    requested_fps: int = 30
    mirror_preview: bool = False


@dataclass(frozen=True)
class VisionConfig:
    profile: str = "balanced"
    detector_model: str = "yolo-v9-t-384-license-plate-end2end"
    ocr_model: str = "cct-s-v2-global-model"
    provider: str = "CPUExecutionProvider"
    detection_threshold: float = 0.40
    ocr_score_threshold: float = 0.85
    char_min_score_threshold: float | None = 0.60
    max_observation_age_ms: int = 500
    onnx_intra_op_threads: int = 2
    onnx_inter_op_threads: int = 1
    crop_margin_ratio: float = 0.0


@dataclass(frozen=True)
class ConsensusConfig:
    window_ms: int = 2000
    max_samples: int = 8
    minimum_votes: int = 5
    minimum_agreement: float = 0.75
    minimum_span_ms: int = 400
    minimum_sample_interval_ms: int = 100
    track_lost_ms: int = 1000
    cooldown_ms: int = 5000
    tracker_iou_threshold: float = 0.30


@dataclass(frozen=True)
class AccessConfig:
    namespace: str = "HR_DEMO"
    profile: str = "HR_DEMO"
    direction: str = "ENTRY"
    allow_exit_for_open_visit: bool = True
    automatic_open_for_file_sources: bool = False


@dataclass(frozen=True)
class BarrierConfig:
    adapter: str = "simulator"
    opening_ms: int = 800
    passage_timeout_ms: int = 10000
    closing_ms: int = 800


@dataclass(frozen=True)
class StorageConfig:
    save_evidence_crops: bool = False
    save_full_video: bool = False


@dataclass(frozen=True)
class PresenterConfig:
    enabled: bool = False


@dataclass(frozen=True)
class EvaluationConfig:
    seed: int = 20261201
    primary_iou_threshold: float = 0.50
    secondary_iou_threshold: float = 0.75


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig
    vision: VisionConfig
    consensus: ConsensusConfig
    access: AccessConfig
    barrier: BarrierConfig
    storage: StorageConfig
    presenter: PresenterConfig
    evaluation: EvaluationConfig

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SECTION_TYPES: dict[str, type[Any]] = {
    "camera": CameraConfig,
    "vision": VisionConfig,
    "consensus": ConsensusConfig,
    "access": AccessConfig,
    "barrier": BarrierConfig,
    "storage": StorageConfig,
    "presenter": PresenterConfig,
    "evaluation": EvaluationConfig,
}


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"Nije moguće pročitati konfiguracijsku datoteku '{path}': {exc}") from exc
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Neispravan TOML zapis u datoteci '{path}': {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Konfiguracija '{path}' mora sadržavati TOML sekcije.")
    return data


def _merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
    for sec, val in override.items():
        if sec not in SECTION_TYPES:
            raise ConfigError(
                f"Nepoznata konfiguracijska sekcija '[{sec}]'. "
                f"Dopuštene sekcije: {', '.join(sorted(SECTION_TYPES))}."
            )
        if not isinstance(val, dict):
            raise ConfigError(f"Sekcija '[{sec}]' mora biti TOML tablica, a ne {type(val).__name__}.")
        existing = merged.get(sec, {})
        if not isinstance(existing, dict):
            existing = {}
        updated = dict(existing)
        updated.update(val)
        merged[sec] = updated
    return merged


def _build_section(name: str, cls: type[Any], values: dict[str, Any]) -> Any:
    if not isinstance(values, dict):
        raise ConfigError(f"Sekcija '[{name}]' mora biti tablica ključ-vrijednost.")
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(values.keys()) - allowed)
    if unknown:
        raise ConfigError(
            f"Nepoznata postavka u sekciji '[{name}]': {', '.join(unknown)}. "
            f"Dopušteni ključevi: {', '.join(sorted(allowed))}."
        )
    try:
        return cls(**values)
    except TypeError as exc:
        raise ConfigError(f"Neispravna struktura sekcije '[{name}]': {exc}") from exc


def _check_bool(val: Any, label: str) -> None:
    if not isinstance(val, bool):
        raise ConfigError(f"Postavka '{label}' mora biti logička vrijednost (true/false).")


def _check_int(val: Any, label: str) -> None:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ConfigError(f"Postavka '{label}' mora biti cijeli broj.")


def _check_number(val: Any, label: str) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConfigError(f"Postavka '{label}' mora biti broj.")


def validate_config(cfg: AppConfig) -> AppConfig:
    """Strogo validira sve postavke i međusobna ograničenja bez tihog clampanja."""
    # Camera
    _check_int(cfg.camera.index, "camera.index")
    if cfg.camera.index < 0:
        raise ConfigError("Postavka 'camera.index' ne smije biti negativna.")
    if cfg.camera.backend not in SUPPORTED_BACKENDS:
        raise ConfigError(
            f"Nepodržan camera.backend '{cfg.camera.backend}'. Dopušteno: {sorted(SUPPORTED_BACKENDS)}."
        )
    _check_int(cfg.camera.requested_width, "camera.requested_width")
    _check_int(cfg.camera.requested_height, "camera.requested_height")
    _check_int(cfg.camera.requested_fps, "camera.requested_fps")
    if cfg.camera.requested_width <= 0 or cfg.camera.requested_height <= 0:
        raise ConfigError("Dimenzije kamere (requested_width, requested_height) moraju biti pozitivne.")
    if cfg.camera.requested_fps <= 0:
        raise ConfigError("Postavka 'camera.requested_fps' mora biti pozitivna.")
    _check_bool(cfg.camera.mirror_preview, "camera.mirror_preview")

    # Vision
    if cfg.vision.profile not in SUPPORTED_VISION_PROFILES:
        raise ConfigError(
            f"Nepoznat vision.profile '{cfg.vision.profile}'. Dopušteno: {sorted(SUPPORTED_VISION_PROFILES)}."
        )
    if cfg.vision.provider not in SUPPORTED_PROVIDERS:
        raise ConfigError(
            f"Nepodržan vision.provider '{cfg.vision.provider}'. Dopušteno: {sorted(SUPPORTED_PROVIDERS)}."
        )
    if not isinstance(cfg.vision.detector_model, str) or not cfg.vision.detector_model.strip():
        raise ConfigError("Postavka 'vision.detector_model' ne smije biti prazna.")
    if not isinstance(cfg.vision.ocr_model, str) or not cfg.vision.ocr_model.strip():
        raise ConfigError("Postavka 'vision.ocr_model' ne smije biti prazna.")
    for field_name in ("detection_threshold", "ocr_score_threshold"):
        val = getattr(cfg.vision, field_name)
        _check_number(val, f"vision.{field_name}")
        if not (0.0 <= float(val) <= 1.0):
            raise ConfigError(f"Postavka 'vision.{field_name}' mora biti u rasponu [0.0, 1.0].")
    if cfg.vision.char_min_score_threshold is not None:
        _check_number(cfg.vision.char_min_score_threshold, "vision.char_min_score_threshold")
        if not (0.0 <= float(cfg.vision.char_min_score_threshold) <= 1.0):
            raise ConfigError("Postavka 'vision.char_min_score_threshold' mora biti u rasponu [0.0, 1.0].")
    _check_int(cfg.vision.max_observation_age_ms, "vision.max_observation_age_ms")
    if cfg.vision.max_observation_age_ms <= 0:
        raise ConfigError("Postavka 'vision.max_observation_age_ms' mora biti pozitivna.")
    _check_int(cfg.vision.onnx_intra_op_threads, "vision.onnx_intra_op_threads")
    _check_int(cfg.vision.onnx_inter_op_threads, "vision.onnx_inter_op_threads")
    if cfg.vision.onnx_intra_op_threads <= 0 or cfg.vision.onnx_inter_op_threads <= 0:
        raise ConfigError("Broj ONNX dretvi (intra/inter) mora biti pozitivan cijeli broj.")
    _check_number(cfg.vision.crop_margin_ratio, "vision.crop_margin_ratio")
    if not (0.0 <= float(cfg.vision.crop_margin_ratio) <= 0.25):
        raise ConfigError("Postavka 'vision.crop_margin_ratio' mora biti u rasponu [0.0, 0.25].")

    # Consensus
    for name in (
        "window_ms",
        "max_samples",
        "minimum_votes",
        "minimum_span_ms",
        "minimum_sample_interval_ms",
        "track_lost_ms",
        "cooldown_ms",
    ):
        val = getattr(cfg.consensus, name)
        _check_int(val, f"consensus.{name}")
        if val < 0:
            raise ConfigError(f"Postavka 'consensus.{name}' ne smije biti negativna.")
    if cfg.consensus.window_ms <= 0:
        raise ConfigError("Postavka 'consensus.window_ms' mora biti pozitivna.")
    if cfg.consensus.max_samples <= 0:
        raise ConfigError("Postavka 'consensus.max_samples' mora biti pozitivna.")
    if cfg.consensus.minimum_votes <= 0:
        raise ConfigError("Postavka 'consensus.minimum_votes' mora biti pozitivna.")
    if cfg.consensus.minimum_votes > cfg.consensus.max_samples:
        raise ConfigError(
            f"Nelogična konfiguracija konsenzusa: minimum_votes ({cfg.consensus.minimum_votes}) "
            f"ne smije biti veći od max_samples ({cfg.consensus.max_samples})."
        )
    if cfg.consensus.minimum_span_ms > cfg.consensus.window_ms:
        raise ConfigError(
            f"Nelogična konfiguracija konsenzusa: minimum_span_ms ({cfg.consensus.minimum_span_ms}) "
            f"ne smije biti veći od window_ms ({cfg.consensus.window_ms})."
        )
    _check_number(cfg.consensus.minimum_agreement, "consensus.minimum_agreement")
    if not (0.0 < float(cfg.consensus.minimum_agreement) <= 1.0):
        raise ConfigError("Postavka 'consensus.minimum_agreement' mora biti u rasponu (0.0, 1.0].")
    _check_number(cfg.consensus.tracker_iou_threshold, "consensus.tracker_iou_threshold")
    if not (0.0 <= float(cfg.consensus.tracker_iou_threshold) <= 1.0):
        raise ConfigError("Postavka 'consensus.tracker_iou_threshold' mora biti u rasponu [0.0, 1.0].")

    # Access
    if not isinstance(cfg.access.namespace, str) or not cfg.access.namespace.strip():
        raise ConfigError("Postavka 'access.namespace' ne smije biti prazna.")
    if cfg.access.profile not in SUPPORTED_PLATE_PROFILES:
        raise ConfigError(
            f"Nepoznat access.profile '{cfg.access.profile}'. Dopušteno: {sorted(SUPPORTED_PLATE_PROFILES)}."
        )
    if cfg.access.direction not in SUPPORTED_DIRECTIONS:
        raise ConfigError(
            f"Nepoznat access.direction '{cfg.access.direction}'. Dopušteno: {sorted(SUPPORTED_DIRECTIONS)}."
        )
    _check_bool(cfg.access.allow_exit_for_open_visit, "access.allow_exit_for_open_visit")
    _check_bool(cfg.access.automatic_open_for_file_sources, "access.automatic_open_for_file_sources")

    # Barrier
    if cfg.barrier.adapter not in SUPPORTED_BARRIER_ADAPTERS:
        raise ConfigError(
            f"Nepodržan barrier.adapter '{cfg.barrier.adapter}'. Dopušteno: {sorted(SUPPORTED_BARRIER_ADAPTERS)}."
        )
    for name in ("opening_ms", "passage_timeout_ms", "closing_ms"):
        val = getattr(cfg.barrier, name)
        _check_int(val, f"barrier.{name}")
        if val < 0:
            raise ConfigError(f"Postavka 'barrier.{name}' ne smije biti negativna.")
    if cfg.barrier.passage_timeout_ms <= 0:
        raise ConfigError("Postavka 'barrier.passage_timeout_ms' mora biti pozitivna.")

    # Storage & Presenter
    _check_bool(cfg.storage.save_evidence_crops, "storage.save_evidence_crops")
    _check_bool(cfg.storage.save_full_video, "storage.save_full_video")
    _check_bool(cfg.presenter.enabled, "presenter.enabled")

    # Evaluation
    _check_int(cfg.evaluation.seed, "evaluation.seed")
    for name in ("primary_iou_threshold", "secondary_iou_threshold"):
        val = getattr(cfg.evaluation, name)
        _check_number(val, f"evaluation.{name}")
        if not (0.0 < float(val) <= 1.0):
            raise ConfigError(f"Postavka 'evaluation.{name}' mora biti u rasponu (0.0, 1.0].")

    return cfg


def load_config(
    defaults_path: Path | str | None = None,
    overrides_path: Path | str | None = None,
) -> AppConfig:
    """Učitava zadane postavke i spaja opcionalne korisničke override postavke."""
    if defaults_path is None:
        from prolaz.paths import resource_path  # noqa: PLC0415

        defaults_file = resource_path("config/defaults.toml")
    else:
        defaults_file = Path(defaults_path)

    base = _read_toml(defaults_file)
    unknown_base = sorted(set(base.keys()) - set(SECTION_TYPES.keys()))
    if unknown_base:
        raise ConfigError(f"Nepoznata sekcija u '{defaults_file}': {', '.join(unknown_base)}.")

    merged = base
    if overrides_path is not None:
        ov_file = Path(overrides_path)
        if ov_file.exists():
            override = _read_toml(ov_file)
            merged = _merge_dicts(base, override)

    built = {
        sec: _build_section(sec, cls, merged.get(sec, {}))
        for sec, cls in SECTION_TYPES.items()
    }
    return validate_config(AppConfig(**built))
