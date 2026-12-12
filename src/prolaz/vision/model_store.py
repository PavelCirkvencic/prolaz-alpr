"""Atomarno lokalno spremanje, hash provjera i validacija konfiguracije ALPR modela (MODEL-004, 005, 007)."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from prolaz.paths import model_cache_dir, resource_path
from prolaz.vision.model_registry import (
    ARTIFACTS,
    ArtifactSpec,
    artifacts_for_model,
    artifacts_for_profile,
)

REQUIRED_LATIN_ALPHABET = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


class ModelStoreError(RuntimeError):
    """Greška pri preuzimanju, provjeri integriteta ili validaciji konfiguracije modela."""


@dataclass(frozen=True)
class ValidatedOcrConfig:
    """Provjerena YAML konfiguracija OCR modela."""

    max_plate_slots: int
    alphabet: str
    pad_char: str
    img_height: int
    img_width: int
    image_color_mode: str
    keep_aspect_ratio: bool
    supports_latin_alnum: bool
    supports_croatian_diacritics: bool
    supports_chinese: bool


@dataclass(frozen=True)
class PreparedArtifact:
    artifact_id: str
    model_name: str
    role: str
    local_path: Path
    sha256: str
    size_bytes: int
    from_cache: bool
    source_url: str


def compute_sha256(path: Path) -> str:
    """Izračunava SHA-256 kontrolni zbroj datoteke u blokovima."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_lock_file(lock_path: Path | None = None) -> dict[str, Any]:
    path = lock_path or resource_path("model_assets/models.lock.json")
    if not path.exists():
        raise ModelStoreError(f"Lock datoteka modela ne postoji: '{path}'.")
    return json.loads(path.read_text(encoding="utf-8"))


def save_lock_file(data: dict[str, Any], lock_path: Path | None = None) -> None:
    path = lock_path or resource_path("model_assets/models.lock.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".models_lock_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def validate_ocr_config_file(yaml_path: Path) -> ValidatedOcrConfig:
    """Strogo validira YAML konfiguraciju OCR modela (MODEL-007)."""
    if not yaml_path.exists():
        raise ModelStoreError(f"OCR konfiguracija ne postoji: '{yaml_path}'.")
    try:
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelStoreError(f"Neispravan YAML u '{yaml_path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise ModelStoreError(f"OCR konfiguracija '{yaml_path}' mora biti YAML mapa.")

    required_keys = ("max_plate_slots", "alphabet", "pad_char", "img_height", "img_width")
    missing = [k for k in required_keys if k not in raw]
    if missing:
        raise ModelStoreError(f"OCR konfiguraciji '{yaml_path}' nedostaju polja: {missing}.")

    max_slots = raw["max_plate_slots"]
    alphabet = raw["alphabet"]
    pad_char = raw["pad_char"]
    img_height = raw["img_height"]
    img_width = raw["img_width"]
    color_mode = str(raw.get("image_color_mode", "rgb")).lower()
    keep_aspect = bool(raw.get("keep_aspect_ratio", False))

    if not isinstance(max_slots, int) or max_slots <= 0 or max_slots > 32:
        raise ModelStoreError(f"Neispravan max_plate_slots: {max_slots}.")
    if not isinstance(alphabet, str) or len(alphabet) < 10:
        raise ModelStoreError("OCR alphabet mora biti ne-prazan niz znakova.")
    if not isinstance(pad_char, str) or len(pad_char) != 1:
        raise ModelStoreError(f"OCR pad_char mora biti točno jedan znak, dobiveno: {pad_char!r}.")
    if pad_char not in alphabet:
        raise ModelStoreError(f"OCR pad_char {pad_char!r} ne nalazi se u abecedi modela.")
    if not isinstance(img_height, int) or img_height <= 0 or not isinstance(img_width, int) or img_width <= 0:
        raise ModelStoreError(f"Neispravne dimenzije OCR ulaza: {img_width}x{img_height}.")
    if color_mode not in {"rgb", "grayscale"}:
        raise ModelStoreError(f"Nepodržan image_color_mode: '{color_mode}'.")

    alpha_set = set(alphabet)
    supports_latin = REQUIRED_LATIN_ALPHABET.issubset(alpha_set)
    if not supports_latin:
        missing_chars = sorted(REQUIRED_LATIN_ALPHABET - alpha_set)
        raise ModelStoreError(
            f"OCR abeceda ne sadrži obvezni latinični skup A-Z/0-9; nedostaju: {missing_chars}."
        )
    if pad_char in REQUIRED_LATIN_ALPHABET:
        raise ModelStoreError(
            f"OCR pad_char {pad_char!r} sukobljava se s alfanumeričkim znakovima A-Z/0-9."
        )

    supports_diacritics = any(ch in alpha_set for ch in "ČĆŽŠĐčćžšđ")
    supports_chinese = any("\u4e00" <= ch <= "\u9fff" for ch in alpha_set)

    return ValidatedOcrConfig(
        max_plate_slots=max_slots,
        alphabet=alphabet,
        pad_char=pad_char,
        img_height=img_height,
        img_width=img_width,
        image_color_mode=color_mode,
        keep_aspect_ratio=keep_aspect,
        supports_latin_alnum=supports_latin,
        supports_croatian_diacritics=supports_diacritics,
        supports_chinese=supports_chinese,
    )


def download_artifact_atomic(
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str | None = None,
    min_bytes: int = 1,
    timeout_s: float = 60.0,
) -> tuple[str, int]:
    """Atomarno preuzima datoteku preko privremene datoteke uz provjeru veličine i SHA-256."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest_path.name}.", suffix=".part", dir=str(dest_path.parent))
    tmp_path = Path(tmp_name)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Prolaz-ALPR-Lab/0.1"})
        digest = hashlib.sha256()
        total_bytes = 0
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, os.fdopen(fd, "wb") as out_fh:
            content_len_hdr = resp.headers.get("Content-Length")
            expected_len = int(content_len_hdr) if content_len_hdr and content_len_hdr.isdigit() else None
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out_fh.write(chunk)
                digest.update(chunk)
                total_bytes += len(chunk)
            out_fh.flush()
            os.fsync(out_fh.fileno())

        if expected_len is not None and total_bytes != expected_len:
            raise ModelStoreError(
                f"Nepotpuno preuzimanje za '{dest_path.name}': očekivano {expected_len} B, dobiveno {total_bytes} B."
            )
        if total_bytes < min_bytes:
            raise ModelStoreError(
                f"Preuzeta datoteka '{dest_path.name}' je premalena ({total_bytes} B < {min_bytes} B)."
            )

        actual_sha = digest.hexdigest()
        if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
            raise ModelStoreError(
                f"SHA-256 nepodudaranje za '{dest_path.name}': očekivano {expected_sha256}, dobiveno {actual_sha}."
            )

        os.replace(tmp_path, dest_path)
        return actual_sha, total_bytes
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if isinstance(exc, ModelStoreError):
            raise
        raise ModelStoreError(f"Neuspješno preuzimanje '{url}': {exc}") from exc


def verify_cached_artifact(
    spec: ArtifactSpec,
    local_path: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> tuple[str, int]:
    """Provjerava postojeću lokalnu datoteku u cacheu (veličina, SHA-256 i YAML struktura)."""
    if not local_path.exists():
        raise ModelStoreError(f"Lokalni artefakt ne postoji: '{local_path}'.")
    size = local_path.stat().st_size
    if size < spec.min_expected_bytes:
        raise ModelStoreError(
            f"Oštećen ili prekratak lokalni artefakt '{local_path.name}' ({size} B < {spec.min_expected_bytes} B)."
        )
    if expected_size is not None and size != expected_size:
        raise ModelStoreError(
            f"Veličina datoteke '{local_path.name}' ({size} B) ne odgovara zaključanoj veličini ({expected_size} B)."
        )
    actual_sha = compute_sha256(local_path)
    if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
        raise ModelStoreError(
            f"SHA-256 nepodudaranje u cacheu za '{local_path.name}': očekivano {expected_sha256}, dobiveno {actual_sha}."
        )
    if spec.role == "ocr_config_yaml":
        validate_ocr_config_file(local_path)
    return actual_sha, size


def artifact_local_path(spec: ArtifactSpec, cache_dir: Path | None = None) -> Path:
    base = model_cache_dir(override=cache_dir)
    return base / spec.model_name / spec.filename


def prepare_artifacts(
    specs: list[ArtifactSpec],
    *,
    cache_dir: Path | None = None,
    lock_path: Path | None = None,
    update_lock: bool = True,
    force: bool = False,
    timeout_s: float = 90.0,
) -> list[PreparedArtifact]:
    """Osigurava da su svi traženi artefakti u lokalnom cacheu i validirani."""
    lock_file = lock_path or resource_path("model_assets/models.lock.json")
    lock_data = load_lock_file(lock_file) if lock_file.exists() else {"schema_version": 1, "artifacts": {}}
    lock_artifacts: dict[str, Any] = lock_data.setdefault("artifacts", {})

    prepared: list[PreparedArtifact] = []
    lock_changed = False
    now_iso = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds").replace("+00:00", "Z")

    for spec in specs:
        dest = artifact_local_path(spec, cache_dir=cache_dir)
        entry = lock_artifacts.get(spec.artifact_id, {})
        expected_sha = entry.get("sha256")
        expected_size = entry.get("size_bytes")

        from_cache = False
        if dest.exists() and not force:
            sha, size = verify_cached_artifact(
                spec,
                dest,
                expected_sha256=expected_sha,
                expected_size=expected_size,
            )
            from_cache = True
        else:
            sha, size = download_artifact_atomic(
                spec.source_url,
                dest,
                expected_sha256=expected_sha,
                min_bytes=spec.min_expected_bytes,
                timeout_s=timeout_s,
            )
            if spec.role == "ocr_config_yaml":
                try:
                    validate_ocr_config_file(dest)
                except Exception:
                    dest.unlink(missing_ok=True)
                    raise

        if entry.get("sha256") != sha or entry.get("size_bytes") != size:
            lock_artifacts[spec.artifact_id] = {
                "model_name": spec.model_name,
                "role": spec.role,
                "filename": spec.filename,
                "source_url": spec.source_url,
                "upstream_repo": spec.upstream_repo,
                "wrapper_package": spec.wrapper_package,
                "wrapper_license": spec.wrapper_license,
                "weights_license": spec.weights_license,
                "redistributable_in_repo": spec.redistributable_in_repo,
                "sha256": sha,
                "size_bytes": size,
                "verified_at": now_iso,
            }
            lock_changed = True

        prepared.append(
            PreparedArtifact(
                artifact_id=spec.artifact_id,
                model_name=spec.model_name,
                role=spec.role,
                local_path=dest,
                sha256=sha,
                size_bytes=size,
                from_cache=from_cache,
                source_url=spec.source_url,
            )
        )

    if update_lock and lock_changed:
        lock_data["updated_at"] = now_iso
        save_lock_file(lock_data, lock_path=lock_file)

    return prepared


def resolve_local_model_files(
    detector_model: str,
    ocr_model: str,
    *,
    cache_dir: Path | None = None,
    lock_path: Path | None = None,
) -> dict[str, PreparedArtifact]:
    """Vraća provjerene lokalne putanje modela bez ikakvog mrežnog pristupa (offline only)."""
    lock_file = lock_path or resource_path("model_assets/models.lock.json")
    lock_data = load_lock_file(lock_file) if lock_file.exists() else {"artifacts": {}}
    lock_artifacts = lock_data.get("artifacts", {})

    specs = artifacts_for_model(detector_model) + artifacts_for_model(ocr_model)
    resolved: dict[str, PreparedArtifact] = {}
    for spec in specs:
        dest = artifact_local_path(spec, cache_dir=cache_dir)
        if not dest.exists():
            raise ModelStoreError(
                f"Lokalni model '{spec.filename}' nije pronađen u '{dest}'. "
                "Pokrenite 'python -m prolaz prepare-models' dok postoji mrežna veza."
            )
        entry = lock_artifacts.get(spec.artifact_id, {})
        sha, size = verify_cached_artifact(
            spec,
            dest,
            expected_sha256=entry.get("sha256"),
            expected_size=entry.get("size_bytes"),
        )
        resolved[spec.role] = PreparedArtifact(
            artifact_id=spec.artifact_id,
            model_name=spec.model_name,
            role=spec.role,
            local_path=dest,
            sha256=sha,
            size_bytes=size,
            from_cache=True,
            source_url=spec.source_url,
        )
    return resolved


def prepare_profile_models(
    profile_name: str = "balanced",
    *,
    cache_dir: Path | None = None,
    lock_path: Path | None = None,
    update_lock: bool = True,
    force: bool = False,
) -> list[PreparedArtifact]:
    specs = artifacts_for_profile(profile_name)
    return prepare_artifacts(
        specs,
        cache_dir=cache_dir,
        lock_path=lock_path,
        update_lock=update_lock,
        force=force,
    )


def list_registered_artifact_ids() -> list[str]:
    return sorted(ARTIFACTS.keys())
