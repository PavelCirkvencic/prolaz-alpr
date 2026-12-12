"""Validacija slika, anotacija tablica i curenja identiteta između splitova (DATAIO-003..005)."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from prolaz.domain.normalization import normalize_plate
from prolaz.domain.profiles import PROFILES
from prolaz.evaluation.manifest import (
    ManifestError,
    ManifestSample,
    read_manifest_jsonl,
    resolve_safe_dataset_path,
)


@dataclass(frozen=True)
class ValidationIssue:
    sample_id: str | None
    line_no: int | None
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    manifest_path: str
    manifest_sha256: str | None
    valid: bool
    sample_count: int
    group_count: int
    negative_count: int
    reviewed_count: int
    by_origin: dict[str, int]
    by_split: dict[str, int]
    by_primary_condition: dict[str, int]
    by_condition_tag: dict[str, int]
    license_refs: list[str]
    issues: list[ValidationIssue]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["error_count"] = len(self.issues)
        return d


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_corners_clockwise_or_valid(
    corners: tuple[tuple[float, float], ...],
    width: int,
    height: int,
) -> str | None:
    if len(corners) != 4:
        return "Kutovi moraju sadržavati točno 4 točke."
    for x, y in corners:
        if not (0.0 <= x <= width and 0.0 <= y <= height):
            return f"Kut ({x}, {y}) izlazi izvan granica slike {width}x{height}."
    # Provjeri da površina poligona (shoelace) nije nula
    area2 = 0.0
    for i in range(4):
        x1, y1 = corners[i]
        x2, y2 = corners[(i + 1) % 4]
        area2 += x1 * y2 - x2 * y1
    if abs(area2) < 1e-3:
        return "Četiri kuta tablice su kolinearna (površina je 0)."
    return None


def validate_samples_list(
    samples: list[ManifestSample],
    *,
    dataset_root: Path,
    check_files: bool = True,
    extra_split_samples: list[ManifestSample] | None = None,
) -> list[ValidationIssue]:
    """Provjerava sve uzorke: datoteke/hash/dimenzije, anotacije i split leakage."""
    issues: list[ValidationIssue] = []
    seen_ids: dict[str, int] = {}
    seen_hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)  # sha -> [(sample_id, split)]

    for idx, s in enumerate(samples, start=1):
        # 1. Jedinstveni sample_id
        if s.sample_id in seen_ids:
            issues.append(
                ValidationIssue(
                    s.sample_id,
                    idx,
                    "DUPLICATE_SAMPLE_ID",
                    f"Duplicirani sample_id '{s.sample_id}' (prvi put u retku {seen_ids[s.sample_id]}).",
                )
            )
        else:
            seen_ids[s.sample_id] = idx

        if s.profile not in PROFILES:
            issues.append(
                ValidationIssue(s.sample_id, idx, "UNKNOWN_PROFILE", f"Nepoznat profil '{s.profile}'.")
            )

        if s.primary_condition not in s.conditions:
            issues.append(
                ValidationIssue(
                    s.sample_id,
                    idx,
                    "PRIMARY_CONDITION_NOT_IN_CONDITIONS",
                    f"primary_condition '{s.primary_condition}' mora biti prisutan u conditions {list(s.conditions)}.",
                )
            )

        # 2. Provjera datoteke, SHA-256 i dekodiranja slike (DATAIO-003)
        img_w, img_h = s.width, s.height
        if check_files:
            try:
                img_path = resolve_safe_dataset_path(dataset_root, s.relative_path, line_no=idx)
            except ManifestError as exc:
                issues.append(ValidationIssue(s.sample_id, idx, "UNSAFE_PATH", str(exc)))
                continue

            if not img_path.exists():
                issues.append(
                    ValidationIssue(
                        s.sample_id,
                        idx,
                        "MISSING_IMAGE_FILE",
                        f"Slikovna datoteka ne postoji: '{s.relative_path}'.",
                    )
                )
            else:
                actual_sha = _sha256_file(img_path)
                if actual_sha.lower() != s.image_sha256.lower():
                    issues.append(
                        ValidationIssue(
                            s.sample_id,
                            idx,
                            "IMAGE_SHA256_MISMATCH",
                            f"SHA-256 nepodudaranje za '{s.relative_path}': očekivano {s.image_sha256}, stvarno {actual_sha}.",
                        )
                    )
                seen_hashes[actual_sha].append((s.sample_id, s.split))

                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img is None or img.size == 0 or img.dtype != np.uint8 or img.ndim != 3:
                    issues.append(
                        ValidationIssue(
                            s.sample_id,
                            idx,
                            "UNREADABLE_IMAGE",
                            f"Sliku '{s.relative_path}' nije moguće dekodirati kao uint8 BGR.",
                        )
                    )
                else:
                    actual_h, actual_w = int(img.shape[0]), int(img.shape[1])
                    if actual_w != s.width or actual_h != s.height:
                        issues.append(
                            ValidationIssue(
                                s.sample_id,
                                idx,
                                "IMAGE_DIMENSION_MISMATCH",
                                f"Deklarirane dimenzije {s.width}x{s.height} ne odgovaraju stvarnim {actual_w}x{actual_h}.",
                            )
                        )
                    img_w, img_h = actual_w, actual_h
        else:
            seen_hashes[s.image_sha256.lower()].append((s.sample_id, s.split))

        # 3. Provjera anotacija tablica (DATAIO-004); plates=() je valjana negativna slika!
        for p_idx, pl in enumerate(s.plates):
            x1, y1, x2, y2 = pl.bbox_xyxy
            if not (0 <= x1 < x2 <= img_w and 0 <= y1 < y2 <= img_h):
                issues.append(
                    ValidationIssue(
                        s.sample_id,
                        idx,
                        "INVALID_BBOX",
                        f"plates[{p_idx}].bbox_xyxy={pl.bbox_xyxy} nije unutar [0,{img_w}]x[0,{img_h}] s pozitivnom površinom.",
                    )
                )
            if not (0.0 <= pl.occluded_fraction <= 1.0):
                issues.append(
                    ValidationIssue(
                        s.sample_id,
                        idx,
                        "INVALID_OCCLUDED_FRACTION",
                        f"plates[{p_idx}].occluded_fraction={pl.occluded_fraction} izvan [0, 1].",
                    )
                )
            if pl.corners_xy is not None:
                c_err = _check_corners_clockwise_or_valid(pl.corners_xy, img_w, img_h)
                if c_err is not None:
                    issues.append(
                        ValidationIssue(s.sample_id, idx, "INVALID_CORNERS", f"plates[{p_idx}]: {c_err}")
                    )

            if pl.readable:
                if not pl.text_raw and not pl.text_key:
                    issues.append(
                        ValidationIssue(
                            s.sample_id,
                            idx,
                            "READABLE_MISSING_GT_TEXT",
                            f"plates[{p_idx}] je označen readable=true, ali nema GT tekst.",
                        )
                    )
                elif s.profile in PROFILES:
                    raw_for_norm = pl.text_raw if pl.text_raw is not None else pl.text_key
                    norm = normalize_plate(raw_for_norm, profile=s.profile)
                    if not norm.valid or norm.normalized_key is None:
                        issues.append(
                            ValidationIssue(
                                s.sample_id,
                                idx,
                                "UNSUPPORTED_GT_TEXT",
                                f"plates[{p_idx}] tekst '{raw_for_norm}' nije valjan za profil {s.profile} ({norm.reason}).",
                            )
                        )
                    elif pl.text_key is not None and pl.text_key != norm.normalized_key:
                        issues.append(
                            ValidationIssue(
                                s.sample_id,
                                idx,
                                "GT_KEY_MISMATCH",
                                f"plates[{p_idx}].text_key='{pl.text_key}' ne odgovara normalizaciji '{norm.normalized_key}'.",
                            )
                        )

    # 4. Provjera duplikata slika unutar istog manifesta (ne-sintetski duplikati)
    for sha, entries in seen_hashes.items():
        if len(entries) > 1:
            ids = [sid for sid, _ in entries]
            splits = {sp for _, sp in entries}
            code = "CROSS_SPLIT_IMAGE_LEAKAGE" if len(splits) > 1 else "DUPLICATE_IMAGE_HASH"
            issues.append(
                ValidationIssue(
                    ids[0],
                    None,
                    code,
                    f"Isti SHA-256 ({sha[:12]}…) pojavljuje se u više uzoraka: {ids} (splitovi: {sorted(splits)}).",
                )
            )

    # 5. Provjera curenja identiteta između splitova (DATAIO-005): hash, group_id, normalizirani tekst i parent_id
    combined = list(samples) + list(extra_split_samples or [])
    by_sample_id: dict[str, ManifestSample] = {s.sample_id: s for s in combined}
    group_splits: dict[str, set[str]] = defaultdict(set)
    group_samples: dict[str, list[str]] = defaultdict(list)
    plate_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    plate_samples: dict[tuple[str, str], list[str]] = defaultdict(list)
    hash_splits: dict[str, set[str]] = defaultdict(set)
    hash_samples: dict[str, list[str]] = defaultdict(list)

    for s in combined:
        group_splits[s.group_id].add(s.split)
        group_samples[s.group_id].append(s.sample_id)
        hash_splits[s.image_sha256.lower()].add(s.split)
        hash_samples[s.image_sha256.lower()].append(s.sample_id)
        for pl in s.plates:
            key = pl.text_key
            if key is None and pl.text_raw and s.profile in PROFILES:
                n = normalize_plate(pl.text_raw, profile=s.profile)
                key = n.normalized_key
            if key:
                plate_splits[(s.profile, key)].add(s.split)
                plate_samples[(s.profile, key)].append(s.sample_id)

        # Izvedenica mora ostati u istom splitu kao i roditelj (parent_id)
        if s.parent_id is not None and s.parent_id in by_sample_id:
            parent = by_sample_id[s.parent_id]
            if parent.split != s.split:
                issues.append(
                    ValidationIssue(
                        s.sample_id,
                        None,
                        "PARENT_SPLIT_MISMATCH",
                        f"Izvedenica '{s.sample_id}' (split={s.split}) ne pripada istom splitu kao roditelj '{parent.sample_id}' (split={parent.split}).",
                    )
                )

    for grp, splits in group_splits.items():
        if len(splits) > 1:
            issues.append(
                ValidationIssue(
                    group_samples[grp][0],
                    None,
                    "CROSS_SPLIT_GROUP_LEAKAGE",
                    f"Skupina '{grp}' curi kroz više splitova {sorted(splits)}: {group_samples[grp]}.",
                )
            )

    for (prof, pkey), splits in plate_splits.items():
        if len(splits) > 1:
            issues.append(
                ValidationIssue(
                    plate_samples[(prof, pkey)][0],
                    None,
                    "CROSS_SPLIT_PLATE_LEAKAGE",
                    f"Normalizirana oznaka '{pkey}' ({prof}) curi kroz više splitova {sorted(splits)}: {plate_samples[(prof, pkey)]}.",
                )
            )

    if extra_split_samples:
        for sha, splits in hash_splits.items():
            if len(splits) > 1:
                issues.append(
                    ValidationIssue(
                        hash_samples[sha][0],
                        None,
                        "CROSS_SPLIT_IMAGE_LEAKAGE",
                        f"Slika SHA-256 {sha[:12]}… curi kroz splitove {sorted(splits)}: {hash_samples[sha]}.",
                    )
                )

    return issues


def validate_manifest(
    manifest_path: Path | str,
    *,
    dataset_root: Path | str,
    cross_manifest_paths: list[Path | str] | None = None,
    check_files: bool = True,
) -> ValidationReport:
    """Potpuna validacija jednog JSONL manifesta (i opcionalne provjere curenja prema drugim manifestima)."""
    mpath = Path(manifest_path).expanduser().resolve()
    root = Path(dataset_root).expanduser().resolve()

    if not mpath.exists():
        return ValidationReport(
            manifest_path=str(mpath),
            manifest_sha256=None,
            valid=False,
            sample_count=0,
            group_count=0,
            negative_count=0,
            reviewed_count=0,
            by_origin={},
            by_split={},
            by_primary_condition={},
            by_condition_tag={},
            license_refs=[],
            issues=[ValidationIssue(None, None, "MANIFEST_NOT_FOUND", f"Manifest ne postoji: '{mpath}'.")],
        )

    m_sha = _sha256_file(mpath)
    try:
        samples = read_manifest_jsonl(mpath, dataset_root=root)
    except ManifestError as exc:
        return ValidationReport(
            manifest_path=str(mpath),
            manifest_sha256=m_sha,
            valid=False,
            sample_count=0,
            group_count=0,
            negative_count=0,
            reviewed_count=0,
            by_origin={},
            by_split={},
            by_primary_condition={},
            by_condition_tag={},
            license_refs=[],
            issues=[ValidationIssue(None, None, "MANIFEST_PARSE_ERROR", str(exc))],
        )

    extra: list[ManifestSample] = []
    for extra_path in cross_manifest_paths or []:
        ep = Path(extra_path).expanduser().resolve()
        if ep.exists() and ep != mpath:
            extra.extend(read_manifest_jsonl(ep, dataset_root=root))

    issues = validate_samples_list(
        samples,
        dataset_root=root,
        check_files=check_files,
        extra_split_samples=extra,
    )

    by_origin = dict(Counter(s.origin_type for s in samples))
    by_split = dict(Counter(s.split for s in samples))
    by_primary = dict(Counter(s.primary_condition for s in samples))
    by_tag = dict(Counter(c for s in samples for c in s.conditions))
    groups = {s.group_id for s in samples}
    negatives = sum(1 for s in samples if len(s.plates) == 0)
    reviewed = sum(1 for s in samples if s.annotation_reviewed)
    licenses = sorted({s.license_ref for s in samples})

    return ValidationReport(
        manifest_path=str(mpath),
        manifest_sha256=m_sha,
        valid=len(issues) == 0,
        sample_count=len(samples),
        group_count=len(groups),
        negative_count=negatives,
        reviewed_count=reviewed,
        by_origin=by_origin,
        by_split=by_split,
        by_primary_condition=by_primary,
        by_condition_tag=by_tag,
        license_refs=licenses,
        issues=issues,
    )
