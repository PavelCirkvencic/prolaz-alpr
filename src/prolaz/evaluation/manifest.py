"""Verzionirana shema i strogi čitač/pisač JSONL manifesta slika i video epizoda (DATAIO-001, 002, EVAL-016)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA_VERSION = 1
ALLOWED_ORIGIN_TYPES = frozenset({"real_photo", "screen_capture", "synthetic"})
ALLOWED_SPLITS = frozenset({"dev", "test", "val", "train", "unassigned"})
ALLOWED_DIRECTIONS = frozenset({"ENTRY", "EXIT"})


class ManifestError(ValueError):
    """Greška parsiranja ili sigurnosti putanje JSONL manifesta (s brojem retka)."""


@dataclass(frozen=True)
class PlateAnnotation:
    """Jedna ground-truth anotacija tablice u slici (SDD §19.5)."""

    text_raw: str | None
    text_key: str | None
    bbox_xyxy: tuple[int, int, int, int]
    corners_xy: tuple[tuple[float, float], ...] | None = None
    readable: bool = True
    occluded_fraction: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text_raw": self.text_raw,
            "text_key": self.text_key,
            "bbox_xyxy": list(self.bbox_xyxy),
            "corners_xy": [list(pt) for pt in self.corners_xy] if self.corners_xy is not None else None,
            "readable": self.readable,
            "occluded_fraction": self.occluded_fraction,
        }


@dataclass(frozen=True)
class ManifestSample:
    """Jedan redak slikovnog JSONL manifesta (SDD §19.5). Negativne slike imaju plates=()."""

    schema_version: int
    sample_id: str
    relative_path: str
    image_sha256: str
    source: str
    origin_type: str  # real_photo | screen_capture | synthetic
    split: str        # dev | test | ...
    group_id: str
    profile: str      # HR_DEMO | LATIN_GENERAL
    conditions: tuple[str, ...]
    primary_condition: str
    width: int
    height: int
    plates: tuple[PlateAnnotation, ...]
    parent_id: str | None = None
    transform: dict[str, Any] | None = None
    license_ref: str = "unknown"
    annotation_reviewed: bool = False
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["conditions"] = list(self.conditions)
        d["plates"] = [p.to_dict() for p in self.plates]
        return d


@dataclass(frozen=True)
class VideoEpisodeSample:
    """Jedna video epizoda za usporedbu single-frame vs vremenski konsenzus (EVAL-016)."""

    schema_version: int
    episode_id: str
    video_relative_path: str
    video_sha256: str
    start_ms: int
    end_ms: int
    gt_plate_key: str | None
    profile: str
    direction: str          # ENTRY | EXIT
    expected_allowed: bool  # definira policy scenarij — NIKADA ulaz OCR-u!
    expected_status: str    # ALLOWED | UNKNOWN | BLOCKED | EXPIRED | NO_PLATE
    group_id: str
    origin_type: str = "screen_capture"
    conditions: tuple[str, ...] = ()
    license_ref: str = "own-demo-images"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["conditions"] = list(self.conditions)
        return d


def resolve_safe_dataset_path(dataset_root: Path, relative_path: str, *, line_no: int = 0) -> Path:
    """Sigurno spaja relative_path s dataset_root i strogo odbija path traversal ili apsolutne putanje."""
    prefix = f"Redak {line_no}: " if line_no > 0 else ""
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ManifestError(f"{prefix}relative_path mora biti ne-prazan string.")
    rel = Path(relative_path)
    if rel.is_absolute():
        raise ManifestError(f"{prefix}Nedopuštena apsolutna putanja: '{relative_path}'.")
    if ".." in rel.parts:
        raise ManifestError(f"{prefix}Otkriven path traversal ('..') u putanji: '{relative_path}'.")

    root_resolved = dataset_root.expanduser().resolve()
    target = (root_resolved / rel).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise ManifestError(
            f"{prefix}Putanja '{relative_path}' izlazi izvan deklariranog dataset_root '{root_resolved}'."
        ) from exc
    return target


def _req_str(obj: dict[str, Any], key: str, line_no: int) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ManifestError(f"Redak {line_no}: polje '{key}' mora biti ne-prazan string.")
    return val


def _req_int(obj: dict[str, Any], key: str, line_no: int) -> int:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ManifestError(f"Redak {line_no}: polje '{key}' mora biti cijeli broj.")
    return val


def _parse_plate(raw: Any, line_no: int, idx: int) -> PlateAnnotation:
    if not isinstance(raw, dict):
        raise ManifestError(f"Redak {line_no}: plates[{idx}] mora biti JSON objekt.")

    bbox = raw.get("bbox_xyxy")
    if (
        not isinstance(bbox, list)
        or len(bbox) != 4
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bbox)
    ):
        raise ManifestError(f"Redak {line_no}: plates[{idx}].bbox_xyxy mora biti lista od 4 broja.")
    bbox_t = (int(round(bbox[0])), int(round(bbox[1])), int(round(bbox[2])), int(round(bbox[3])))

    corners_raw = raw.get("corners_xy")
    corners_t: tuple[tuple[float, float], ...] | None = None
    if corners_raw is not None:
        if not isinstance(corners_raw, list) or len(corners_raw) != 4:
            raise ManifestError(f"Redak {line_no}: plates[{idx}].corners_xy mora biti null ili 4 točke [x, y].")
        pts: list[tuple[float, float]] = []
        for pt in corners_raw:
            if (
                not isinstance(pt, list)
                or len(pt) != 2
                or any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in pt)
            ):
                raise ManifestError(f"Redak {line_no}: neispravna točka u plates[{idx}].corners_xy.")
            pts.append((float(pt[0]), float(pt[1])))
        corners_t = tuple(pts)

    readable = raw.get("readable", True)
    if not isinstance(readable, bool):
        raise ManifestError(f"Redak {line_no}: plates[{idx}].readable mora biti bool.")

    occ = raw.get("occluded_fraction", 0.0)
    if isinstance(occ, bool) or not isinstance(occ, (int, float)):
        raise ManifestError(f"Redak {line_no}: plates[{idx}].occluded_fraction mora biti broj.")

    text_raw = raw.get("text_raw")
    text_key = raw.get("text_key")
    if text_raw is not None and not isinstance(text_raw, str):
        raise ManifestError(f"Redak {line_no}: plates[{idx}].text_raw mora biti string ili null.")
    if text_key is not None and not isinstance(text_key, str):
        raise ManifestError(f"Redak {line_no}: plates[{idx}].text_key mora biti string ili null.")

    return PlateAnnotation(
        text_raw=text_raw,
        text_key=text_key,
        bbox_xyxy=bbox_t,
        corners_xy=corners_t,
        readable=readable,
        occluded_fraction=float(occ),
    )


def parse_manifest_line(line: str, line_no: int, *, dataset_root: Path | None = None) -> ManifestSample:
    """Parsira i provjerava tipove jednog retka slikovnog JSONL manifesta."""
    if not line.strip():
        raise ManifestError(f"Redak {line_no}: prazan redak nije dopušten u strogom JSONL manifestu.")
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"Redak {line_no}: neispravan JSON ({exc}).") from exc

    if not isinstance(obj, dict):
        raise ManifestError(f"Redak {line_no}: svaki redak mora biti JSON objekt.")

    schema_ver = _req_int(obj, "schema_version", line_no)
    if schema_ver != MANIFEST_SCHEMA_VERSION:
        raise ManifestError(
            f"Redak {line_no}: nepodržana schema_version={schema_ver} (očekivano {MANIFEST_SCHEMA_VERSION})."
        )

    sample_id = _req_str(obj, "sample_id", line_no)
    relative_path = _req_str(obj, "relative_path", line_no)
    if dataset_root is not None:
        resolve_safe_dataset_path(dataset_root, relative_path, line_no=line_no)
    else:
        rel = Path(relative_path)
        if rel.is_absolute() or ".." in rel.parts:
            raise ManifestError(f"Redak {line_no}: nedopuštena putanja '{relative_path}'.")

    image_sha256 = _req_str(obj, "image_sha256", line_no)
    source = _req_str(obj, "source", line_no)
    origin_type = _req_str(obj, "origin_type", line_no)
    if origin_type not in ALLOWED_ORIGIN_TYPES:
        raise ManifestError(
            f"Redak {line_no}: nepoznat origin_type '{origin_type}' (dopušteno: {sorted(ALLOWED_ORIGIN_TYPES)})."
        )
    split = _req_str(obj, "split", line_no)
    if split not in ALLOWED_SPLITS:
        raise ManifestError(
            f"Redak {line_no}: nepoznat split '{split}' (dopušteno: {sorted(ALLOWED_SPLITS)})."
        )
    group_id = _req_str(obj, "group_id", line_no)
    profile = _req_str(obj, "profile", line_no)

    conds = obj.get("conditions")
    if not isinstance(conds, list) or not all(isinstance(c, str) and c.strip() for c in conds):
        raise ManifestError(f"Redak {line_no}: polje 'conditions' mora biti lista ne-praznih stringova.")
    primary_condition = _req_str(obj, "primary_condition", line_no)

    width = _req_int(obj, "width", line_no)
    height = _req_int(obj, "height", line_no)
    if width <= 0 or height <= 0:
        raise ManifestError(f"Redak {line_no}: width i height moraju biti pozitivni ({width}x{height}).")

    plates_raw = obj.get("plates")
    if not isinstance(plates_raw, list):
        raise ManifestError(f"Redak {line_no}: polje 'plates' mora biti lista (prazna za negativnu sliku).")
    plates = tuple(_parse_plate(p, line_no, i) for i, p in enumerate(plates_raw))

    parent_id = obj.get("parent_id")
    if parent_id is not None and not isinstance(parent_id, str):
        raise ManifestError(f"Redak {line_no}: 'parent_id' mora biti string ili null.")
    transform = obj.get("transform")
    if transform is not None and not isinstance(transform, dict):
        raise ManifestError(f"Redak {line_no}: 'transform' mora biti objekt ili null.")
    license_ref = _req_str(obj, "license_ref", line_no)
    reviewed = obj.get("annotation_reviewed", False)
    if not isinstance(reviewed, bool):
        raise ManifestError(f"Redak {line_no}: 'annotation_reviewed' mora biti bool.")
    provenance = obj.get("provenance") or {}
    if not isinstance(provenance, dict):
        raise ManifestError(f"Redak {line_no}: 'provenance' mora biti JSON objekt.")

    return ManifestSample(
        schema_version=schema_ver,
        sample_id=sample_id,
        relative_path=relative_path,
        image_sha256=image_sha256,
        source=source,
        origin_type=origin_type,
        split=split,
        group_id=group_id,
        profile=profile,
        conditions=tuple(conds),
        primary_condition=primary_condition,
        width=width,
        height=height,
        plates=plates,
        parent_id=parent_id,
        transform=transform,
        license_ref=license_ref,
        annotation_reviewed=reviewed,
        provenance=provenance,
    )


def read_manifest_jsonl(
    manifest_path: Path | str,
    *,
    dataset_root: Path | str | None = None,
) -> list[ManifestSample]:
    """Strogo čita sve retke JSONL manifesta (ne preskače tiho prazne ni neispravne retke)."""
    path = Path(manifest_path).expanduser().resolve()
    if not path.exists():
        raise ManifestError(f"Manifest ne postoji: '{path}'.")
    root = Path(dataset_root).expanduser().resolve() if dataset_root is not None else None
    raw_text = path.read_text(encoding="utf-8")
    if not raw_text:
        raise ManifestError(f"Manifest '{path}' je prazan.")
    lines = raw_text.splitlines()
    return [parse_manifest_line(line, idx, dataset_root=root) for idx, line in enumerate(lines, start=1)]


def write_manifest_jsonl(samples: list[ManifestSample], output_path: Path | str) -> Path:
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(s.to_dict(), ensure_ascii=False) for s in samples]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def read_video_episodes_jsonl(
    manifest_path: Path | str,
    *,
    dataset_root: Path | str | None = None,
) -> list[VideoEpisodeSample]:
    """Strogo čita JSONL manifest video epizoda (EVAL-016)."""
    path = Path(manifest_path).expanduser().resolve()
    if not path.exists():
        raise ManifestError(f"Video manifest ne postoji: '{path}'.")
    root = Path(dataset_root).expanduser().resolve() if dataset_root is not None else None
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ManifestError(f"Video manifest '{path}' je prazan.")

    episodes: list[VideoEpisodeSample] = []
    seen_ids: set[str] = set()
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            raise ManifestError(f"Redak {line_no}: prazan redak nije dopušten u video manifestu.")
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"Redak {line_no}: neispravan JSON ({exc}).") from exc
        if not isinstance(obj, dict):
            raise ManifestError(f"Redak {line_no}: redak mora biti JSON objekt.")

        ep_id = _req_str(obj, "episode_id", line_no)
        if ep_id in seen_ids:
            raise ManifestError(f"Redak {line_no}: duplicirani episode_id '{ep_id}'.")
        seen_ids.add(ep_id)

        vpath = _req_str(obj, "video_relative_path", line_no)
        if root is not None:
            resolve_safe_dataset_path(root, vpath, line_no=line_no)
        start_ms = _req_int(obj, "start_ms", line_no)
        end_ms = _req_int(obj, "end_ms", line_no)
        if start_ms < 0 or end_ms <= start_ms:
            raise ManifestError(f"Redak {line_no}: neispravan raspon epizode [{start_ms}, {end_ms}].")
        direction = _req_str(obj, "direction", line_no)
        if direction not in ALLOWED_DIRECTIONS:
            raise ManifestError(f"Redak {line_no}: nepoznat direction '{direction}'.")
        expected_allowed = obj.get("expected_allowed")
        if not isinstance(expected_allowed, bool):
            raise ManifestError(f"Redak {line_no}: expected_allowed mora biti bool.")

        episodes.append(
            VideoEpisodeSample(
                schema_version=_req_int(obj, "schema_version", line_no),
                episode_id=ep_id,
                video_relative_path=vpath,
                video_sha256=_req_str(obj, "video_sha256", line_no),
                start_ms=start_ms,
                end_ms=end_ms,
                gt_plate_key=obj.get("gt_plate_key"),
                profile=_req_str(obj, "profile", line_no),
                direction=direction,
                expected_allowed=expected_allowed,
                expected_status=_req_str(obj, "expected_status", line_no),
                group_id=_req_str(obj, "group_id", line_no),
                origin_type=str(obj.get("origin_type", "screen_capture")),
                conditions=tuple(obj.get("conditions", ())),
                license_ref=str(obj.get("license_ref", "own-demo-images")),
                notes=str(obj.get("notes", "")),
            )
        )
    return episodes
