#!/usr/bin/env python3
"""Importer izvornih RodoSol/vlastitih anotacija i deterministički odabir skupina (DATAIO-007, 008, 010).

Pravila:
- Nikada ne koristi OCR model za pogađanje ground-truth teksta ni za odabir uzoraka!
- Čuva izvorna polja (split, layout, original file/text) u provenance polju.
- Odvaja jednoredna četverokotačna vozila od motocikala/višerednih tablica.
- Deterministički odabir skupina koristi seed 20261201, poštuje službene splitove i dodjeljuje
  stabilne slotove `real_dev_001`.. i `real_test_001`.. bez curenja grupa.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2

from prolaz.domain.normalization import normalize_plate
from prolaz.evaluation.manifest import (
    MANIFEST_SCHEMA_VERSION,
    ManifestSample,
    PlateAnnotation,
    write_manifest_jsonl,
)

DEFAULT_SELECTION_SEED = 20261201


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_rodosol_label_file(label_path: Path) -> dict[str, Any]:
    """Parsira službenu RodoSol `.txt` datoteku anotacije (type, plate, layout, corners)."""
    data: dict[str, str] = {}
    for raw_line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" not in raw_line:
            continue
        k, v = raw_line.split(":", 1)
        data[k.strip().lower()] = v.strip()

    corners_pts: list[tuple[float, float]] | None = None
    if "corners" in data and data["corners"]:
        pts: list[tuple[float, float]] = []
        for token in data["corners"].split():
            if "," not in token:
                continue
            xs, ys = token.split(",", 1)
            pts.append((float(xs), float(ys)))
        if len(pts) == 4:
            corners_pts = pts

    return {
        "vehicle_type": data.get("type", "").lower(),
        "plate": data.get("plate", ""),
        "layout": data.get("layout", ""),
        "corners": corners_pts,
    }


def _load_rodosol_split_map(split_file: Path | None) -> dict[str, str]:
    """Učitava RodoSol `split.txt` (`<rel_path>;<split>`) ako postoji."""
    mapping: dict[str, str] = {}
    if split_file is None or not split_file.exists():
        return mapping
    for line in split_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or ";" not in line:
            continue
        rel, sp = line.split(";", 1)
        rel_clean = rel.strip().lstrip("./")
        sp_clean = sp.strip().lower()
        if sp_clean == "validation":
            sp_clean = "val"
        elif sp_clean == "testing":
            sp_clean = "test"
        elif sp_clean == "training":
            sp_clean = "train"
        mapping[rel_clean] = sp_clean
    return mapping


def import_rodosol_directory(
    rodosol_root: Path,
    *,
    dataset_root: Path,
    split_file: Path | None = None,
    license_ref: str = "rodosol-alpr-academic-noncommercial",
    include_motorcycles: bool = False,
) -> tuple[list[ManifestSample], list[ManifestSample]]:
    """Uvozi RodoSol slike i anotacije bez poziva OCR-a.

    Vraća `(single_line_car_samples, excluded_non_single_line_samples)`.
    """
    split_map = _load_rodosol_split_map(split_file or (rodosol_root / "split.txt"))
    root_res = dataset_root.expanduser().resolve()
    single_line: list[ManifestSample] = []
    excluded_other: list[ManifestSample] = []

    image_paths = sorted(
        p
        for p in rodosol_root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    for idx, img_path in enumerate(image_paths, start=1):
        label_path = img_path.with_suffix(".txt")
        if not label_path.exists():
            continue

        parsed = parse_rodosol_label_file(label_path)
        corners = parsed["corners"]
        if corners is None:
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            continue
        h, w = int(img.shape[0]), int(img.shape[1])

        xs = [pt[0] for pt in corners]
        ys = [pt[1] for pt in corners]
        x1 = max(0, min(w - 1, int(round(min(xs)))))
        y1 = max(0, min(h - 1, int(round(min(ys)))))
        x2 = max(x1 + 1, min(w, int(round(max(xs)))))
        y2 = max(y1 + 1, min(h, int(round(max(ys)))))

        rel_to_rodosol = str(img_path.resolve().relative_to(rodosol_root.resolve())).replace("\\", "/")
        rel_to_dataset = str(img_path.resolve().relative_to(root_res)).replace("\\", "/")
        raw_split = split_map.get(rel_to_rodosol) or split_map.get(f"images/{rel_to_rodosol}") or "unassigned"
        mapped_split = raw_split if raw_split in {"dev", "test", "val", "train"} else "unassigned"

        raw_plate = parsed["plate"]
        norm = normalize_plate(raw_plate, profile="LATIN_GENERAL")
        group_key = f"rodosol_{norm.normalized_key or img_path.stem}"

        is_motorcycle = (
            "motorcycle" in parsed["vehicle_type"]
            or "motorcycles" in rel_to_rodosol.lower()
            or "moto" in parsed["vehicle_type"]
        )

        sample = ManifestSample(
            schema_version=MANIFEST_SCHEMA_VERSION,
            sample_id=f"rodosol_cand_{idx:05d}",
            relative_path=rel_to_dataset,
            image_sha256=_sha256(img_path),
            source="rodosol_alpr",
            origin_type="real_photo",
            split=mapped_split,
            group_id=group_key,
            profile="LATIN_GENERAL",
            conditions=("unreviewed",),
            primary_condition="unreviewed",
            width=w,
            height=h,
            plates=(
                PlateAnnotation(
                    text_raw=raw_plate,
                    text_key=norm.normalized_key,
                    bbox_xyxy=(x1, y1, x2, y2),
                    corners_xy=tuple(corners),
                    readable=bool(norm.valid),
                    occluded_fraction=0.0,
                ),
            ),
            parent_id=None,
            transform=None,
            license_ref=license_ref,
            annotation_reviewed=False,
            provenance={
                "original_file": rel_to_rodosol,
                "original_split": raw_split,
                "original_text": raw_plate,
                "original_type": parsed["vehicle_type"],
                "original_layout": parsed["layout"],
            },
        )
        if is_motorcycle and not include_motorcycles:
            excluded_other.append(sample)
        else:
            single_line.append(sample)

    return single_line, excluded_other


def import_generic_annotations(
    mapping_json: Path,
    *,
    dataset_root: Path,
) -> list[ManifestSample]:
    """Uvozi vlastite snimke ili odobreni alternativni skup iz eksplicitnog JSON popisa (DATAIO-008).

    Ne glumi RodoSol format i nikada ne koristi OCR izlaz za ground-truth tekst.
    """
    root_res = dataset_root.expanduser().resolve()
    entries = json.loads(mapping_json.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("JSON mapiranje mora biti lista objekata.")

    samples: list[ManifestSample] = []
    for idx, item in enumerate(entries, start=1):
        rel_path = str(item["relative_path"])
        img_path = (root_res / rel_path).resolve()
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise ValueError(f"Slika nije čitljiva: '{img_path}'.")
        h, w = int(img.shape[0]), int(img.shape[1])

        profile = str(item.get("profile", "HR_DEMO"))
        plates: list[PlateAnnotation] = []
        for pl in item.get("plates", []):
            raw_txt = pl.get("text_raw")
            norm = normalize_plate(raw_txt, profile=profile) if raw_txt is not None else None
            plates.append(
                PlateAnnotation(
                    text_raw=raw_txt,
                    text_key=pl.get("text_key") or (norm.normalized_key if norm and norm.valid else None),
                    bbox_xyxy=tuple(int(v) for v in pl["bbox_xyxy"]),  # type: ignore[arg-type]
                    corners_xy=tuple((float(p[0]), float(p[1])) for p in pl["corners_xy"])
                    if pl.get("corners_xy") is not None
                    else None,
                    readable=bool(pl.get("readable", True)),
                    occluded_fraction=float(pl.get("occluded_fraction", 0.0)),
                )
            )

        conds = tuple(item.get("conditions") or [item.get("primary_condition", "good_light")])
        primary = str(item.get("primary_condition") or conds[0])

        samples.append(
            ManifestSample(
                schema_version=MANIFEST_SCHEMA_VERSION,
                sample_id=str(item.get("sample_id") or f"custom_{idx:04d}"),
                relative_path=rel_path,
                image_sha256=_sha256(img_path),
                source=str(item.get("source", "own_capture")),
                origin_type=str(item.get("origin_type", "screen_capture")),
                split=str(item.get("split", "dev")),
                group_id=str(item["group_id"]),
                profile=profile,
                conditions=conds,
                primary_condition=primary,
                width=w,
                height=h,
                plates=tuple(plates),
                parent_id=item.get("parent_id"),
                transform=item.get("transform"),
                license_ref=str(item.get("license_ref", "own-demo-images")),
                annotation_reviewed=bool(item.get("annotation_reviewed", False)),
                provenance=dict(item.get("provenance") or {"importer": "generic_mapping"}),
            )
        )
    return samples


def select_deterministic_splits(
    candidates: list[ManifestSample],
    *,
    dev_target: int = 30,
    test_target: int = 60,
    seed: int = DEFAULT_SELECTION_SEED,
) -> tuple[list[ManifestSample], list[ManifestSample]]:
    """Deterministički grupno bira dev (iz val/dev) i test (iz test) slotove bez curenja grupa (DATAIO-010)."""
    rng = random.Random(seed)

    # Grupiraj po group_id; ako neka grupa postoji u više službenih splitova, dodijeli je samo jednom
    val_groups: dict[str, list[ManifestSample]] = defaultdict(list)
    test_groups: dict[str, list[ManifestSample]] = defaultdict(list)

    for s in candidates:
        if s.split in {"val", "dev"}:
            val_groups[s.group_id].append(s)
        elif s.split == "test":
            test_groups[s.group_id].append(s)

    # Ukloni svaku preklapajuću grupu iz val ako je već u test (test ima prioritet)
    overlap = set(val_groups.keys()) & set(test_groups.keys())
    for grp in overlap:
        del val_groups[grp]

    def _pick_from_pool(
        pool: dict[str, list[ManifestSample]],
        target: int,
        slot_prefix: str,
        split_label: str,
    ) -> list[ManifestSample]:
        group_ids = sorted(pool.keys())
        rng.shuffle(group_ids)
        chosen: list[ManifestSample] = []
        for grp in group_ids:
            if len(chosen) >= target:
                break
            # Iz svake grupe deterministički uzmi prvi sortirani kadar (1 slika po vozilu/grupi za maksimalnu neovisnost)
            grp_items = sorted(pool[grp], key=lambda x: x.relative_path)
            s = grp_items[0]
            slot_idx = len(chosen) + 1
            chosen.append(
                ManifestSample(
                    schema_version=s.schema_version,
                    sample_id=f"{slot_prefix}_{slot_idx:03d}",
                    relative_path=s.relative_path,
                    image_sha256=s.image_sha256,
                    source=s.source,
                    origin_type=s.origin_type,
                    split=split_label,
                    group_id=s.group_id,
                    profile=s.profile,
                    conditions=s.conditions,
                    primary_condition=s.primary_condition,
                    width=s.width,
                    height=s.height,
                    plates=s.plates,
                    parent_id=s.parent_id,
                    transform=s.transform,
                    license_ref=s.license_ref,
                    annotation_reviewed=s.annotation_reviewed,
                    provenance={**s.provenance, "selection_seed": seed},
                )
            )
        return chosen

    dev_selected = _pick_from_pool(val_groups, dev_target, "real_dev", "dev")
    test_selected = _pick_from_pool(test_groups, test_target, "real_test", "test")
    return dev_selected, test_selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Importer anotacija i deterministički odabir splitova.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rodo = sub.add_parser("import-rodosol", help="Uvezi RodoSol anotacije bez OCR-a.")
    p_rodo.add_argument("--rodosol-dir", type=Path, required=True)
    p_rodo.add_argument("--dataset-root", type=Path, required=True)
    p_rodo.add_argument("--output", type=Path, required=True)
    p_rodo.add_argument("--split-file", type=Path, default=None)

    p_gen = sub.add_parser("import-generic", help="Uvezi vlastite ili alternativne anotacije iz JSON-a.")
    p_gen.add_argument("--mapping-json", type=Path, required=True)
    p_gen.add_argument("--dataset-root", type=Path, required=True)
    p_gen.add_argument("--output", type=Path, required=True)

    p_sel = sub.add_parser("select-splits", help="Deterministički odaberi dev/test slotove po grupama.")
    p_sel.add_argument("--candidates", type=Path, required=True)
    p_sel.add_argument("--dataset-root", type=Path, required=True)
    p_sel.add_argument("--dev-out", type=Path, required=True)
    p_sel.add_argument("--test-out", type=Path, required=True)
    p_sel.add_argument("--dev-count", type=int, default=30)
    p_sel.add_argument("--test-count", type=int, default=60)
    p_sel.add_argument("--seed", type=int, default=DEFAULT_SELECTION_SEED)

    args = parser.parse_args(argv)
    if args.cmd == "import-rodosol":
        single, excluded = import_rodosol_directory(
            args.rodosol_dir, dataset_root=args.dataset_root, split_file=args.split_file
        )
        write_manifest_jsonl(single, args.output)
        print(f"Uvezeno {len(single)} jednorednih kandidata (izdvojeno {len(excluded)} motocikala/ostalih).")
        return 0
    if args.cmd == "import-generic":
        samples = import_generic_annotations(args.mapping_json, dataset_root=args.dataset_root)
        write_manifest_jsonl(samples, args.output)
        print(f"Uvezeno {len(samples)} uzoraka u {args.output}.")
        return 0
    if args.cmd == "select-splits":
        from prolaz.evaluation.manifest import read_manifest_jsonl  # noqa: PLC0415

        cands = read_manifest_jsonl(args.candidates, dataset_root=args.dataset_root)
        dev, test = select_deterministic_splits(
            cands, dev_target=args.dev_count, test_target=args.test_count, seed=args.seed
        )
        write_manifest_jsonl(dev, args.dev_out)
        write_manifest_jsonl(test, args.test_out)
        print(f"Odabrano dev={len(dev)} ({args.dev_out}), test={len(test)} ({args.test_out}), seed={args.seed}.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
