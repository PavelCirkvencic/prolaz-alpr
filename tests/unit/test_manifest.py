"""Jedinični testovi manifesta, validatora, importera i kontaktnog lista (DATAIO-001..011)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from prolaz.evaluation.manifest import (
    MANIFEST_SCHEMA_VERSION,
    ManifestError,
    ManifestSample,
    PlateAnnotation,
    read_manifest_jsonl,
    write_manifest_jsonl,
)
from prolaz.evaluation.validation import validate_manifest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from make_contact_sheet import make_contact_sheet  # noqa: E402
from prepare_dataset import (  # noqa: E402
    import_generic_annotations,
    import_rodosol_directory,
    select_deterministic_splits,
)


def _save_png(path: Path, w: int = 200, h: int = 120, fill: int = 100) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((h, w, 3), fill, dtype=np.uint8)
    # Različit piksel za jedinstven SHA-256
    arr[0, 0] = (fill % 255, (fill * 3) % 255, (fill * 7) % 255)
    assert cv2.imwrite(str(path), arr)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sample(
    sid: str,
    rel: str,
    sha: str,
    *,
    split: str = "dev",
    group: str = "g1",
    profile: str = "HR_DEMO",
    text: str | None = "ZG 1234 AB",
    key: str | None = "ZG1234AB",
    bbox: tuple[int, int, int, int] = (20, 30, 160, 80),
    negative: bool = False,
    parent_id: str | None = None,
    origin_type: str = "screen_capture",
    w: int = 200,
    h: int = 120,
) -> ManifestSample:
    plates = () if negative else (PlateAnnotation(text_raw=text, text_key=key, bbox_xyxy=bbox, readable=True),)
    return ManifestSample(
        schema_version=MANIFEST_SCHEMA_VERSION,
        sample_id=sid,
        relative_path=rel,
        image_sha256=sha,
        source="unit_fixture",
        origin_type=origin_type,
        split=split,
        group_id=group,
        profile=profile,
        conditions=("good_light",),
        primary_condition="good_light",
        width=w,
        height=h,
        plates=plates,
        parent_id=parent_id,
        license_ref="own-demo-images",
        annotation_reviewed=True,
    )


def test_strict_reader_rejects_traversal_and_malformed_lines(tmp_path: Path) -> None:
    mpath = tmp_path / "bad.jsonl"
    mpath.write_text('{"schema_version": 1, "sample_id": "s1", "relative_path": "../secret.png"}\n', encoding="utf-8")
    with pytest.raises(ManifestError, match="Redak 1.*traversal"):
        read_manifest_jsonl(mpath, dataset_root=tmp_path)

    mpath2 = tmp_path / "empty_line.jsonl"
    mpath2.write_text("\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="Redak 1.*prazan redak"):
        read_manifest_jsonl(mpath2, dataset_root=tmp_path)


def test_validator_catches_errors_and_accepts_valid_with_negative(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    s1_sha = _save_png(root / "img1.png", fill=10)
    s2_sha = _save_png(root / "img2_neg.png", fill=20)
    s3_sha = _save_png(root / "img3.png", fill=30)

    # 1. Valjani manifest (1 pozitivna + 1 negativna) + CLI provjera
    valid_m = tmp_path / "valid.jsonl"
    write_manifest_jsonl(
        [
            _sample("p1", "img1.png", s1_sha, split="dev", group="g1"),
            _sample("n1", "img2_neg.png", s2_sha, split="dev", group="g_neg", negative=True),
        ],
        valid_m,
    )
    rep = validate_manifest(valid_m, dataset_root=root)
    assert rep.valid is True
    assert rep.sample_count == 2 and rep.negative_count == 1 and rep.group_count == 2

    cli_ok = subprocess.run(
        [sys.executable, "-m", "prolaz", "validate-manifest", "--manifest", str(valid_m), "--dataset-root", str(root), "--json"],
        capture_output=True, text=True, check=False,
    )
    assert cli_ok.returncode == 0, cli_ok.stderr
    assert json.loads(cli_ok.stdout)["valid"] is True

    # 2. Kontaktni list za ručni pregled
    sheet_path = make_contact_sheet(
        read_manifest_jsonl(valid_m, dataset_root=root),
        dataset_root=root,
        output_path=tmp_path / "contact.png",
    )
    assert sheet_path.exists() and sheet_path.stat().st_size > 500

    # 3. Nevaljani manifest: dupli ID, krivi bbox, krive dimenzije, nepodržani GT (ČK), split leakage iste oznake!
    bad_m = tmp_path / "bad.jsonl"
    write_manifest_jsonl(
        [
            _sample("dup", "img1.png", s1_sha, split="dev", group="g1", text="ZG 1234 AB", key="ZG1234AB"),
            _sample("dup", "img3.png", s3_sha, split="test", group="g2", text="zg1234-ab", key="ZG1234AB", bbox=(0, 0, 500, 100), w=999),
            _sample("bad_gt", "img2_neg.png", s2_sha, split="dev", group="g3", text="ČK123AB", key="ČK123AB"),
        ],
        bad_m,
    )
    rep_bad = validate_manifest(bad_m, dataset_root=root)
    assert rep_bad.valid is False
    codes = {i.code for i in rep_bad.issues}
    assert "DUPLICATE_SAMPLE_ID" in codes
    assert "IMAGE_DIMENSION_MISMATCH" in codes
    assert "INVALID_BBOX" in codes
    assert "UNSUPPORTED_GT_TEXT" in codes
    assert "CROSS_SPLIT_PLATE_LEAKAGE" in codes

    # CLI vraća nenulti exit code za nevaljani manifest!
    cli_bad = subprocess.run(
        [sys.executable, "-m", "prolaz", "validate-manifest", "--manifest", str(bad_m), "--dataset-root", str(root)],
        capture_output=True, text=True, check=False,
    )
    assert cli_bad.returncode != 0


def test_rodosol_generic_importers_and_deterministic_group_selection(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    rodo = root / "rodosol"
    split_lines = []
    # 4 auta u validation, 4 auta u testing + 1 motocikl (mora biti odvojen!)
    for idx, (sp, plate) in enumerate(
        [
            ("validation", "ABC1234"),
            ("validation", "DEF5678"),
            ("validation", "GHI9012"),
            ("validation", "JKL3456"),
            ("testing", "MNO1D23"),
            ("testing", "PQR4E56"),
            ("testing", "STU7F89"),
            ("testing", "VWX0G12"),
        ],
        start=1,
    ):
        img_p = rodo / "images" / "cars-br" / f"img_{idx:03d}.jpg"
        _save_png(img_p, fill=40 + idx * 5)
        img_p.with_suffix(".txt").write_text(
            f"type: car\nplate: {plate}\nlayout: Brazilian\ncorners: 20,30 160,30 160,80 20,80\n",
            encoding="utf-8",
        )
        split_lines.append(f"images/cars-br/img_{idx:03d}.jpg;{sp}")

    moto_p = rodo / "images" / "motorcycles-br" / "moto_001.jpg"
    _save_png(moto_p, fill=190)
    moto_p.with_suffix(".txt").write_text(
        "type: motorcycle\nplate: MOT1234\nlayout: Brazilian\ncorners: 20,30 160,30 160,80 20,80\n",
        encoding="utf-8",
    )
    split_lines.append("images/motorcycles-br/moto_001.jpg;testing")
    (rodo / "split.txt").write_text("\n".join(split_lines) + "\n", encoding="utf-8")

    single, excluded = import_rodosol_directory(rodo, dataset_root=root)
    assert len(single) == 8 and len(excluded) == 1
    assert single[0].provenance["original_text"] == "ABC1234"
    assert single[0].annotation_reviewed is False

    # Deterministički odabir skupina (seed 20261201) daje identične ID-ove pri dva pokretanja
    dev1, test1 = select_deterministic_splits(single, dev_target=3, test_target=3, seed=20261201)
    dev2, test2 = select_deterministic_splits(single, dev_target=3, test_target=3, seed=20261201)
    assert [s.sample_id for s in dev1] == ["real_dev_001", "real_dev_002", "real_dev_003"]
    assert [s.sample_id for s in test1] == ["real_test_001", "real_test_002", "real_test_003"]
    assert [s.relative_path for s in dev1] == [s.relative_path for s in dev2]
    assert [s.relative_path for s in test1] == [s.relative_path for s in test2]
    assert set(s.group_id for s in dev1).isdisjoint(set(s.group_id for s in test1))

    # Generički importer za vlastite snimke
    custom_img = root / "own" / "p1.png"
    _save_png(custom_img, fill=77)
    mapping_p = tmp_path / "map.json"
    mapping_p.write_text(
        json.dumps([
            {
                "sample_id": "own_001",
                "relative_path": "own/p1.png",
                "source": "own_phone_capture",
                "origin_type": "screen_capture",
                "split": "dev",
                "group_id": "phone_id_01",
                "profile": "HR_DEMO",
                "conditions": ["good_light"],
                "plates": [{"text_raw": "ZG 1234-AB", "bbox_xyxy": [20, 30, 160, 80]}],
            }
        ]),
        encoding="utf-8",
    )
    gen = import_generic_annotations(mapping_p, dataset_root=root)
    assert len(gen) == 1 and gen[0].plates[0].text_key == "ZG1234AB" and gen[0].origin_type == "screen_capture"
