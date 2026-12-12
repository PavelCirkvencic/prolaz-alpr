"""Integracijski kraj-do-kraja test evaluacijskog runnera, CLI-a, prekida, grešaka i grafova (EVAL-014..025)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from prolaz.config import load_config
from prolaz.evaluation.manifest import (
    MANIFEST_SCHEMA_VERSION,
    ManifestSample,
    PlateAnnotation,
    write_manifest_jsonl,
)
from prolaz.evaluation.plotting import (
    generate_error_contact_sheet,
    plot_latency_distribution,
    plot_quality_by_condition,
)
from prolaz.evaluation.runner import Evaluator
from prolaz.evaluation.video_runner import evaluate_video_episodes
from prolaz.paths import resource_path
from prolaz.vision.engine import DeterministicFakeEngine
from prolaz.vision.fastalpr_adapter import LocalFastAlprEngine


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_evaluator_real_offline_engine_e2e_oracle_and_plots(tmp_path: Path) -> None:
    ds_root = tmp_path / "skup s razmacima"
    ds_root.mkdir()
    fixture_src = resource_path("tests/fixtures/engine/plate_zg1234ab.png")
    img1 = ds_root / "ok_plate.png"
    shutil.copy2(fixture_src, img1)

    # Negativna slika (prazna siva pozadina bez tablice)
    img_neg = ds_root / "neg_empty.png"
    cv2.imwrite(str(img_neg), np.full((320, 480, 3), 90, dtype=np.uint8))

    manifest_path = ds_root / "mini.jsonl"
    samples = [
        ManifestSample(
            schema_version=MANIFEST_SCHEMA_VERSION,
            sample_id="mini_001",
            relative_path="ok_plate.png",
            image_sha256=_sha(img1),
            source="engine_fixture",
            origin_type="synthetic",
            split="dev",
            group_id="grp_1",
            profile="HR_DEMO",
            conditions=("good_light",),
            primary_condition="good_light",
            width=640,
            height=400,
            plates=(PlateAnnotation("ZG 1234-AB", "ZG1234AB", (138, 165, 502, 243), readable=True),),
            license_ref="own-demo-images",
            annotation_reviewed=True,
        ),
        ManifestSample(
            schema_version=MANIFEST_SCHEMA_VERSION,
            sample_id="mini_neg",
            relative_path="neg_empty.png",
            image_sha256=_sha(img_neg),
            source="engine_fixture",
            origin_type="synthetic",
            split="dev",
            group_id="grp_neg",
            profile="HR_DEMO",
            conditions=("negative_empty",),
            primary_condition="negative_empty",
            width=480,
            height=320,
            plates=(),
            license_ref="own-demo-images",
            annotation_reviewed=True,
        ),
    ]
    write_manifest_jsonl(samples, manifest_path)

    # 1. Stvarni CLI poziv s putanjom s razmacima (image_e2e + grafovi)
    out_e2e = tmp_path / "izlaz s razmakom" / "e2e"
    r_cli = subprocess.run(
        [
            sys.executable, "-m", "prolaz", "evaluate",
            "--manifest", str(manifest_path),
            "--dataset-root", str(ds_root),
            "--output", str(out_e2e),
            "--mode", "image_e2e",
            "--generate-plots",
            "--json",
        ],
        capture_output=True, text=True, check=False,
    )
    assert r_cli.returncode == 0, r_cli.stderr
    assert (out_e2e / "run.json").exists()
    assert (out_e2e / "predictions.jsonl").exists()
    assert (out_e2e / "metrics.json").exists()
    assert (out_e2e / "metrics_by_condition.csv").exists()
    assert (out_e2e / "errors_contact_sheet.png").exists()
    assert (out_e2e / "latency.png").exists() and (out_e2e / "latency.svg").exists()
    assert (out_e2e / "quality_by_condition.png").exists()

    run_json = json.loads((out_e2e / "run.json").read_text(encoding="utf-8"))
    assert run_json["incomplete"] is False
    assert run_json["counts"] == {"expected": 2, "processed": 2, "errors": 0}
    assert run_json["engine"]["is_test_double"] is False
    assert run_json["dataset_root"] == str(ds_root.resolve())
    assert run_json["config"]["vision"]["ocr_model"] == "cct-s-v2-global-model"

    metrics = json.loads((out_e2e / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["overall_all_samples"]["e2e_plate_accuracy"]["exact_matches"] == 1
    assert metrics["overall_all_samples"]["e2e_plate_accuracy"]["total_gt_plates"] == 1

    # 2. Stvarni ocr_oracle režim (označen is_oracle_mode=True)
    cfg = load_config(resource_path("config/defaults.toml"))
    engine = LocalFastAlprEngine(
        detector_model=cfg.vision.detector_model,
        ocr_model=cfg.vision.ocr_model,
        provider="CPUExecutionProvider",
    )
    out_oracle = tmp_path / "oracle_run"
    ev = Evaluator(engine, cfg)
    oracle_res = ev.run(
        manifest_path=manifest_path,
        dataset_root=ds_root,
        output_dir=out_oracle,
        mode="ocr_oracle",
    )
    assert oracle_res.run_info["is_oracle_mode"] is True
    assert oracle_res.metrics["overall_all_samples"]["e2e_plate_accuracy"]["exact_matches"] == 1
    original_run = (out_oracle / "run.json").read_bytes()
    with pytest.raises(ValueError, match="već sadrži pokus"):
        ev.run(manifest_path=manifest_path, dataset_root=ds_root, output_dir=out_oracle)
    assert (out_oracle / "run.json").read_bytes() == original_run


def test_evaluator_accounting_unreadable_image_and_interruption_and_video_replay(tmp_path: Path) -> None:
    ds_root = tmp_path / "acct_ds"
    ds_root.mkdir()
    ok_img = ds_root / "ok.png"
    cv2.imwrite(str(ok_img), np.full((120, 200, 3), 110, dtype=np.uint8))
    corrupt_img = ds_root / "corrupt.png"
    corrupt_img.write_bytes(b"corrupt-not-an-image")
    third_img = ds_root / "third.png"
    cv2.imwrite(str(third_img), np.full((120, 200, 3), 130, dtype=np.uint8))

    mpath = ds_root / "acct.jsonl"
    write_manifest_jsonl(
        [
            ManifestSample(1, "s1", "ok.png", _sha(ok_img), "td", "synthetic", "dev", "g1", "HR_DEMO", ("good_light",), "good_light", 200, 120, (PlateAnnotation("ZG1234AB", "ZG1234AB", (20, 20, 150, 80)),), license_ref="own-demo-images", annotation_reviewed=True),
            ManifestSample(1, "s2_err", "corrupt.png", _sha(corrupt_img), "td", "synthetic", "dev", "g2", "HR_DEMO", ("good_light",), "good_light", 200, 120, (PlateAnnotation("ST4821KM", "ST4821KM", (20, 20, 150, 80)),), license_ref="own-demo-images", annotation_reviewed=True),
            ManifestSample(1, "s3", "third.png", _sha(third_img), "td", "synthetic", "dev", "g3", "HR_DEMO", ("good_light",), "good_light", 200, 120, (PlateAnnotation("RI731MN", "RI731MN", (20, 20, 150, 80)),), license_ref="own-demo-images", annotation_reviewed=True),
        ],
        mpath,
    )

    cfg = load_config(resource_path("config/defaults.toml"))
    fake_engine = DeterministicFakeEngine()
    ev = Evaluator(fake_engine, cfg)

    # 1. Svi 3 ulaza (uključujući corrupt.png -> ERROR) ostaju u predictions i nazivnicima
    out_full = tmp_path / "full_acct"
    res_full = ev.run(manifest_path=mpath, dataset_root=ds_root, output_dir=out_full, mode="image_e2e")
    assert res_full.incomplete is False
    assert res_full.run_info["counts"] == {"expected": 3, "processed": 3, "errors": 1}
    assert res_full.run_info["engine"]["is_test_double"] is True

    sheet_p, err_cnt = generate_error_contact_sheet(
        res_full.output_files["predictions_jsonl"],
        dataset_root=ds_root,
        output_path=out_full / "err_sheet.png",
    )
    assert sheet_p.exists() and err_cnt == 3
    plot_latency_distribution({"fake": [1.0, 2.0, 3.0]}, output_png=out_full / "lat.png")
    plot_quality_by_condition(res_full.metrics, output_png=out_full / "qual.png")

    # 2. Prekid nakon 2 slike -> incomplete=True, parsabilan JSONL s 2 retka
    seen = [0]

    def _stop_after_two() -> bool:
        return seen[0] >= 2

    def _on_prog(idx: int, _tot: int, _sid: str) -> None:
        seen[0] = idx

    out_int = tmp_path / "interrupted_run"
    res_int = ev.run(
        manifest_path=mpath,
        dataset_root=ds_root,
        output_dir=out_int,
        mode="image_e2e",
        stop_check=_stop_after_two,
        progress_callback=_on_prog,
    )
    assert res_int.incomplete is True
    assert res_int.run_info["counts"]["expected"] == 3
    assert res_int.run_info["counts"]["processed"] == 2
    lines = res_int.output_files["predictions_jsonl"].read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and all(json.loads(ln)["sample_id"] for ln in lines)

    # 3. Video replay test (single_frame vs temporal_consensus na istim kadrovima bez rampe)
    vid_p = ds_root / "ep.avi"
    writer = cv2.VideoWriter(str(vid_p), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (200, 120))
    for _ in range(8):
        writer.write(np.full((120, 200, 3), 90, dtype=np.uint8))
    writer.release()

    ep_manifest = ds_root / "episodes.jsonl"
    ep_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "episode_id": "ep_001",
                "video_relative_path": "ep.avi",
                "video_sha256": _sha(vid_p),
                "start_ms": 0,
                "end_ms": 1500,
                "gt_plate_key": "ZG1234AB",
                "profile": "HR_DEMO",
                "direction": "ENTRY",
                "expected_allowed": True,
                "expected_status": "ALLOWED",
                "group_id": "g_vid_1",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    vid_out = evaluate_video_episodes(
        episodes_manifest=ep_manifest,
        dataset_root=ds_root,
        engine=fake_engine,
        config=cfg,
        allowlist_keys={"ZG1234AB"},
        output_dir=tmp_path / "vid_eval",
    )
    assert vid_out["episode_count"] == 1
    assert (tmp_path / "vid_eval" / "video_comparison.json").exists()
