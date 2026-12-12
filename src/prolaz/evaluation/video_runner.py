"""Replay video epizoda za usporedbu single-frame vs vremenski konsenzus (EVAL-017, SDD §20.8 E1/E3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2

from prolaz.config import AppConfig
from prolaz.domain.consensus import TemporalConsensus
from prolaz.domain.models import FramePacket
from prolaz.evaluation.manifest import (
    VideoEpisodeSample,
    read_video_episodes_jsonl,
    resolve_safe_dataset_path,
)
from prolaz.evaluation.metrics import compute_episode_access_metrics
from prolaz.evaluation.models import EpisodeEvaluationRecord
from prolaz.vision.engine import AlprEngine


def _decide_by_allowlist(
    plate_key: str | None,
    *,
    allowlist_keys: set[str],
    disabled_keys: set[str],
) -> tuple[str, bool]:
    """Čista policy provjera nad zasebnim scenarijem dopuštenja (NIKADA ulaz u OCR!)."""
    if plate_key is None:
        return "NO_DECISION", False
    if plate_key in disabled_keys:
        return "BLOCKED", False
    if plate_key in allowlist_keys:
        return "ALLOWED", True
    return "UNKNOWN", False


def _sample_episode_frames(
    video_path: Path,
    *,
    episode: VideoEpisodeSample,
    sample_interval_ms: int,
) -> list[tuple[int, int, Any]]:
    """Uzorkuje iste kadrove s izvorno definiranom politikom intervala (ms) unutar [start_ms, end_ms]."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Nije moguće otvoriti video '{video_path}'.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0.0:
            fps = 25.0
        sampled: list[tuple[int, int, Any]] = []
        frame_idx = 0
        last_taken_ms: int | None = None

        while True:
            ok, img = cap.read()
            if not ok or img is None:
                break
            frame_idx += 1
            pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if pos_ms <= 0.0 and frame_idx > 1:
                pos_ms = ((frame_idx - 1) / fps) * 1000.0
            ts_ms = int(round(pos_ms))
            if ts_ms < episode.start_ms:
                continue
            if ts_ms > episode.end_ms:
                break
            if last_taken_ms is not None and (ts_ms - last_taken_ms) < sample_interval_ms:
                continue
            last_taken_ms = ts_ms
            sampled.append((frame_idx, ts_ms, img.copy()))
        return sampled
    finally:
        cap.release()


def evaluate_video_episodes(
    *,
    episodes_manifest: Path | str,
    dataset_root: Path | str,
    engine: AlprEngine,
    config: AppConfig,
    allowlist_keys: set[str],
    disabled_keys: set[str] | None = None,
    output_dir: Path | str | None = None,
    sample_interval_ms: int | None = None,
) -> dict[str, Any]:
    """Uspoređuje single-frame i temporal_consensus na ISTIM uzorkovanim kadrovima bez stvarne rampe."""
    root = Path(dataset_root).expanduser().resolve()
    episodes = read_video_episodes_jsonl(episodes_manifest, dataset_root=root)
    disabled = set(disabled_keys or ())
    interval_ms = sample_interval_ms or config.consensus.minimum_sample_interval_ms

    single_records: list[EpisodeEvaluationRecord] = []
    consensus_records: list[EpisodeEvaluationRecord] = []

    for ep in episodes:
        vpath = resolve_safe_dataset_path(root, ep.video_relative_path)
        try:
            frames = _sample_episode_frames(vpath, episode=ep, sample_interval_ms=interval_ms)
        except Exception as exc:
            for mode, bucket in (("single_frame", single_records), ("temporal_consensus", consensus_records)):
                bucket.append(
                    EpisodeEvaluationRecord(
                        episode_id=ep.episode_id,
                        policy_mode=mode,
                        group_id=ep.group_id,
                        origin_type=ep.origin_type,
                        direction=ep.direction,
                        gt_plate_key=ep.gt_plate_key,
                        expected_allowed=ep.expected_allowed,
                        expected_status=ep.expected_status,
                        decided_plate_key=None,
                        decided_status="ERROR",
                        open_commands_emitted=0,
                        manual_override_used=False,
                        time_to_decision_ms=None,
                        timed_out=True,
                        frames_evaluated=0,
                        error_message=str(exc),
                    )
                )
            continue

        # 1. Jedan prolaz inferencije nad istim uzorkovanim kadrovima za poštenu usporedbu E1 vs E3
        inferred: list[tuple[int, int, Any]] = []
        for f_idx, ts_ms, bgr in frames:
            pkt = FramePacket(
                source_id=f"video_eval:{ep.episode_id}",
                source_epoch=ep.episode_id,
                frame_id=f_idx,
                captured_monotonic_ns=ts_ms * 1_000_000,
                captured_utc_ms=ts_ms,
                image_bgr=bgr,
                source_kind="video",
            )
            res = engine.predict(pkt, profile=ep.profile)
            inferred.append((f_idx, ts_ms, res))

        # 2. Single-frame politika: prva prihvatljiva detekcija iznad pragova u epizodi
        sf_key: str | None = None
        sf_status = "NO_DECISION"
        sf_open = 0
        sf_ttd: float | None = None
        first_ts_ms = inferred[0][1] if inferred else ep.start_ms

        for _f_idx, ts_ms, res in inferred:
            if len(res.observations) != 1:
                continue
            obs = res.observations[0]
            if (
                obs.valid_format
                and obs.normalized_key
                and obs.ocr_score is not None
                and obs.ocr_score >= config.vision.ocr_score_threshold
            ):
                sf_key = obs.normalized_key
                sf_status, allowed = _decide_by_allowlist(
                    sf_key, allowlist_keys=allowlist_keys, disabled_keys=disabled
                )
                sf_open = 1 if allowed else 0
                sf_ttd = float(max(0, ts_ms - first_ts_ms))
                break

        single_records.append(
            EpisodeEvaluationRecord(
                episode_id=ep.episode_id,
                policy_mode="single_frame",
                group_id=ep.group_id,
                origin_type=ep.origin_type,
                direction=ep.direction,
                gt_plate_key=ep.gt_plate_key,
                expected_allowed=ep.expected_allowed,
                expected_status=ep.expected_status,
                decided_plate_key=sf_key,
                decided_status=sf_status,
                open_commands_emitted=sf_open,
                manual_override_used=False,
                time_to_decision_ms=sf_ttd,
                timed_out=(sf_status == "NO_DECISION"),
                frames_evaluated=len(inferred),
            )
        )

        # 3. Temporal consensus politika nad istim kadrovima i vremenima
        cons = TemporalConsensus(
            config.consensus,
            ocr_score_threshold=config.vision.ocr_score_threshold,
            char_min_score_threshold=config.vision.char_min_score_threshold,
            max_observation_age_ms=config.vision.max_observation_age_ms,
        )
        tc_key: str | None = None
        tc_status = "NO_DECISION"
        tc_open = 0
        tc_ttd: float | None = None
        decided_tracks: set[int] = set()

        for _f_idx, ts_ms, res in inferred:
            c_res = cons.update(
                res.observations,
                source_epoch=ep.episode_id,
                now_monotonic_ns=ts_ms * 1_000_000,
                profile=ep.profile,
                direction=ep.direction,
            )
            if c_res.stable_reading is not None and c_res.stable_reading.track_id not in decided_tracks:
                decided_tracks.add(c_res.stable_reading.track_id)
                tc_key = c_res.stable_reading.normalized_key
                tc_status, allowed = _decide_by_allowlist(
                    tc_key, allowlist_keys=allowlist_keys, disabled_keys=disabled
                )
                if allowed:
                    tc_open += 1
                if tc_ttd is None:
                    tc_ttd = float(max(0, ts_ms - first_ts_ms))

        consensus_records.append(
            EpisodeEvaluationRecord(
                episode_id=ep.episode_id,
                policy_mode="temporal_consensus",
                group_id=ep.group_id,
                origin_type=ep.origin_type,
                direction=ep.direction,
                gt_plate_key=ep.gt_plate_key,
                expected_allowed=ep.expected_allowed,
                expected_status=ep.expected_status,
                decided_plate_key=tc_key,
                decided_status=tc_status,
                open_commands_emitted=tc_open,
                manual_override_used=False,
                time_to_decision_ms=tc_ttd,
                timed_out=(tc_status == "NO_DECISION"),
                frames_evaluated=len(inferred),
            )
        )

    summary = {
        "sample_interval_ms": interval_ms,
        "episode_count": len(episodes),
        "single_frame": {
            "metrics": compute_episode_access_metrics(single_records),
            "episodes": [e.to_dict() for e in single_records],
        },
        "temporal_consensus": {
            "metrics": compute_episode_access_metrics(consensus_records),
            "episodes": [e.to_dict() for e in consensus_records],
        },
    }

    if output_dir is not None:
        out = Path(output_dir).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        (out / "video_comparison.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return summary
