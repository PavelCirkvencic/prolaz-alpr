#!/usr/bin/env python3
"""Alat za vođeno snimanje ekran-kamera scena mobitela (PHONE-005).

Za zadani identitet i uvjet snima 2-3 s preko stvarnog FrameSource-a (CameraSource),
sprema videozapis i deterministički izdvaja JEDAN kadar na t=1.0 s bez biranja
najboljeg OCR rezultata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2

from prolaz.domain.clock import SystemClock
from prolaz.vision.sources import CameraSource, ReadStatus


def capture_scene(
    *,
    identity_id: str,
    split: str,
    condition: str,
    output_dir: Path,
    device_index: int = 0,
    duration_s: float = 2.5,
    extract_at_s: float = 1.0,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    clock = SystemClock()
    source = CameraSource(
        device_index=device_index,
        requested_width=width,
        requested_height=height,
        requested_fps=fps,
        clock=clock,
    )
    meta = source.open()
    frames = []
    start_ns = clock.monotonic_ns()
    try:
        while True:
            res = source.read()
            if res.status == ReadStatus.ERROR:
                raise RuntimeError(res.error_message or "Greška čitanja kadra iz kamere.")
            if res.status == ReadStatus.EOF:
                break
            if res.status != ReadStatus.OK or res.frame is None:
                continue
            pkt = res.frame
            elapsed_s = (pkt.captured_monotonic_ns - start_ns) / 1e9
            frames.append((elapsed_s, pkt))
            if elapsed_s >= duration_s:
                break
            time.sleep(0.005)
    finally:
        source.close()

    if not frames:
        raise RuntimeError("Kamera nije isporučila nijedan kadar tijekom snimanja.")

    # Unaprijed zadana deterministička politika: kadar najbliži t = extract_at_s (1.0 s), NIKAD OCR-birani kadar!
    chosen_elapsed, chosen_pkt = min(frames, key=lambda pair: abs(pair[0] - extract_at_s))

    stem = f"{identity_id}__{condition}"
    frame_path = output_dir / f"{stem}.png"
    video_path = output_dir / f"{stem}.mp4"
    meta_path = output_dir / f"{stem}.meta.json"

    cv2.imwrite(str(frame_path), chosen_pkt.image_bgr)

    h, w = chosen_pkt.height, chosen_pkt.width
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, float(min(fps, 30)), (w, h))
    for _, pkt in frames:
        writer.write(pkt.image_bgr)
    writer.release()

    frame_sha = hashlib.sha256(frame_path.read_bytes()).hexdigest()
    payload = {
        "schema_version": 1,
        "identity_id": identity_id,
        "split": split,
        "condition": condition,
        "origin_type": "screen_capture",
        "extraction_policy": f"nearest_to_{extract_at_s:.2f}s_monotonic",
        "extracted_elapsed_s": round(chosen_elapsed, 4),
        "total_frames_recorded": len(frames),
        "duration_s": round(frames[-1][0], 4),
        "frame_path": str(frame_path),
        "frame_sha256": frame_sha,
        "video_path": str(video_path),
        "width": w,
        "height": h,
        "camera_metadata": {
            "source_id": meta.source_id,
            "requested_resolution": f"{meta.requested_width}x{meta.requested_height}",
            "actual_resolution": f"{meta.actual_width}x{meta.actual_height}",
            "actual_fps": meta.actual_fps,
            "backend": meta.backend_name,
        },
        "captured_utc_ms": chosen_pkt.captured_utc_ms,
        "annotation_reviewed": False,
    }
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Vođeno snimanje 2-3 s ekran-kamera scene mobitela.")
    parser.add_argument("--identity", required=True, help="Npr. phone_dev_01")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument(
        "--condition",
        choices=["good_light", "low_light", "glare", "angle", "motion_blur", "partial_occlusion"],
        required=True,
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--duration", type=float, default=2.5)
    args = parser.parse_args(argv)

    out_dir = args.output_dir or Path("datasets/phone_capture") / args.split
    try:
        result = capture_scene(
            identity_id=args.identity,
            split=args.split,
            condition=args.condition,
            output_dir=out_dir,
            device_index=args.device_index,
            duration_s=args.duration,
        )
    except Exception as exc:
        print(f"GREŠKA kamere/snimanja: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
