"""Jedinični testovi izvora slike, epoha, video EOF-a i CaptureWorkera (CAM-001..008, CAM-014)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from prolaz.domain.clock import FakeClock
from prolaz.vision.capture import CaptureWorker, LatestFrameBuffer
from prolaz.vision.devices import enumerate_camera_devices
from prolaz.vision.sources import (
    CameraSource,
    ImageFileSource,
    InMemorySequenceSource,
    ReadStatus,
    SourceType,
    VideoFileSource,
)


def test_image_file_source_single_frame_then_eof_and_corrupt_rejected(tmp_path: Path) -> None:
    img_path = tmp_path / "test_plate.png"
    arr = np.full((120, 200, 3), 80, dtype=np.uint8)
    assert cv2.imwrite(str(img_path), arr)

    clock = FakeClock()
    src = ImageFileSource(img_path, clock=clock)
    meta1 = src.open()
    assert meta1.source_type == SourceType.IMAGE
    assert meta1.actual_width == 200 and meta1.actual_height == 120

    r1 = src.read()
    assert r1.status == ReadStatus.OK and r1.frame is not None
    assert r1.frame.frame_id == 1
    assert r1.frame.source_epoch == meta1.source_epoch

    # Drugo čitanje mora vratiti EOF — nikad ponovljeni kadar koji bi lažno hranio konsenzus!
    r2 = src.read()
    assert r2.status == ReadStatus.EOF and r2.frame is None

    # Ponovno otvaranje daje NOVU epohu
    meta2 = src.open()
    assert meta2.source_epoch != meta1.source_epoch
    src.close()

    # Oštećena datoteka mora baciti jasnu grešku
    bad_path = tmp_path / "corrupt.png"
    bad_path.write_bytes(b"not a valid png image")
    with pytest.raises(ValueError, match="dekodirati"):
        ImageFileSource(bad_path).open()


def test_video_file_source_eof_pause_and_new_epoch_on_restart(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (160, 120),
    )
    assert writer.isOpened(), "OpenCV MJPG writer nije dostupan u test okruženju"
    for i in range(4):
        frame = np.full((120, 160, 3), i * 50, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    src = VideoFileSource(video_path, clock=FakeClock())
    meta1 = src.open()
    assert meta1.source_type == SourceType.VIDEO

    # Pauza vraća PAUSED bez čitanja kadra
    src.pause()
    assert src.read().status == ReadStatus.PAUSED
    src.resume()

    frames = []
    while True:
        res = src.read()
        if res.status == ReadStatus.EOF:
            break
        assert res.status == ReadStatus.OK and res.frame is not None
        frames.append(res.frame)

    assert len(frames) == 4
    assert src.is_open is False  # EOF uredno zatvara izvor
    assert all(f.source_kind == "video" for f in frames)

    # Restart daje novu epohu
    meta2 = src.restart()
    assert meta2.source_epoch != meta1.source_epoch
    src.close()


def test_latest_frame_buffer_drops_old_and_keeps_newest() -> None:
    buf = LatestFrameBuffer()
    src = InMemorySequenceSource([np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(5)], clock=FakeClock())
    src.open()
    for _ in range(5):
        res = src.read()
        assert res.frame is not None
        buf.put(res.frame)

    stats = buf.stats()
    assert stats.received_frames == 5
    assert stats.dropped_frames == 4
    latest = buf.take()
    assert latest is not None and latest.frame_id == 5
    assert buf.take() is None


def test_capture_worker_reads_and_stops_cleanly(qtbot) -> None:
    frames = [np.full((48, 64, 3), i * 20, dtype=np.uint8) for i in range(6)]
    src = InMemorySequenceSource(frames, clock=FakeClock())
    worker = CaptureWorker(src, pace_interval_s=0.005)

    received_epochs: list[str] = []
    eof_epochs: list[str] = []
    stopped_epochs: list[str] = []

    worker.frame_ready.connect(lambda pkt: received_epochs.append(pkt.source_epoch))
    worker.source_eof.connect(lambda ep: eof_epochs.append(ep))
    worker.worker_stopped.connect(lambda ep: stopped_epochs.append(ep))

    worker.start()
    assert worker.wait(3000), "CaptureWorker nije završio na vrijeme"
    qtbot.waitUntil(lambda: len(stopped_epochs) == 1, timeout=2000)

    assert len(received_epochs) == 6
    assert len(eof_epochs) == 1
    assert src.is_open is False
    assert not worker.isRunning()


def test_camera_source_invalid_index_fails_gracefully_and_device_enum_honest() -> None:
    # Indeks 99 ne postoji -> mora podići RuntimeError bez beskonačne petlje
    cam = CameraSource(device_index=99, allow_any_fallback=False)
    with pytest.raises(RuntimeError, match="Nije moguće otvoriti kameru"):
        cam.open()
    assert cam.is_open is False

    # Enumeracija bez otvaranja kamere nikad ne tvrdi mapping_verified=True
    opts = enumerate_camera_devices(max_indices=2, probe_opencv=False)
    assert len(opts) >= 2
    assert all(o.mapping_verified is False for o in opts)
