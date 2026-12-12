"""Eksplicitni popis i odabir dostupnih video izvora bez izmišljenih naziva (CAM-004)."""

from __future__ import annotations

import sys
from dataclasses import dataclass

import cv2


@dataclass(frozen=True)
class CameraDeviceOption:
    """Opis jednog mogućeg izvora kamere uz eksplicitnu oznaku je li mapiranje naziva potvrđeno."""

    index: int
    display_label: str
    backend_name: str
    qt_device_name: str | None
    mapping_verified: bool
    note: str


def _list_qt_video_names() -> list[str]:
    """Opcionalno čita nazive kamera preko Qt Multimedia bez otvaranja video toka."""
    try:
        from PySide6.QtMultimedia import QMediaDevices  # noqa: PLC0415

        return [dev.description() for dev in QMediaDevices.videoInputs()]
    except Exception:
        return []


def enumerate_camera_devices(
    *,
    max_indices: int = 3,
    probe_opencv: bool = False,
) -> list[CameraDeviceOption]:
    """Priprema popis indeksa kamere bez automatskog izmišljanja naziva ugrađene kamere.

    Napomena (SDD §9.1):
    Qt Multimedia i OpenCV AVFoundation ne jamče identičan redoslijed indeksa (npr. kod
    Continuity Camera na macOS-u). Zato se `mapping_verified` postavlja na `False` dok
    korisnik praktično ne provjeri odabrani indeks u prikazu.
    """
    backend = "AVFOUNDATION" if sys.platform == "darwin" else "ANY"
    qt_names = _list_qt_video_names()
    options: list[CameraDeviceOption] = []

    if probe_opencv:
        backend_code = int(cv2.CAP_AVFOUNDATION) if (sys.platform == "darwin" and hasattr(cv2, "CAP_AVFOUNDATION")) else int(cv2.CAP_ANY)
        for idx in range(max(1, max_indices)):
            cap = cv2.VideoCapture(idx, backend_code)
            opened = bool(cap.isOpened())
            if opened:
                cap.release()
                qt_hint = qt_names[idx] if idx < len(qt_names) else None
                label = (
                    f"Kamera indeks {idx} ({backend}; Qt prijava: '{qt_hint}' — neprovjereno mapiranje)"
                    if qt_hint
                    else f"Kamera indeks {idx} ({backend}; bez potvrđenog naziva uređaja)"
                )
                options.append(
                    CameraDeviceOption(
                        index=idx,
                        display_label=label,
                        backend_name=backend,
                        qt_device_name=qt_hint,
                        mapping_verified=False,
                        note="OpenCV otvaranje potvrdilo je postojanje indeksa, ali mapiranje na Qt naziv nije jamčeno.",
                    )
                )
            else:
                cap.release()
    else:
        count = max(max_indices, len(qt_names), 1)
        for idx in range(count):
            qt_hint = qt_names[idx] if idx < len(qt_names) else None
            label = (
                f"Indeks {idx} ({backend}) — mogući Qt uređaj: {qt_hint} [provjeri u prikazu]"
                if qt_hint
                else f"Indeks {idx} ({backend}) — provjeri otvaranjem"
            )
            options.append(
                CameraDeviceOption(
                    index=idx,
                    display_label=label,
                    backend_name=backend,
                    qt_device_name=qt_hint,
                    mapping_verified=False,
                    note="Kamera nije otvarana pri popisu; stvarna rezolucija i uređaj potvrđuju se otvaranjem.",
                )
            )

    return options
