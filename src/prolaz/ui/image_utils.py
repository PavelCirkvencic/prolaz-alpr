"""Sigurna pretvorba OpenCV BGR NumPy polja u Qt QImage s vlastitim životnim vijekom (CAM-009)."""

from __future__ import annotations

import sys

import cv2
import numpy as np
from PySide6.QtGui import QImage


def bgr_to_qimage(frame_bgr: np.ndarray, *, mirror_x: bool = False) -> QImage:
    """Pretvara uint8 BGR (H, W, 3) sliku u neovisni QImage (Format_RGB32).

    - Čuva RGB kanale u nativnom 32-bitnom formatu za brzi Qt raster prikaz.
    - `mirror_x=True` zrcali ISKLJUČIVO prikaznu sliku, nikad izvorni kadar za inferenciju.
    - Uvijek poziva `.copy()` kako bi QImage posjedovao vlastiti C++ spremnik i ostao
      potpuno valjan čak i ako se ulazni NumPy niz izmijeni ili oslobodi.
    """
    if not isinstance(frame_bgr, np.ndarray):
        raise TypeError("frame_bgr mora biti numpy.ndarray.")
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
        raise ValueError(
            f"Očekivana uint8 BGR slika (H, W, 3), dobiveno {frame_bgr.shape} / {frame_bgr.dtype}."
        )
    if frame_bgr.shape[0] == 0 or frame_bgr.shape[1] == 0:
        raise ValueError("Slika ne smije biti prazna.")

    # RGB888 scaling in QPainter can hold the GIL while Qt raster threads finish.
    # Native RGB32 avoids repeated 24->32-bit conversion during every video repaint.
    little_endian = sys.byteorder == "little"
    pixels = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2BGRA if little_endian else cv2.COLOR_BGR2RGBA)
    if mirror_x:
        pixels = cv2.flip(pixels, 1)
    pixels = np.ascontiguousarray(pixels)
    h, w, ch = pixels.shape
    fmt = QImage.Format.Format_RGB32 if little_endian else QImage.Format.Format_RGBA8888
    qimg = QImage(pixels.data, w, h, ch * w, fmt)
    return qimg.copy() if little_endian else qimg.convertToFormat(QImage.Format.Format_RGB32)
