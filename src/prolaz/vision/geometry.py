"""Zajednička geometrija pravokutnika, IoU, ROI i display transformacije (TRACK-001, MODEL-011, CAM-010)."""

from __future__ import annotations

from dataclasses import dataclass

BBoxXYXY = tuple[int, int, int, int]


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Izračunava Intersection over Union (IoU) za dva pravokutnika u (x1, y1, x2, y2) formatu.

    Jedna zajednička implementacija za tracker i evaluaciju (TRACK-001).
    Vraća 0.0 za prazne ili nepreklapajuće pravokutnike.
    """
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0

    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def bbox_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_area(box: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, float(x2) - float(x1)) * max(0.0, float(y2) - float(y1))


def clip_bbox_xyxy(
    bbox: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
    *,
    min_width: int = 1,
    min_height: int = 1,
) -> BBoxXYXY | None:
    """Ograničava bbox na granice slike i vraća None ako je izrez prazan ili preuski."""
    if frame_width <= 0 or frame_height <= 0:
        return None
    x1 = max(0, min(frame_width, int(round(bbox[0]))))
    y1 = max(0, min(frame_height, int(round(bbox[1]))))
    x2 = max(0, min(frame_width, int(round(bbox[2]))))
    y2 = max(0, min(frame_height, int(round(bbox[3]))))
    if (x2 - x1) < min_width or (y2 - y1) < min_height:
        return None
    return (x1, y1, x2, y2)


def expand_bbox_with_margin(
    bbox: BBoxXYXY,
    frame_width: int,
    frame_height: int,
    margin_ratio: float = 0.0,
) -> BBoxXYXY | None:
    """Proširuje bbox za zadani omjer margine (npr. 0.03) uz clipanje na granice slike."""
    if margin_ratio <= 0.0:
        return clip_bbox_xyxy(bbox, frame_width, frame_height)
    x1, y1, x2, y2 = bbox
    w = max(0, x2 - x1)
    h = max(0, y2 - y1)
    dx = w * margin_ratio
    dy = h * margin_ratio
    return clip_bbox_xyxy((x1 - dx, y1 - dy, x2 + dx, y2 + dy), frame_width, frame_height)


def roi_to_frame_bbox(
    bbox_in_roi: tuple[float, float, float, float],
    roi_xyxy: BBoxXYXY,
    frame_width: int,
    frame_height: int,
) -> BBoxXYXY | None:
    """Preslikava bbox iz koordinata ROI izreza natrag u piksele originalnog kadra."""
    rx1, ry1, _, _ = roi_xyxy
    mapped = (
        bbox_in_roi[0] + rx1,
        bbox_in_roi[1] + ry1,
        bbox_in_roi[2] + rx1,
        bbox_in_roi[3] + ry1,
    )
    return clip_bbox_xyxy(mapped, frame_width, frame_height)


def unletterbox_bbox(
    bbox_in_model: tuple[float, float, float, float],
    *,
    scale: float,
    pad_x: float,
    pad_y: float,
    orig_width: int,
    orig_height: int,
) -> BBoxXYXY | None:
    """Poništava letterbox resize/padding transformaciju natrag u koordinate izvorne slike."""
    if scale <= 0.0:
        raise ValueError("scale mora biti pozitivan.")
    x1 = (bbox_in_model[0] - pad_x) / scale
    y1 = (bbox_in_model[1] - pad_y) / scale
    x2 = (bbox_in_model[2] - pad_x) / scale
    y2 = (bbox_in_model[3] - pad_y) / scale
    return clip_bbox_xyxy((x1, y1, x2, y2), orig_width, orig_height)


@dataclass(frozen=True)
class DisplayTransform:
    """Preslikavanje koordinata originalnog kadra u letterboxani (i eventualno zrcaljeni) prikaz."""

    frame_width: int
    frame_height: int
    canvas_width: int
    canvas_height: int
    mirror_x: bool = False

    @property
    def scale(self) -> float:
        if self.frame_width <= 0 or self.frame_height <= 0:
            return 1.0
        if self.canvas_width <= 0 or self.canvas_height <= 0:
            return 1.0
        return min(self.canvas_width / self.frame_width, self.canvas_height / self.frame_height)

    @property
    def offset_x(self) -> float:
        return (self.canvas_width - self.frame_width * self.scale) / 2.0

    @property
    def offset_y(self) -> float:
        return (self.canvas_height - self.frame_height * self.scale) / 2.0

    def frame_to_display_bbox(self, bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        """Pretvara bbox originalnog kadra u koordinate prikaza (uključujući mirror i letterbox)."""
        x1, y1, x2, y2 = (float(v) for v in bbox)
        if self.mirror_x:
            x1, x2 = self.frame_width - x2, self.frame_width - x1
        s = self.scale
        ox = self.offset_x
        oy = self.offset_y
        return (ox + x1 * s, oy + y1 * s, ox + x2 * s, oy + y2 * s)

    def display_to_frame_point(self, px: float, py: float) -> tuple[float, float]:
        """Inverzna transformacija iz piksela prikaza natrag u koordinate originalnog kadra."""
        s = self.scale
        fx = (px - self.offset_x) / s
        fy = (py - self.offset_y) / s
        if self.mirror_x:
            fx = self.frame_width - fx
        return (fx, fy)

    def display_to_frame_bbox(self, bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        """Inverzna transformacija pravokutnika iz prikaza natrag u koordinate originalnog kadra."""
        x1, y1 = self.display_to_frame_point(bbox[0], bbox[1])
        x2, y2 = self.display_to_frame_point(bbox[2], bbox[3])
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


@dataclass(frozen=True)
class NormalizedROI:
    """Zona interesa pohranjena u relativnim koordinatama [0.0, 1.0] s pozitivnom površinom (CAM-011)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = float(self.x1), float(self.y1), float(self.x2), float(self.y2)
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ValueError(
                f"Nevaljani normalizirani ROI {(x1, y1, x2, y2)}: mora biti unutar [0, 1] s pozitivnom površinom."
            )
        object.__setattr__(self, "x1", x1)
        object.__setattr__(self, "y1", y1)
        object.__setattr__(self, "x2", x2)
        object.__setattr__(self, "y2", y2)

    def to_frame_xyxy(self, frame_width: int, frame_height: int) -> BBoxXYXY:
        """Pretvara relativni ROI u cjelobrojne piksele za zadanu razlučivost kadra."""
        clipped = clip_bbox_xyxy(
            (
                self.x1 * frame_width,
                self.y1 * frame_height,
                self.x2 * frame_width,
                self.y2 * frame_height,
            ),
            frame_width,
            frame_height,
        )
        if clipped is None:
            raise ValueError(
                f"ROI daje prazan izrez na rezoluciji {frame_width}x{frame_height}."
            )
        return clipped

    @classmethod
    def from_frame_xyxy(
        cls,
        bbox: tuple[float, float, float, float],
        frame_width: int,
        frame_height: int,
    ) -> NormalizedROI:
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Dimenzije kadra moraju biti pozitivne.")
        clipped = clip_bbox_xyxy(bbox, frame_width, frame_height)
        if clipped is None:
            raise ValueError("Pravokutnik ROI-a ne preklapa kadar.")
        cx1, cy1, cx2, cy2 = clipped
        return cls(
            x1=cx1 / frame_width,
            y1=cy1 / frame_height,
            x2=cx2 / frame_width,
            y2=cy2 / frame_height,
        )


DEFAULT_DEMO_ROI = NormalizedROI(0.10, 0.175, 0.90, 0.825)  # 80% širine × 65% visine centrirano (SDD §9.4)

