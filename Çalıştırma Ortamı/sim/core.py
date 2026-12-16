"""Ortak tipler, geometri ve sanal saat."""
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(frozen=True)
class Det:
    """Normalize (0-1) merkez-xywh kutu + güven."""
    conf: float
    cx: float
    cy: float
    w: float
    h: float

    def box(self):
        return (self.cx, self.cy, self.w, self.h)


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


SECTORS = (("top_left", "top_center", "top_right"),
           ("mid_left", "center", "mid_right"),
           ("bottom_left", "bottom_center", "bottom_right"))
SECTOR_TR = {"top_left": "sol üst", "top_center": "üst orta", "top_right": "sağ üst",
             "mid_left": "sol orta", "center": "merkez", "mid_right": "sağ orta",
             "bottom_left": "sol alt", "bottom_center": "alt orta", "bottom_right": "sağ alt"}


def sector_of(cx, cy):
    col = min(2, max(0, int(cx * 3)))
    row = min(2, max(0, int(cy * 3)))
    return SECTORS[row][col]


DIRECTIONS = ("right", "up_right", "up", "up_left", "left", "down_left", "down", "down_right")


def direction_of(dx, dy, min_move):
    """Görüntü düzleminde yön. dx sağa, dy AŞAĞI pozitif (görüntü koordinatı); min_move altında 'stationary'."""
    if math.hypot(dx, dy) < min_move:
        return "stationary"
    ang = math.degrees(math.atan2(-dy, dx)) % 360
    return DIRECTIONS[int(((ang + 22.5) % 360) // 45)]


def parse_seq_start(name):
    """'20260925_111757_1_3' -> 2026-09-25 11:17:57."""
    m = re.match(r"^(\d{8})_(\d{6})", name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    except ValueError:
        return None


class VirtualClock:
    """Zaman gerçek saatten değil kare numarasından türer."""

    def __init__(self, start, fps):
        self.start, self.fps = start, float(fps)

    def at(self, frame):
        return self.start + timedelta(seconds=frame / self.fps)


def iso(dt):
    return dt.isoformat(timespec="milliseconds")
