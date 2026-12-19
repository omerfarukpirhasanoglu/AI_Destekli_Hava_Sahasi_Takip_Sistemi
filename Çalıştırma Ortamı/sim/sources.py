import json
from pathlib import Path

from .core import Det


def find_seq_dir(root, seq, split=None):
    """Sekans klasörü. İki düzen desteklenir: tam veri seti (<kök>/<train|val|test>/<sekans>)
    ve depodaki örnek klipler gibi düz düzen (<kök>/<sekans>)."""
    cands = [split] if split else ["test", "val", "train"]
    for s in cands:
        d = Path(root) / s / seq
        if d.is_dir():
            return d
    d = Path(root) / seq
    if not split and d.is_dir():
        return d
    raise FileNotFoundError(f"{seq} bulunamadı: {root}/{{train,val,test}}/{seq} ya da {root}/{seq}")


def video_props(path):
    try:
        import cv2
    except ImportError:
        return None
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    p = {"fps": cap.get(cv2.CAP_PROP_FPS) or 20.0, "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
         "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "n": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    return p


class SequenceSource:
    def __init__(self, seq_dir, modality, fps=None, size=None):
        self.dir, self.modality = Path(seq_dir), modality
        self.seq = self.dir.name
        with open(self.dir / f"{modality}.json", encoding="utf-8") as f:
            lab = json.load(f)
        self.exist, self.rects = lab["exist"], lab["gt_rect"]
        self.n = len(self.exist)
        self.video_path = self.dir / f"{modality}.mp4"
        p = video_props(self.video_path) if self.video_path.exists() else None
        if p:
            self.fps, self.W, self.H, self.video_frames = p["fps"], p["w"], p["h"], p["n"]
        elif fps and size:
            self.fps, (self.W, self.H), self.video_frames = float(fps), size, None
        else:
            raise RuntimeError(f"{self.video_path}: video başlığı okunamadı (opencv gerekli) ve fps/size verilmedi")
        self.aspect = self.W / self.H
        self._capture = None
        self._capture_pos = -1
        self.last = (None, None)

    def frame(self, i):

        if not self.video_path.exists():
            raise RuntimeError(f"{self.video_path}: sensör videosu bulunamadı")
        import cv2
        if self._capture is None:
            self._capture = cv2.VideoCapture(str(self.video_path))
            self._capture_pos = -1
            if not self._capture.isOpened():
                self._capture.release()
                self._capture = None
                raise RuntimeError(f"{self.video_path}: video açılamadı")
        if i != self._capture_pos + 1:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = self._capture.read()
        self._capture_pos = i
        self.last = (i, frame if ok else None)
        return frame if ok else None

    def close(self):
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self.last = (None, None)

    def gt(self, i):
        if i >= self.n or not self.exist[i]:
            return None
        r = self.rects[i]
        if not r or len(r) != 4:
            return None
        x, y, w, h = [float(v) for v in r]
        x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(float(self.W), x + w), min(float(self.H), y + h)
        if w < 2 or h < 2 or x2 <= x1 or y2 <= y1:
            return None
        return Det(1.0, (x1 + x2) / 2 / self.W, (y1 + y2) / 2 / self.H, (x2 - x1) / self.W, (y2 - y1) / self.H)
