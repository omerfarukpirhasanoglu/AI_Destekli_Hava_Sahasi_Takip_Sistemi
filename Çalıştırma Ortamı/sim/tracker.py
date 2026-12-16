"""Hafif takipçi: sabit hızlı tahmin + açgözlü eşleştirme. Onaylanan iz (confirm_hits) genel ID alır.

Gerçek zamanlı sistemde alarm = onaylı iz. Tek kare yanlış tespitler onaya ulaşamadan düşer."""
import math
from dataclasses import dataclass, field


class IdAlloc:
    def __init__(self, start=1):
        self.n = start - 1

    def next(self):
        self.n += 1
        return self.n


@dataclass
class Track:
    hist: list                       # [(frame, Det)]
    last_frame: int
    vx: float = 0.0                  # normalize x / kare
    vy: float = 0.0
    public_id: int = None
    confirm_frame: int = None

    @property
    def confirmed(self):
        return self.public_id is not None

    @property
    def last(self):
        return self.hist[-1][1]


@dataclass
class StepResult:
    newly_confirmed: list = field(default_factory=list)
    matched: list = field(default_factory=list)      # [(Track, Det)] onaylı izler, bu karede eşleşenler
    closed: list = field(default_factory=list)       # bu karede kapanan onaylı izler


class Tracker:
    def __init__(self, aspect=1.0, det_thr=0.25, confirm_hits=3, max_age=20, tentative_age=2, gate=3.0, ids=None):
        self.aspect, self.det_thr, self.confirm_hits = aspect, det_thr, confirm_hits
        self.max_age, self.tentative_age, self.gate = max_age, tentative_age, gate
        self.ids = ids or IdAlloc()
        self.tracks = []

    def _pred(self, t, frame):
        k, d = frame - t.last_frame, t.last
        return d.cx + t.vx * k, d.cy + t.vy * k

    def update(self, frame, dets):
        dets = sorted((d for d in dets if d.conf >= self.det_thr), key=lambda d: -d.conf)
        pairs = []
        for ti, t in enumerate(self.tracks):
            px, py = self._pred(t, frame)
            tsz = max(t.last.w * self.aspect, t.last.h)
            for di, d in enumerate(dets):
                dist = math.hypot((d.cx - px) * self.aspect, d.cy - py)
                lim = self.gate * max(tsz, d.w * self.aspect, d.h)
                if dist <= lim:
                    pairs.append((dist / lim, ti, di))
        pairs.sort()
        used_t, used_d, matched = set(), set(), []
        for _, ti, di in pairs:
            if ti not in used_t and di not in used_d:
                used_t.add(ti); used_d.add(di)
                matched.append((self.tracks[ti], dets[di]))
        res = StepResult()
        for t, d in matched:
            k = frame - t.last_frame
            nvx, nvy = (d.cx - t.last.cx) / k, (d.cy - t.last.cy) / k
            first = len(t.hist) == 1
            t.vx, t.vy = (nvx, nvy) if first else (0.6 * t.vx + 0.4 * nvx, 0.6 * t.vy + 0.4 * nvy)
            t.hist.append((frame, d))
            t.last_frame = frame
            if not t.confirmed and len(t.hist) >= self.confirm_hits:
                t.public_id, t.confirm_frame = self.ids.next(), frame
                res.newly_confirmed.append(t)
            if t.confirmed:
                res.matched.append((t, d))
        keep = []
        for ti, t in enumerate(self.tracks):
            if ti in used_t:
                keep.append(t)
            elif frame - t.last_frame > (self.max_age if t.confirmed else self.tentative_age):
                if t.confirmed:
                    res.closed.append(t)          # onaysız (tentative) iz sessizce düşer
            else:
                keep.append(t)
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            t = Track(hist=[(frame, d)], last_frame=frame)
            if self.confirm_hits <= 1:
                t.public_id, t.confirm_frame = self.ids.next(), frame
                res.newly_confirmed.append(t)
                res.matched.append((t, d))
            keep.append(t)
        self.tracks = keep
        return res

    def finish(self):
        """Klip bitti: hâlâ açık onaylı izleri döndür (status='open')."""
        out = [t for t in self.tracks if t.confirmed]
        self.tracks = []
        return out
