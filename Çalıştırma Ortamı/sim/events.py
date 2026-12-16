"""Olay deposu (ajanın bildiği her şey) ve ayrı bir değerlendirme deposu (gerçek referans, ajana ASLA gösterilmez)."""
import math
import sqlite3
import statistics
from pathlib import Path

from . import EVENT_SCHEMA_VERSION
from .core import direction_of, iso, sector_of

EVENTS_DDL = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE clips(sensor TEXT, clip TEXT, start_ts TEXT, end_ts TEXT, n_frames INT, fps REAL, width INT, height INT,
                   PRIMARY KEY(sensor, clip));
CREATE TABLE tracks(
  track_id INT PRIMARY KEY, sensor TEXT, clip TEXT, status TEXT,
  first_frame INT, last_frame INT, confirm_frame INT, first_seen TEXT, last_seen TEXT, confirm_ts TEXT,
  duration_s REAL, n_det INT, max_conf REAL, mean_conf REAL,
  start_cx REAL, start_cy REAL, end_cx REAL, end_cy REAL, start_size REAL, end_size REAL,
  size_trend REAL, approach TEXT, speed_mean REAL, speed_max REAL, direction TEXT, entry_sector TEXT, exit_sector TEXT);
CREATE TABLE track_points(track_id INT, sensor TEXT, ts TEXT, frame INT, cx REAL, cy REAL, w REAL, h REAL, conf REAL);
CREATE INDEX idx_tracks_time ON tracks(first_seen, last_seen);
CREATE INDEX idx_points_track ON track_points(track_id);
"""

EVAL_DDL = """
CREATE TABLE frame_eval(sensor TEXT, clip TEXT, frame INT, ts TEXT, gt_exist INT, gt_cx REAL, gt_cy REAL, gt_w REAL, gt_h REAL,
                        n_det INT, tp INT, fp INT, fn INT);
CREATE TABLE track_eval(track_id INT PRIMARY KEY, sensor TEXT, clip TEXT, n_det INT, true_frames INT, is_false INT);
CREATE INDEX idx_fe ON frame_eval(sensor, clip, frame);
"""


class _DB:
    DDL = ""

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if Path(path).exists():
            Path(path).unlink()
        self.con = sqlite3.connect(str(path))
        self.con.executescript(self.DDL)

    def commit(self):
        self.con.commit()

    def close(self):
        self.con.commit()
        self.con.close()


class EventStore(_DB):
    DDL = EVENTS_DDL

    def __init__(self, path):
        super().__init__(path)
        self.set_meta("schema_version", EVENT_SCHEMA_VERSION)

    def set_meta(self, k, v):
        self.con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (k, str(v)))

    def add_clip(self, **c):
        self.con.execute("INSERT INTO clips VALUES (:sensor,:clip,:start_ts,:end_ts,:n_frames,:fps,:width,:height)", c)

    def add_points(self, rows):
        self.con.executemany("INSERT INTO track_points VALUES (?,?,?,?,?,?,?,?,?)", rows)

    def add_track(self, r):
        cols = ",".join(r)
        self.con.execute(f"INSERT INTO tracks({cols}) VALUES ({','.join(':' + k for k in r)})", r)


class EvalStore(_DB):
    DDL = EVAL_DDL

    def add_frames(self, rows):
        self.con.executemany("INSERT INTO frame_eval VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    def add_track_eval(self, row):
        self.con.execute("INSERT INTO track_eval VALUES (?,?,?,?,?,?)", row)


def summarize_track(track, sensor, clip, clock, aspect, fps, status):
    """İz geçmişinden ajanın görebileceği özet alanları hesaplar (gerçek referans KULLANMAZ)."""
    hist = track.hist
    frames = [f for f, _ in hist]
    dets = [d for _, d in hist]
    sizes = [math.sqrt(d.w * d.h) for d in dets]
    k = max(1, len(hist) // 5)
    s0, s1 = statistics.median(sizes[:k]), statistics.median(sizes[-k:])
    trend = (s1 - s0) / s0 if s0 > 0 else 0.0
    approach = "approaching" if trend > 0.15 else "receding" if trend < -0.15 else "steady"
    dur = (frames[-1] - frames[0]) / fps

    def seg(a, b):
        return math.hypot((dets[b].cx - dets[a].cx) * aspect, dets[b].cy - dets[a].cy)
    path = sum(seg(i, i + 1) for i in range(len(dets) - 1))
    win = max(1, int(round(0.5 * fps)))                       # ~0.5 sn'lik pencereyle hız (kutu titremesini sönümler)
    smax, j = 0.0, 0
    for i in range(len(frames)):
        while j < len(frames) - 1 and frames[j] - frames[i] < win:
            j += 1
        if frames[j] > frames[i]:
            smax = max(smax, seg(i, j) / ((frames[j] - frames[i]) / fps))
    dx, dy = (dets[-1].cx - dets[0].cx) * aspect, dets[-1].cy - dets[0].cy
    return {"track_id": track.public_id, "sensor": sensor, "clip": clip, "status": status,
            "first_frame": frames[0], "last_frame": frames[-1], "confirm_frame": track.confirm_frame,
            "first_seen": iso(clock.at(frames[0])), "last_seen": iso(clock.at(frames[-1])),
            "confirm_ts": iso(clock.at(track.confirm_frame)), "duration_s": round(dur, 3), "n_det": len(hist),
            "max_conf": round(max(d.conf for d in dets), 4), "mean_conf": round(statistics.mean(d.conf for d in dets), 4),
            "start_cx": dets[0].cx, "start_cy": dets[0].cy, "end_cx": dets[-1].cx, "end_cy": dets[-1].cy,
            "start_size": round(s0, 5), "end_size": round(s1, 5), "size_trend": round(trend, 4), "approach": approach,
            "speed_mean": round(path / dur, 5) if dur > 0 else 0.0, "speed_max": round(smax, 5),
            "direction": direction_of(dx, dy, 0.05), "entry_sector": sector_of(dets[0].cx, dets[0].cy),
            "exit_sector": sector_of(dets[-1].cx, dets[-1].cy)}
