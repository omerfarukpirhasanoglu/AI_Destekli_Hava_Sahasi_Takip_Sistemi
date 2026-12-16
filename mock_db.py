"""Sentetik izleme veritabanı. Gerçek dedektör çıktısının yerine geçer; tool'lar bunun üstünde gerçekten çalışır."""
import math
import os
import random
import sqlite3
from datetime import datetime, timedelta

from schema import ZONES

DDL = """
CREATE TABLE zones(zone_id TEXT PRIMARY KEY, name_tr TEXT);
CREATE TABLE tracks(
  track_id TEXT PRIMARY KEY, object_class TEXT, first_seen TEXT, last_seen TEXT,
  approach_direction TEXT, entry_zone TEXT, exit_zone TEXT,
  max_speed_mps REAL, avg_speed_mps REAL, max_confidence REAL, mean_confidence REAL);
CREATE TABLE track_points(
  track_id TEXT, ts TEXT, x REAL, y REAL, zone_id TEXT, speed_mps REAL, confidence REAL);
CREATE TABLE system_status(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX idx_tracks_time ON tracks(first_seen, last_seen);
CREATE INDEX idx_points_track ON track_points(track_id);
"""

DIR_VEC = {"N": (0, 1), "NE": (.7, .7), "E": (1, 0), "SE": (.7, -.7),
           "S": (0, -1), "SW": (-.7, -.7), "W": (-1, 0), "NW": (-.7, .7)}
DIR_ZONE = {"N": "zone_north_gate", "NE": "zone_north_gate", "E": "zone_east_fence",
            "SE": "zone_east_fence", "S": "zone_south_road", "SW": "zone_south_road",
            "W": "zone_west_field", "NW": "zone_west_field"}
CLASS_W = {"bird": .42, "drone": .27, "unknown": .15, "aircraft": .10, "helicopter": .06}
SPEED = {"drone": (5, 20), "bird": (3, 15), "aircraft": (60, 200),
         "helicopter": (30, 70), "unknown": (3, 30)}
CONF_MEAN = {"drone": .80, "bird": .60, "aircraft": .90, "helicopter": .85, "unknown": .50}

ISO = "%Y-%m-%dT%H:%M:%S"


def _start_time(rng, cls, now, span_h):
    while True:
        t = now - timedelta(minutes=rng.uniform(0, span_h * 60))
        h = t.hour
        if cls == "bird" and not (6 <= h < 19):
            continue
        if cls == "drone" and rng.random() > (1.0 if (h >= 17 or h < 2) else .45):
            continue
        return t


def build_db(path, now, n_tracks=500, span_h=72, seed=0):
    rng = random.Random(seed)
    if os.path.exists(path):
        os.remove(path)
    con = sqlite3.connect(path)
    con.executescript(DDL)
    con.executemany("INSERT INTO zones VALUES (?,?)", list(ZONES.items()))
    classes, weights = list(CLASS_W), list(CLASS_W.values())

    for i in range(n_tracks):
        cls = rng.choices(classes, weights)[0]
        if i < 15:   # "son 15-30 dk" sorgularının boş kalmaması için
            start = now - timedelta(minutes=rng.uniform(0, 30))
        else:
            start = _start_time(rng, cls, now, span_h)
        direction = rng.choice(list(DIR_VEC))
        entry = DIR_ZONE[direction]
        reach_hangar = rng.random() < .4
        duration = rng.uniform(15, 300)
        n_pts = rng.randint(5, 12)
        vx, vy = DIR_VEC[direction]
        lo, hi = SPEED[cls]
        base = rng.uniform(lo, hi)
        pts = []
        for j in range(n_pts):
            p = j / (n_pts - 1)
            r = 500 - (460 if reach_hangar else 300) * p
            x = vx * r + rng.gauss(0, 15)
            y = vy * r + rng.gauss(0, 15)
            zone = "zone_hangar_area" if (reach_hangar and p > .7) else entry
            conf = min(.99, max(.2, rng.gauss(CONF_MEAN[cls], .1)))
            ts = (start + timedelta(seconds=duration * p)).strftime(ISO)
            pts.append((f"T{i:04d}", ts, round(x, 1), round(y, 1), zone,
                        round(base * rng.uniform(.9, 1.1), 1), round(conf, 2)))
        con.executemany("INSERT INTO track_points VALUES (?,?,?,?,?,?,?)", pts)
        speeds = [p[5] for p in pts]
        confs = [p[6] for p in pts]
        con.execute("INSERT INTO tracks VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
            f"T{i:04d}", cls, pts[0][1], pts[-1][1], direction, entry, pts[-1][4],
            max(speeds), round(sum(speeds) / len(speeds), 1), max(confs),
            round(sum(confs) / len(confs), 2)))

    con.executemany("INSERT INTO system_status VALUES (?,?)", [
        ("camera_ok", "true"), ("fps", "24.6"), ("device_temp_c", "58.3"),
        ("uptime_h", "412"), ("detector_model", "yolo-small-v1")])
    con.commit()
    return con


if __name__ == "__main__":
    now = datetime(2026, 10, 17, 14, 30)
    con = build_db("mock.db", now)
    print(con.execute("SELECT object_class, COUNT(*) FROM tracks GROUP BY 1").fetchall())
