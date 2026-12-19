"""Çekirdek testleri (sentetik videolarla): python tests/test_sim.py"""
import json, sqlite3, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: F401  (test-only oracle kaydı)
import cv2, numpy as np
from sim.cachefmt import write_cache
from sim.core import direction_of, sector_of
from sim.scenario import load_scenario, run_scenario
from sim.tracker import IdAlloc, Tracker
from sim.core import Det

N, GAP = 80, range(30, 40)

def make_ds(root):
    for seq in ("20190925_111757_1_1", "20190925_111757_1_2"):
        for mod, (W, H) in {"infrared": (160, 120), "visible": (320, 180)}.items():
            d = Path(root) / "test" / seq; d.mkdir(parents=True, exist_ok=True)
            vw = cv2.VideoWriter(str(d / f"{mod}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H))
            ex, rc, s = [], [], W / 160
            for i in range(N):
                w, h, cx, cy = (10 + .2 * i) * s, (8 + .15 * i) * s, (20 + 1.5 * i) * s, 60 * H / 120
                fr = np.random.RandomState(i).randint(0, 40, (H, W, 3), np.uint8)
                if i in GAP: ex.append(0); rc.append([])
                else:
                    x, y = int(cx - w / 2), int(cy - h / 2)
                    fr[y:y + int(h), x:x + int(w)] = 255
                    ex.append(1); rc.append([x, y, int(w), int(h)])
                vw.write(fr)
            vw.release()
            json.dump({"exist": ex, "gt_rect": rc}, open(d / f"{mod}.json", "w"))

def sc(root, det, trk=None, sensors=("infrared", "visible")):
    return {"name": "t", "dataset_root": str(root), "sensors": list(sensors), "gap_s": 30, "_base": str(root),
            "detector": det, "tracker": trk or {}, "clips": ["20190925_111757_1_1", "20190925_111757_1_2"]}

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp); make_ds(tmp / "ds")
    # 1) oracle: kusursuz tespit, tek iz, gecikme = confirm_hits-1
    s, res = run_scenario(sc(tmp / "ds", {"mode": "oracle"}), tmp / "o")
    for sensor, a in s.items():
        assert a["det_recall"] == 1 and a["det_precision"] == 1 and a["fa_frame_rate"] == 0, (sensor, a)
        assert a["tracks_confirmed"] == 2 and a["tracks_false"] == 0 and a["track_recall"] == 1.0, (sensor, a)
        assert a["fragmentation_mean"] == 1 and a["latency_median_s"] == 2 / 20, (sensor, a)
    # 2) olay deposu: ajanın gördüğü şema, alanlar, GT sızıntısı yok
    con = sqlite3.connect(tmp / "o" / "events.db")
    assert {r[0] for r in con.execute("select name from sqlite_master where type='table'")} == {"meta", "clips", "tracks", "track_points"}
    cols = [r[1] for r in con.execute("pragma table_info(tracks)")] + [r[1] for r in con.execute("pragma table_info(track_points)")]
    assert not [c for c in cols if "gt" in c or "true" in c], cols
    assert con.execute("select count(*) from track_points").fetchone()[0] == con.execute("select sum(n_det) from tracks").fetchone()[0]
    t = con.execute("select approach, direction, entry_sector, exit_sector, status, speed_mean from tracks where sensor='infrared'").fetchone()
    assert t[:2] == ("approaching", "right") and t[4] == "open" and t[5] > 0, t
    st = [r[0] for r in con.execute("select start_ts from clips where sensor='infrared' order by start_ts")]
    en = [r[0] for r in con.execute("select end_ts from clips where sensor='infrared' order by start_ts")]
    from datetime import datetime as D
    assert (D.fromisoformat(st[1]) - D.fromisoformat(en[0])).total_seconds() == 30 and st[0].startswith("2019-09-25T11:17:57")
    meta = dict(con.execute("select key,value from meta").fetchall())
    assert meta["det_thr"] == "0.25" and meta["confirm_hits"] == "3" and meta["max_age"] == "20" and meta["detector_mode"] == "oracle" and meta["detector_fallback"] == "0", meta
    assert json.load(open(tmp / "o" / "run.json"))["summary"]["infrared"]["det_ms_mean"] is not None
    ec = sqlite3.connect(tmp / "o" / "eval.db")
    assert ec.execute("select count(*) from frame_eval").fetchone()[0] == 2 * 2 * N
    # 3) boşluk > max_age: iz parçalanır
    s2, _ = run_scenario(sc(tmp / "ds", {"mode": "oracle"}, {"max_age": 5}, ("infrared",)), tmp / "f")
    assert s2["infrared"]["fragmentation_mean"] == 2, s2
    # 4) gürültülü mod: deterministik, hata ekler
    noisy = {"mode": "noisy", "base": "oracle", "noise": {"miss_rate": .3, "mean_burst": 6, "jitter": .1, "fa_per_hour": 36000, "seed": 3}}
    a1, _ = run_scenario(sc(tmp / "ds", noisy), tmp / "n1"); a2, _ = run_scenario(sc(tmp / "ds", noisy), tmp / "n2")
    assert a1 == a2, "aynı seed aynı sonucu vermeli"
    assert a1["infrared"]["det_recall"] < 0.95 and a1["infrared"]["det_precision"] < 1, a1
    # 5) önbellek modu: kendi tespitlerimizi yaz, 1 sahte tespit ekle
    for seq in ("20190925_111757_1_1", "20190925_111757_1_2"):
        for mod in ("infrared", "visible"):
            src = json.load(open(tmp / "ds" / "test" / seq / f"{mod}.json")); W, H = (160, 120) if mod == "infrared" else (320, 180)
            dets = [([[0.9, (x + w / 2) / W, (y + h / 2) / H, w / W, h / H]] if e else []) for e, (x, y, w, h) in
                    zip(src["exist"], [r or [0, 0, 0, 0] for r in src["gt_rect"]])]
            dets[35] = [[0.9, .5, .9, .05, .05]]                       # gap içinde tek kare yanlış tespit
            write_cache(tmp / "c" / mod / f"{seq}.json.gz", {"seq": seq}, dets)
    s5, _ = run_scenario(sc(tmp / "ds", {"mode": "cache", "cache_dir": str(tmp / "c")}), tmp / "c5")
    a = s5["infrared"]
    assert round(a["det_precision"] * (a["det_precision"] and 1), 4) < 1 and a["tracks_false"] == 0 and a["fa_frame_rate"] == 0.1, a  # 1/10 gap karesi
    # 6) YAML yükleme
    y = tmp / "s.yaml"; y.write_text(f"name: y\ndataset_root: {tmp/'ds'}\nsensors: [infrared]\ndetector: {{mode: oracle}}\nclips:\n  - 20190925_111757_1_1\n")
    s6, _ = run_scenario(load_scenario(y), tmp / "y"); assert s6["infrared"]["clips"] == 1

# 7) takipçi: tek kare yanlış tespit asla onaylanmaz; yön/sektör yardımcıları
ids = IdAlloc(); tr = Tracker(det_thr=.25, confirm_hits=3, ids=ids)
tr.update(0, [Det(.9, .5, .5, .05, .05)])
for f in range(1, 10): assert not tr.update(f, []).newly_confirmed
assert ids.n == 0
assert direction_of(1, 0, .05) == "right" and direction_of(0, -1, .05) == "up" and direction_of(.01, 0, .05) == "stationary"
assert sector_of(.1, .1) == "top_left" and sector_of(.5, .5) == "center" and sector_of(1.0, 1.0) == "bottom_right"
# düz klip düzeni (<kök>/<sekans>, depodaki scenarios/klipler gibi) ve tam veri seti düzeni
from sim.sources import find_seq_dir
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp); make_ds(tmp / "ds")
    (tmp / "duz").mkdir(); (tmp / "ds" / "test" / "20190925_111757_1_1").rename(tmp / "duz" / "20190925_111757_1_1")
    assert find_seq_dir(tmp / "duz", "20190925_111757_1_1") == tmp / "duz" / "20190925_111757_1_1"
    assert find_seq_dir(tmp / "ds", "20190925_111757_1_2") == tmp / "ds" / "test" / "20190925_111757_1_2"
    try: find_seq_dir(tmp / "duz", "20190925_111757_1_1", split="val"); raise AssertionError("split verilince düz düzen aranmamalı")
    except FileNotFoundError: pass
    s2 = sc(tmp / "duz", {"mode": "oracle"}, sensors=("infrared",)); s2["clips"] = ["20190925_111757_1_1"]
    _, r2 = run_scenario(s2, tmp / "d")
    assert r2[0]["clip"] == "20190925_111757_1_1" and r2[0]["tracks_confirmed"] >= 1

print("sim testleri: tümü geçti")
