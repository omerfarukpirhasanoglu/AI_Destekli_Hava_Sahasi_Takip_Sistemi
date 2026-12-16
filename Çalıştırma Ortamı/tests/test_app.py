"""Sunucu testleri (sentetik veriyle): python tests/test_app.py"""
import json, os, sys, tempfile
from pathlib import Path
tmp = Path(tempfile.mkdtemp())
os.environ["AIRWATCH_SCENARIOS"], os.environ["AIRWATCH_RUNS"] = str(tmp / "scn"), str(tmp / "runs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: F401  (test-only oracle kaydı)
import cv2, numpy as np
from fastapi.testclient import TestClient
seq, (W, H, N) = "20190925_111757_1_1", (160, 120, 60)
d = tmp / "ds" / "test" / seq; d.mkdir(parents=True)
vw = cv2.VideoWriter(str(d / "infrared.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H)); ex, rc = [], []
for i in range(N):
    fr = np.random.RandomState(i).randint(0, 40, (H, W, 3), np.uint8)
    if 20 <= i < 26: ex.append(0); rc.append([])
    else: x = 20 + 2 * i; fr[50:64, x:x + 20] = 255; ex.append(1); rc.append([x, 50, 20, 14])
    vw.write(fr)
vw.release(); json.dump({"exist": ex, "gt_rect": rc}, open(d / "infrared.json", "w"))
(tmp / "scn").mkdir()
(tmp / "scn" / "t.yaml").write_text(f"name: t\ndataset_root: {tmp/'ds'}\nsensors: [infrared]\ndetector: {{mode: oracle}}\nclips:\n  - {seq}\n")
(tmp / "scn" / "bad.yaml").write_text(f"name: bad\ndataset_root: /yok/boyle/yol\nclips:\n  - {seq}\n")
from app.server import app, LIVE
c = TestClient(app)
body = lambda **k: {"scenario": "t.yaml", "clip": seq, "sensor": "infrared", **k}
s = c.get("/api/scenarios").json(); assert {x["file"]: x["dataset_ok"] for x in s} == {"t.yaml": True, "bad.yaml": False}, s
assert "Airwatch" in c.get("/").text or "<html" in c.get("/").text.lower()
r = c.post("/api/run", json=body()); assert r.status_code == 200, r.text; D = r.json()
assert D["meta"]["n"] == N and len(D["dets"]) == N and len(D["gt"]) == N and len(D["status"]) == N, D["meta"]
assert D["status"][:20] == "1" * 20 and D["status"][20:26] == "0" * 6, D["status"]       # oracle: kusursuz, boşlukta hiçbir şey
assert len(D["tracks"]) == 1 and D["tracks"][0]["approach"] in ("approaching", "steady", "receding") and D["tracks"][0]["track_id"] == 1, D["tracks"]
assert D["summary"]["det_recall"] == 1 and D["summary"]["tracks_false"] == 0 and D["meta"]["mode"] == "oracle"
assert set(D["pt"]) <= {str(i) for i in range(N)} and len(D["pt"]) > 40
for i in (0, 1, 2, 3, 40, 5, 59):                                                       # ardışık ve atlamalı kare istekleri
    j = c.get(f"/api/frame/{D['run']}/{i}.jpg"); assert j.status_code == 200 and j.content[:2] == b"\xff\xd8", (i, j.status_code)
assert c.get(f"/api/frame/{D['run']}/500.jpg").status_code == 404 and c.get("/api/frame/yok/0.jpg").status_code == 404
n = c.post("/api/run", json=body(detector={"mode": "noisy", "base": "oracle", "noise": {"miss_rate": .4, "mean_burst": 6, "seed": 1}})).json()
assert n["summary"]["det_recall"] < 1 and n["meta"]["mode"] == "noisy"
assert c.post("/api/run", json=body(clip="yok")).status_code == 404
assert c.post("/api/run", json={**body(), "scenario": "bad.yaml"}).status_code == 400
e = c.post("/api/run", json=body(detector={"mode": "cache", "cache_dir": "yok"})); assert e.status_code == 400 and "yok" in e.text, e.text
first = D["run"]
for _ in range(5): c.post("/api/run", json=body())
assert len(LIVE) <= 4 and first not in LIVE and not (tmp / "runs" / first).exists()   # eski koşular temizlenir
print("sunucu testleri: tümü geçti")
