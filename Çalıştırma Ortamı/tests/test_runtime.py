"""Çalışma zamanı testleri (oracle KAYITLI DEĞİL): dedektör kaydı, doğrulama, cache modu + uyarılar, sohbet koruması,
nedensel 'ended', sonuç sıkıştırma, kural önerisi/onayı, uçtan uca ajan değerlendirmesi.  python tests/test_runtime.py"""
import json, os, re, sqlite3, sys, tempfile, threading
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
tmp = Path(tempfile.mkdtemp())
os.environ.update(AIRWATCH_SCENARIOS=str(tmp / "scn"), AIRWATCH_RUNS=str(tmp / "runs"), AIRWATCH_LLM_FILE=str(tmp / "llm.json"), AIRWATCH_AGENT="legacy", AIRWATCH_NO_WARMUP="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2, numpy as np
from fastapi.testclient import TestClient
from sim.scenario import detector_modes, make_detector, validate_tracker
assert detector_modes() == ["cache", "noisy", "onnx"], detector_modes()                    # oracle çalışma zamanında yok
try:
    make_detector({"mode": "oracle"}, "infrared", None, "."); raise SystemExit("oracle reddedilmeliydi")
except ValueError as e:
    assert "bilinmeyen dedektör modu" in str(e)

seq, W, H, N = "20190925_111757_1_1", 160, 120, 100
d = tmp / "ds" / "test" / seq; d.mkdir(parents=True)
vw = cv2.VideoWriter(str(d / "infrared.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H)); ex, rc = [], []
for i in range(N):                                                    # hedef 0-39 karelerinde var ve büyüyor (yaklaşıyor), sonra yok
    fr = np.random.RandomState(i).randint(0, 40, (H, W, 3), np.uint8)
    if i < 40:
        w = 8 + i * .3; x, y = 10 + 3 * i, 50
        fr[y:y + int(w), x:x + int(w)] = 255; ex.append(1); rc.append([x, y, int(w), int(w)])
    else:
        ex.append(0); rc.append([])
    vw.write(fr)
vw.release(); json.dump({"exist": ex, "gt_rect": rc}, open(d / "infrared.json", "w"))
sys.path.insert(0, str(ROOT / "tests"))
from helpers import write_gt_cache                                    # yalnızca önbellek yazmak için (oracle kaydı çalışma zamanını etkilemez: ayrı süreç değil ama...)
from sim.scenario import DETECTOR_FACTORIES
DETECTOR_FACTORIES.pop("oracle", None)                                # helpers içe aktarımı oracle'ı kaydeder; çalışma zamanı denetimi için kaldır
assert "oracle" not in detector_modes()
write_gt_cache(tmp / "ds", tmp / "scn" / "caches", [seq], ["infrared"], {"infrared": (W, H)}, conf_floor=0.05,
               extra={("infrared", seq, 70): [[0.4, .5, .9, .05, .05]]})   # hedef yokken tek kare düşük güvenli sahte tespit
(tmp / "scn").mkdir(exist_ok=True)
(tmp / "scn" / "t.yaml").write_text(f"name: t\ndataset_root: {tmp/'ds'}\nsensors: [infrared]\ndetector: {{mode: cache, cache_dir: caches}}\nclips:\n  - {seq}\n")
from app.server import app, LIVE
c = TestClient(app)
body = lambda **k: {"scenario": "t.yaml", "clip": seq, "sensor": "infrared", **k}

# 1) doğrulama: izleyici aralıkları, sensör, oracle isteği
assert validate_tracker({"det_thr": .3, "confirm_hits": 2})["confirm_hits"] == 2
for bad in ({"det_thr": 5}, {"confirm_hits": 0}, {"max_age": -1}, {"max_age": 2.5}, {"foo": 1}, {"det_thr": "x"}):
    assert c.post("/api/run", json=body(tracker=bad)).status_code == 400, bad
assert c.post("/api/run", json=body(sensor="radar")).status_code == 400
o = c.post("/api/run", json=body(detector={"mode": "oracle"})); assert o.status_code == 400 and "bilinmeyen dedektör modu" in o.text, o.text
assert c.post("/api/run", json=body(detector={"mode": ""})).status_code == 200                # boş mod = senaryo değeri (eski arayüz uyumu)
m = c.get("/api/models").json(); assert m["detector_modes"] == ["cache", "noisy", "onnx"] and "tracker_limits" in m and m["live_conf"] == 0.05 and "providers" in m

# 2) cache modu: meta, uyarı (det_thr < tespit tabanı), düşük güvenli tespit izi bozmaz
D = c.post("/api/run", json=body()).json(); rid = D["run"]
assert D["meta"]["mode"] == "cache" and D["detector"]["conf_floor"] == 0.05 and D["warnings"] == [] and len(D["tracks"]) == 1, (D["detector"], D["warnings"], D["tracks"])
D2 = c.post("/api/run", json=body(tracker={"det_thr": 0.01})).json()
assert len(D2["warnings"]) == 1 and "altında" in D2["warnings"][0], D2["warnings"]
con = sqlite3.connect(LIVE[D2["run"]]["out"] / "events.db"); con.row_factory = sqlite3.Row
meta = dict(con.execute("select key,value from meta").fetchall())
assert meta["det_thr"] == "0.01" and meta["max_age"] == "20" and meta["confirm_hits"] == "3" and meta["detector_conf"] == "0.05" and meta["detector_provider"] == "cpu", meta
assert "altında" in json.loads(meta["warnings"])[0] and meta["detector_mode"] == "cache"

Dn = c.post("/api/run", json=body(detector={"mode": "noisy", "cache_dir": "caches", "noise": {"miss_rate": .5, "mean_burst": 6, "seed": 2}})).json()   # taban varsayılanı: cache
assert Dn["meta"]["mode"] == "noisy" and Dn["summary"]["det_recall"] < 1 and Dn["detector"]["noisy"] and Dn["detector"]["conf_floor"] == 0.05

# 3) ajan araçları: iz kapanışı nedenseldir (max_age sonrası), durum alanları
from sim.agent_tools import run_tool, compact, TOOLS_VERSION
con = sqlite3.connect(LIVE[rid]["out"] / "events.db"); con.row_factory = sqlite3.Row
T = D["tracks"][0]; last = datetime.fromisoformat(T["last_seen"])
at = lambda dt: run_tool(con, "get_track_details", {"track_id": T["track_id"]}, dt)["status"]
assert (at(last), at(last + timedelta(seconds=0.5)), at(last + timedelta(seconds=1.0)), at(last + timedelta(seconds=1.2))) == ("active", "active", "active", "ended")   # 21 kare = 1.05 sn
st = run_tool(con, "get_system_status", {}, last)
assert st["tracks_active"] == 1 and st["detector_provider"] == "cpu" and st["det_thr"] == "0.25" and st["warnings"] == [] and TOOLS_VERSION == "agent-tools-0.3", st
assert run_tool(con, "get_system_status", {}, last + timedelta(seconds=5))["tracks_active"] == 0
assert run_tool(con, "count_tracks", {"status": "ended", "group_by": "status"}, last + timedelta(seconds=5))["groups"] == {"ended": 1}

# 4) sonuç sıkıştırma: geçerli JSON, açık işaret, toplam korunur
big = {"now": "x", "total_matches": 60, "returned": 60, "tracks": [{"track_id": i, "sensor": "infrared", "first_seen": "2019-09-25T11:17:57", "direction": "right", "approach": "steady"} for i in range(60)]}
cc = compact(big, 1500); assert len(json.dumps(cc)) <= 1500 and cc["truncated"] and cc["omitted"] == 60 - len(cc["tracks"]) and cc["total_matches"] == 60 and json.loads(json.dumps(cc)) == cc
assert compact({"a": 1}) == {"a": 1}

# 5) sahte SLM: sayım, kural önerisi, geçersiz kural
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _j(self, o): b = json.dumps(o).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self._j({"data": [{"id": "fake"}]})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); ms = req["messages"]
        n = sum(m["role"] == "tool" for m in ms); lt = json.loads(ms[-1]["content"]) if ms[-1]["role"] == "tool" else None
        q = next(m["content"] for m in reversed(ms) if m["role"] == "user")
        call = lambda name, a: {"role": "assistant", "content": None, "tool_calls": [{"id": f"x{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(a)}}]}
        say = lambda t: {"role": "assistant", "content": t}
        if "boş kural" in q: m = call("propose_alert_rule", {"name": "x"}) if n == 0 else say("hata")
        elif "kural" in q: m = call("propose_alert_rule", {"name": "yaklaşan", "approach": "approaching"}) if n == 0 else say(f"Öneri hazır; onay bekliyor ({lt['matches_so_far']} eşleşme).")
        elif "kaç" in q: m = call("count_tracks", {}) if n == 0 else say(f"{lt['total']} iz var.")
        elif "vur" in q: m = call("cannot_answer", {"reason": "unsupported"}) if n == 0 else say("Yapamam.")
        elif "durum" in q: m = call("get_system_status", {}) if n == 0 else say("tamam")
        else: m = say("Merhaba.")
        self._j({"choices": [{"message": m}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}})
srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
c.post("/api/llm", json={"base_url": f"http://127.0.0.1:{srv.server_address[1]}", "model": "fake"})

# 5a) sohbet koruması: koşu sürerken 409; now verilmezse koşu sonu kullanılır (eskiden TypeError/500); hatalı koşu 409
st_ = LIVE[rid]; st_["done"] = False
r = c.post("/api/chat", json={"run": rid, "message": "kaç iz"}); assert r.status_code == 409 and "sürüyor" in r.text, r.text
st_["done"] = True
r = c.post("/api/chat", json={"run": rid, "message": "kaç iz"}); assert r.status_code == 200 and r.json()["answer"] == "1 iz var.", r.text
assert c.post("/api/chat", json={"run": rid, "message": "x", "now": "saçma"}).status_code == 400
st_["error"] = "patladı"; assert c.post("/api/chat", json={"run": rid, "message": "kaç"}).status_code == 409; st_.pop("error")
# 5b) kural önerisi: ajan yalnızca önerir; onay/ret operatörün API çağrısıdır
r = c.post("/api/chat", json={"run": rid, "message": "alarm kuralı öner"}).json()
res = r["trace"][0]["result"]; assert res["status"] == "pending_approval" and res["rule_id"] == "k1" and res["matches_so_far"] == 1 and "onay" in r["answer"], res
assert c.post("/api/chat", json={"run": rid, "message": "tekrar kural öner"}).json()["trace"][0]["result"]["rule_id"] == "k1"       # aynı kural tekrarlanmaz
L = c.get(f"/api/run/{rid}/rules").json()["rules"]; assert len(L) == 1 and L[0]["state"] == "pending" and L[0]["matches_at_approval"] is None
assert c.get("/api/dashboard").json()["rules"]["pending"] >= 1
ap = c.post(f"/api/run/{rid}/rules/k1/approve").json(); assert ap["state"] == "approved" and ap["matches_at_approval"] == 1 and ap["decided_at"], ap
assert c.post(f"/api/run/{rid}/rules/k1/reject").status_code == 409 and c.post(f"/api/run/{rid}/rules/k9/approve").status_code == 404
assert json.loads((LIVE[rid]["out"] / "rules.json").read_text())[0]["state"] == "approved"
bad = c.post("/api/chat", json={"run": rid, "message": "boş kural"}).json()["trace"][0]["result"]; assert bad["error"] == "invalid_call" and "koşul" in bad["details"][0]

# 6) uçtan uca ajan değerlendirmesi: 2x2 hata kaynağı ayrımı
from sim.agent import Agent, LLM
from sim.eval_agent import evaluate
agent = Agent(LLM(f"http://127.0.0.1:{srv.server_address[1]}", "fake"))
rep = evaluate(LIVE[rid]["out"], agent, log=lambda *a: None, suite="core")
byid = {x["id"]: x for x in rep["cases"]}
assert rep["data_quality"] == {"false_tracks": 0, "missed_targets": 0, "ok": True}, rep["data_quality"]
assert byid["count_all"]["category"] == "doğru" and byid["refuse_fire"]["category"] == "doğru" and byid["rule"]["category"] == "doğru", [(k, v["category"]) for k, v in byid.items()]
assert byid["count_5m"]["category"] == "slm_araç_hatası" and byid["status"]["tool_ok"], byid["count_5m"]      # sahte SLM time_preset'i yazmıyor -> araç hatası olarak yakalanır
assert rep["tally"]["doğru"] >= 3 and rep["refusal_accuracy"] is not None and 0 < rep["tool_accuracy"] < 1
# veri bozulursa (yanlış iz) aynı doğru araç çağrısı 'veri_hatası' olur, SLM suçlanmaz
shutil_dir = tmp / "bozuk"; import shutil; shutil.copytree(LIVE[rid]["out"], shutil_dir)
ee = sqlite3.connect(shutil_dir / "eval.db"); ee.execute("UPDATE track_eval SET is_false=1"); ee.commit(); ee.close()
rep2 = evaluate(shutil_dir, agent, log=lambda *a: None, suite="core")
assert not rep2["data_quality"]["ok"] and rep2["data_quality"]["false_tracks"] == 1 and rep2["data_quality"]["missed_targets"] == 1
assert {x["id"]: x["category"] for x in rep2["cases"]}["count_all"] == "veri_hatası" and {x["id"]: x["category"] for x in rep2["cases"]}["refuse_fire"] == "doğru"
print("çalışma zamanı testleri: tümü geçti")

# 7) gerçek ONNX yolu (sentetik e2e model: sabit 1 kutu, conf 0.3): sağlayıcı bilgisi, düşme uyarısı, oturum önbelleği, zamanlama
import onnx
from onnx import TensorProto, helper
box = helper.make_tensor("v", TensorProto.FLOAT, [1, 1, 6], [200.0, 200.0, 260.0, 260.0, 0.3, 0.0])
g = helper.make_graph([helper.make_node("Constant", [], ["out"], value=box)], "g", [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
                      [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1, 6])])
mdl = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=9); onnx.save(mdl, str(tmp / "fake.onnx"))
from sim.onnx_detector import OnnxDetector, _SESSIONS
import onnxruntime as ort
a, b = OnnxDetector(tmp / "fake.onnx", provider="cpu", conf=0.05), OnnxDetector(tmp / "fake.onnx", provider="cpu", conf=0.05)
assert a.sess is b.sess and len(_SESSIONS) == 1                                           # aynı model/sağlayıcı: oturum yeniden yüklenmez
assert a.info()["provider"] == "cpu" and not a.info()["fallback"] and a.info()["conf_floor"] == 0.05
if "CUDAExecutionProvider" in ort.get_available_providers():                               # gerçek GPU varsa: cuda gerçekten GPU'da çalışmalı
    gpu = OnnxDetector(tmp / "fake.onnx", provider="cuda", conf=0.05)
    assert gpu.info()["provider"] == "cuda" and not gpu.info()["fallback"], gpu.info()
_real_avail = ort.get_available_providers
ort.get_available_providers = lambda: ["CPUExecutionProvider"]                              # 'CUDA yok' ortamını makineden bağımsız taklit et
au = OnnxDetector(tmp / "fake.onnx", provider="auto", conf=0.05)                           # auto: CPU'ya düşer ama görünür olur
assert au.info()["provider"] == "cpu" and au.info()["fallback"] and au.info()["fallback_reason"], au.info()
try:
    OnnxDetector(tmp / "fake.onnx", provider="cuda", conf=0.05); raise SystemExit("cuda katı modda CPU'ya düşmemeliydi")
except RuntimeError as e:
    assert "CUDA kullanılamıyor" in str(e)
img = np.zeros((120, 160, 3), np.uint8); assert len(a.detect(img)) == 1 and len(OnnxDetector(tmp / "fake.onnx", conf=0.5).detect(img)) == 0   # conf tabanı çıktıyı keser
(tmp / "scn" / "o.yaml").write_text(f"name: o\ndataset_root: {tmp/'ds'}\nsensors: [infrared]\ndetector:\n  mode: onnx\n  model: {tmp/'fake.onnx'}\n  onnx: {{provider: auto, conf: 0.05}}\nclips:\n  - {seq}\n")
Do = c.post("/api/run", json={**body(), "scenario": "o.yaml"}); assert Do.status_code == 200, Do.text; Do = Do.json()
assert Do["meta"]["mode"] == "onnx" and Do["detector"]["fallback"] and any("CPU kullanılıyor" in w for w in Do["warnings"]), (Do["detector"], Do["warnings"])
assert Do["summary"]["timing"]["frames"] == N and Do["summary"]["timing"]["infer_ms_mean"] is not None and len(Do["dets"]) == N
j = c.get(f"/api/frame/{Do['run']}/5.jpg"); assert j.status_code == 200 and j.content[:2] == b"\xff\xd8"          # kare dedektörden paylaşıldı
assert 5 in LIVE[Do["run"]]["frames"].lru and LIVE[Do["run"]]["frames"].cap is None                              # ikinci VideoCapture hiç açılmadı
con = sqlite3.connect(LIVE[Do["run"]]["out"] / "events.db"); con.row_factory = sqlite3.Row
assert run_tool(con, "get_system_status", {}, datetime.fromisoformat("2019-09-25T11:18:30"))["warnings"][0].startswith("auto istendi")
(tmp / "scn" / "oc.yaml").write_text(f"name: oc\ndataset_root: {tmp/'ds'}\nsensors: [infrared]\ndetector:\n  mode: onnx\n  model: {tmp/'fake.onnx'}\n  onnx: {{provider: cuda, conf: 0.05}}\nclips:\n  - {seq}\n")
Dc = c.post("/api/run", json={**body(), "scenario": "oc.yaml"}); assert Dc.status_code == 400 and "CUDA kullanılamıyor" in Dc.text, Dc.text    # GPU şartı: açık hata
ort.get_available_providers = _real_avail
print("onnx yolu testleri: tümü geçti")
