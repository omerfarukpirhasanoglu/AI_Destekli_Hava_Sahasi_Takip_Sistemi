"""Ajan katmanı testleri: sahte OpenAI uyumlu SLM + gerçek olay deposu.  python tests/test_agent.py"""
import json, os, re, runpy, socket, sys, tempfile, threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["AIRWATCH_LLM_FILE"] = str(Path(tempfile.mkdtemp()) / "llm.json")
os.environ["AIRWATCH_NO_WARMUP"] = "1"
os.environ["AIRWATCH_AGENT"] = "legacy"                            # bu dosya eski araç döngüsünü sınar; niyet hattı: test_assistant.py
g = runpy.run_path(str(ROOT / "tests" / "test_app.py"))            # sentetik veri seti + sunucu (test_app testleri de koşar)
c, body, LIVE = g["c"], g["body"], g["LIVE"]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _j(self, o): b = json.dumps(o).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self._j({"data": [{"id": "fake-gemma"}]})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); ms = req["messages"]
        assert req.get("tools") and ms[0]["role"] == "system"
        n = sum(m["role"] == "tool" for m in ms); lt = json.loads(ms[-1]["content"]) if ms[-1]["role"] == "tool" else None
        q = next(m["content"] for m in reversed(ms) if m["role"] == "user")
        call = lambda name, a: {"role": "assistant", "content": None, "tool_calls": [{"id": f"x{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(a)}}]}
        say = lambda t: {"role": "assistant", "content": t}
        if "saat" in q: m = say(re.search(r"sanal saattir: ([\d\- :]+)\.", ms[0]["content"]).group(1))
        elif "bozuk" in q: m = call("count_tracks", {"time_preset": "yok"}) if n == 0 else call("count_tracks", {"time_preset": "all"}) if n == 1 else say(f"{lt['total']} iz")
        elif "bilinmeyen" in q: m = call("uc_ucuk", {}) if n == 0 else say("araç yok")
        elif "detay" in q: m = call("get_track_details", {"track_id": 1}) if n == 0 else say(json.dumps(lt)[:40])
        elif "kaç" in q: m = call("count_tracks", {"time_preset": "all"}) if n == 0 else say(f"{lt['total']} iz var.")
        else: m = say("Merhaba.")
        self._j({"choices": [{"message": m}], "usage": {"prompt_tokens": 11, "completion_tokens": 7}})


srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
r = c.post("/api/llm", json={"base_url": f"http://127.0.0.1:{srv.server_address[1]}", "model": "fake"}).json()
assert r["status"] == {"ok": True, "models": ["fake-gemma"]}, r
D = c.post("/api/run", json=body()).json(); rid = D["run"]; T = D["tracks"][0]
BEFORE, MID, END = "2019-09-25T11:17:57.050", "2019-09-25T11:17:58.500", "2019-09-25T11:18:05.000"       # onaydan önce / iz sürerken / bittikten sonra
ask = lambda q, now=END, **k: c.post("/api/chat", json={"run": rid, "message": q, "now": now, **k})
assert T["confirm_ts"] > BEFORE and T["first_seen"] < MID < T["last_seen"] < END
# 1) nedensellik: aynı soru, farklı 'şimdi'
a, b, e = (ask("kaç iz var", t).json() for t in (BEFORE, MID, END))
assert (a["answer"], b["answer"], e["answer"]) == ("0 iz var.", "1 iz var.", "1 iz var."), (a, b, e)
assert a["trace"][0]["tool"] == "count_tracks" and a["trace"][0]["args"] == {"time_preset": "all"} and e["tokens"]["prompt"] > 0 and e["error"] is None
assert ask("saat kaç", MID).json()["answer"] == "2019-09-25 11:17:58"                                  # sanal saat sistem prompt'una gidiyor
# 2) gelecek sızmaz: onaydan önce iz yok, sürerken kısmi, bittikten sonra tam
d0, d1, d2 = (ask("detay", t).json()["trace"][0]["result"] for t in (BEFORE, MID, END))
assert d0["error"] == "track_not_found" and d1["status"] == "active" and d2["status"] == "ended" and d1["n_points"] < d2["n_points"], (d0, d1["n_points"], d2["n_points"])
assert d1["last_seen"] < d2["last_seen"] and d1["duration_s"] < d2["duration_s"]
# 3) hatalı argüman ve bilinmeyen araç: ajan hata görür, çökmez
x = ask("bozuk argüman").json(); assert [t["result"].get("error") for t in x["trace"]] == ["invalid_call", None] and x["answer"] == "1 iz", x
y = ask("bilinmeyen araç").json(); assert y["trace"][0]["result"]["error"] == "invalid_call" and "bilinmeyen araç" in y["trace"][0]["result"]["details"][0] and y["answer"] == "araç yok"
assert ask("selam").json()["trace"] == [] and ask("selam").json()["answer"] == "Merhaba."
# 4) uç durumlar
assert c.post("/api/chat", json={"run": "yok", "message": "x"}).status_code == 404 and ask("x", "saçma").status_code == 400
s = socket.socket(); s.bind(("127.0.0.1", 0)); dead = s.getsockname()[1]; s.close()
c.post("/api/llm", json={"base_url": f"http://127.0.0.1:{dead}", "model": "x"})
z = ask("kaç iz").json(); assert z["answer"] is None and "bağlanılamadı" in z["error"], z
c.post("/api/llm", json={"base_url": f"http://127.0.0.1:{srv.server_address[1]}", "model": "fake"})
# 5) araçlar doğrudan (olay deposu): filtreler, sektörler, durum
import sqlite3
from sim.agent_tools import run_tool, validate, TOOLS_SPEC
con = sqlite3.connect(LIVE[rid]["out"] / "events.db"); con.row_factory = sqlite3.Row; now = datetime.fromisoformat(MID)
q = lambda **a: run_tool(con, "query_tracks", {"time_preset": "all", **a}, now)["total_matches"]
assert q() == 1 and q(approach="steady") == 1 and q(approach="approaching") == 0 and q(direction="right") == 1 and q(direction="left") == 0
assert q(sector="mid_left") == 1 and q(sector="top_left") == 0 and q(sensor="visible") == 0
assert run_tool(con, "query_tracks", {"min_confidence": 1.5}, now)["error"] == "invalid_call"          # aralık dışı artık sessizce kırpılmaz
assert run_tool(con, "query_tracks", {"limit": 0}, now)["error"] == "invalid_call" and run_tool(con, "query_tracks", {"limit": 51}, now)["error"] == "invalid_call"
assert q(status="active") == 1 and q(status="ended") == 0 and q(since="2019-09-25 11:17:58", until="2019-09-25 11:18:30") == 1
assert q(since="2019-09-25 11:18:30") == 0 and q(until="2019-09-25 11:17:50") == 0           # pencere iz ile kesişmiyorsa yok
assert run_tool(con, "query_tracks", {"since": "dün"}, now)["error"] == "invalid_call" and run_tool(con, "query_tracks", {"since": "2019-09-25 12:00:00", "until": "2019-09-25 11:00:00"}, now)["error"] == "invalid_call"
# 'ended' nedenseldir: son tespit anında iz henüz kapanmadı; klip bitince (ya da max_age sonrası) biter
last = datetime.fromisoformat(T["last_seen"]); clip_end = datetime.fromisoformat(con.execute("select max(end_ts) from clips").fetchone()[0])
from datetime import timedelta
assert run_tool(con, "get_track_details", {"track_id": 1}, last)["status"] == "active" and run_tool(con, "get_track_details", {"track_id": 1}, clip_end)["status"] == "ended"
assert run_tool(con, "count_tracks", {"time_preset": "all", "group_by": "sensor"}, now)["groups"] == {"infrared": 1}
assert len(run_tool(con, "list_sectors", {}, now)["sectors"]) == 9 and run_tool(con, "cannot_answer", {"reason": "unsupported"}, now)["status"] == "declined"
st = run_tool(con, "get_system_status", {}, now); assert st["tracks_known"] == 1 and st["tracks_active"] == 1 and st["detector_mode"] == "oracle" and st["max_age"] == "20" and st["det_thr"] == "0.25" and st["warnings"] == [], st
assert validate("query_tracks", {"time_preset": "custom"}) and not validate("query_tracks", {"time_preset": "custom", "custom_minutes_ago": 3}) and len(TOOLS_SPEC) == 7
# 6) dashboard
dd = c.get("/api/dashboard").json()
assert {t["name"] for t in dd["tools"] if not t["planned"] and t.get("kind") == "low_level"} == {"query_tracks", "count_tracks", "get_track_details", "get_system_status", "list_sectors", "propose_alert_rule", "cannot_answer"}
assert [t["name"] for t in dd["tools"] if t["planned"]] == [] and any(t["name"] == "classify_track" for t in dd["tools"]) and next(t for t in dd["tools"] if t["name"] == "count_tracks")["calls"] >= 4
assert dd["chat_total"] >= 9 and dd["llm"]["status"]["ok"] and dd["runs"] and dd["runs"][-1]["mode"] == "oracle" and dd["median_ms"] is not None
assert "Dashboard" in c.get("/dashboard.html").text and "dashboard.html" in c.get("/").text
print("ajan testleri: tümü geçti")
