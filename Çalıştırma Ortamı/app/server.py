"""Airwatch arayüz sunucusu. Proje klasöründen:  python -m uvicorn app.server:app --port 8000  ->  http://127.0.0.1:8000

Tek yürütme yolu: `/api/run` (bekleyen) ve `/api/run/live` (SSE) aynı `_execute_run` işlevini kullanır; fark yalnızca olay kuyruğudur.
Çalışma zamanında dedektör yalnızca gerçek model çıktısıdır (onnx | cache | noisy); gerçek referanslı 'oracle' yoktur."""
import json
import os
import queue
import shutil
import sqlite3
import threading
import time
import traceback
import uuid
from collections import OrderedDict, deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from sim import EVENT_SCHEMA_VERSION
from sim.agent import Agent, LLM
from sim.agent_tools import SPEC, TOOLS_VERSION, _visible
from sim.assistant import INTENTS, TOOLS as ASSISTANT_TOOLS, Assistant, track_suggestions
from sim import intent_tools, track_classifier
from sim.core import iso, parse_seq_start
from sim.engine import run_clip
from sim.events import EvalStore, EventStore
from sim.scenario import (ONNX_LIVE_CONF, TRACKER_DEFAULTS, TRACKER_LIMITS, detector_info, detector_modes, load_scenario,
                          make_detector, onnx_dir, record_run_meta, threshold_warnings, validate_tracker)
from sim.sources import SequenceSource, find_seq_dir
from sim.tracker import IdAlloc

ROOT = Path(__file__).resolve().parents[1]
SCN_DIR = Path(os.environ.get("AIRWATCH_SCENARIOS", ROOT / "scenarios"))
RUNS = Path(os.environ.get("AIRWATCH_RUNS", ROOT / "runs" / "ui"))
MAX_RUNS = 4
SENSORS = ("infrared", "visible")
app = FastAPI(title="Airwatch")
LIVE = OrderedDict()
LLM_FILE = Path(os.environ.get("AIRWATCH_LLM_FILE", Path(__file__).with_name("llm_config.json")))
LLM_CFG = {"base_url": os.environ.get("AIRWATCH_LLM_URL", "http://127.0.0.1:11434/v1"), "model": os.environ.get("AIRWATCH_LLM_MODEL", "gemma4-q4"), "temperature": 0.0, "think": False}
if LLM_FILE.exists():
    try:
        LLM_CFG.update(json.loads(LLM_FILE.read_text(encoding="utf-8")))
    except ValueError:
        pass
CHAT_LOG, TOOL_STATS, _PING = deque(maxlen=50), {}, {"t": 0.0, "v": None}
AGENT_MODE = os.environ.get("AIRWATCH_AGENT") or LLM_CFG.get("agent", "assistant")      # assistant-0.2 | legacy (eski araç döngüsü)
AGENT_LABEL = "assistant (model konuşur, kod olguyu verir ve korur) | legacy (eski araç döngüsü)"
PLANNED = []                                   # classify_track artık gerçek araç (sim/track_classifier.py)


# ---------------------------------------------------------------- kare önbelleği
def _jpeg(fr, maxw=960):
    h, w = fr.shape[:2]
    if w > maxw:
        fr = cv2.resize(fr, (maxw, round(h * maxw / w)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


class Frames:
    """Arayüz kareleri. Dedektör zaten çözdüyse (onnx) aynı kare yeniden çözülmeden JPEG'e çevrilip LRU'ya konur;
    bulunmayan kare (cache modu ya da LRU dışı) için ikinci bir VideoCapture tembel açılır."""

    def __init__(self, path, cap=600):
        self.path, self.cap_n, self.lru, self.lock = path, cap, OrderedDict(), threading.Lock()
        self.cap, self.pos = None, 0

    def _put(self, i, data):
        self.lru[i] = data
        while len(self.lru) > self.cap_n:
            self.lru.popitem(last=False)

    def offer(self, i, frame):
        if frame is None:
            return
        data = _jpeg(frame)
        with self.lock:
            self._put(i, data)

    def get(self, i):
        with self.lock:
            if i in self.lru:
                self.lru.move_to_end(i)
                return self.lru[i]
            if not Path(self.path).exists():
                return None
            if self.cap is None:
                self.cap, self.pos = cv2.VideoCapture(str(self.path)), 0
            if i != self.pos:
                if 0 < i - self.pos <= 30:
                    for _ in range(i - self.pos):
                        self.cap.grab()
                else:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                self.pos = i
            ok, fr = self.cap.read()
            self.pos += 1
            if not ok:
                return None
            data = _jpeg(fr)
            self._put(i, data)
            return data

    def close(self):
        with self.lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.lru.clear()


class RunReq(BaseModel):
    scenario: str
    clip: str
    sensor: str
    detector: dict = {}
    tracker: dict = {}


def _root(sc):
    r = Path(sc["dataset_root"])
    return r if r.is_absolute() else Path(sc["_base"]) / r


@app.get("/api/scenarios")
def scenarios():
    out = []
    for p in sorted(SCN_DIR.glob("*.y*ml")) + sorted(SCN_DIR.glob("*.json")):
        try:
            sc = load_scenario(p)
            out.append({"file": p.name, "name": sc.get("name", p.stem), "dataset_ok": _root(sc).is_dir(),
                        "sensors": sc.get("sensors", ["infrared"]),
                        "clips": [str(c["seq"] if isinstance(c, dict) else c) for c in sc["clips"]],
                        "detector": sc.get("detector", {"mode": "onnx"}),
                        "tracker": {**TRACKER_DEFAULTS, **sc.get("tracker", {})}})
        except Exception:
            continue
    return out


def _gpu():
    """Varsa NVIDIA GPU adı ve VRAM kullanımı (pynvml/nvidia-ml-py); yoksa None."""
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        m = pynvml.nvmlDeviceGetMemoryInfo(h)
        name = pynvml.nvmlDeviceGetName(h)
        try:                                                  # süreç başına VRAM (bu sunucu = dedektörler + sınıflandırıcı); sürücü vermezse boş
            procs = [{"pid": x.pid, "mb": round(x.usedGpuMemory / 2**20)} for x in pynvml.nvmlDeviceGetComputeRunningProcesses(h) if x.usedGpuMemory]
        except Exception:
            procs = []
        pynvml.nvmlShutdown()
        return {"name": name.decode() if isinstance(name, bytes) else name, "mem_used_mb": round(m.used / 2**20), "mem_total_mb": round(m.total / 2**20),
                "self_mb": sum(x["mb"] for x in procs if x["pid"] == os.getpid()) or None, "procs": procs}
    except Exception:
        return None


@app.get("/api/models")
def models():
    """Arayüzün dedektör seçimi için: kullanılabilir modlar, ONNX modelleri, çalıştırma sağlayıcıları, GPU/VRAM, izleyici sınırları."""
    try:
        from sim.onnx_detector import available_providers
        providers = available_providers()
    except Exception:
        providers = []
    d = onnx_dir()
    return {"detector_modes": detector_modes(), "onnx_dir": str(d),
            "onnx_models": [{"name": p.name, "size_mb": round(p.stat().st_size / 2**20, 2)} for p in sorted(d.glob("*.onnx"))] if d.is_dir() else [],
            "providers": providers, "cuda_available": "CUDAExecutionProvider" in providers, "gpu": _gpu(),
            "live_conf": ONNX_LIVE_CONF, "tracker_defaults": TRACKER_DEFAULTS, "classifier": track_classifier.status(),
            "tracker_limits": {k: {"min": lo, "max": hi, "int": t is int} for k, (lo, hi, t) in TRACKER_LIMITS.items()}}


# ---------------------------------------------------------------- koşu yaşam döngüsü
def _bad(msg, code=400):
    raise HTTPException(code, msg)


def _merge_detector(sc_det, over):
    over = {k: v for k, v in (over or {}).items() if v not in (None, "")}      # arayüz boş mod gönderirse senaryo değeri geçerli
    cfg = {**sc_det, **over}
    if "onnx" in over or "onnx" in sc_det:
        cfg["onnx"] = {**sc_det.get("onnx", {}), **over.get("onnx", {})}
    return cfg


def _run_meta(job):
    src, req = job["src"], job["req"]
    return {"seq": src.seq, "sensor": req.sensor, "w": src.W, "h": src.H, "fps": src.fps, "n": src.n,
            "start": job["start"].isoformat(timespec="milliseconds"), "mode": job["mode"]}


def _prepare_run(req, streaming=False):
    p = SCN_DIR / Path(req.scenario).name
    if not p.is_file():
        _bad("senaryo bulunamadı", 404)
    sc = load_scenario(p)
    clips = {str(c["seq"] if isinstance(c, dict) else c): (c if isinstance(c, dict) else {}) for c in sc["clips"]}
    if req.clip not in clips:
        _bad("klip senaryoda yok", 404)
    if req.sensor not in SENSORS:
        _bad(f"geçersiz sensör: {req.sensor!r} (geçerli: {list(SENSORS)})")
    if not _root(sc).is_dir():
        _bad(f"dataset_root bulunamadı: {_root(sc)} (senaryo dosyasını düzenle)")
    try:
        trk = {**TRACKER_DEFAULTS, **validate_tracker({**sc.get("tracker", {}), **req.tracker})}
        det_cfg = _merge_detector(sc.get("detector", {"mode": "onnx"}), req.detector)
        mode = det_cfg.get("mode") or "onnx"
        src = SequenceSource(find_seq_dir(_root(sc), req.clip, clips[req.clip].get("split")), req.sensor)
        det = make_detector(det_cfg, req.sensor, src, sc["_base"])
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as e:
        _bad(f"{type(e).__name__}: {e}")
    info = detector_info(det)
    rid = uuid.uuid4().hex[:8]
    out = RUNS / rid
    out.mkdir(parents=True, exist_ok=True)
    start = parse_seq_start(req.clip) or (datetime.fromisoformat(sc["start_time"]) if sc.get("start_time") else datetime(2000, 1, 1))
    warnings = threshold_warnings(info, trk)
    meta = {"seq": src.seq, "sensor": req.sensor, "mode": mode, "tracks": 0, "provider": info.get("provider"),
            "fallback": bool(info.get("fallback")), "warnings": warnings}
    LIVE[rid] = {"frames": Frames(src.video_path), "out": out, "meta": meta, "queue": queue.Queue(), "cancel": threading.Event(),
                 "done": False, "streaming": streaming, "rules": OrderedDict(), "sim_end": None, "dialog": {}}
    while len(LIVE) > MAX_RUNS:
        old_id = next((key for key, value in LIVE.items() if key != rid and value["done"]), None)
        if old_id is None:
            break
        old = LIVE.pop(old_id)
        old["frames"].close()
        shutil.rmtree(old["out"], ignore_errors=True)
    return {"req": req, "sc": sc, "src": src, "det": det, "trk": trk, "rid": rid, "out": out, "start": start, "mode": mode,
            "info": info, "warnings": warnings}


def _execute_run(job):
    req, sc, src, det, info = job["req"], job["sc"], job["src"], job["det"], job["info"]
    trk, rid, out, start, warnings = job["trk"], job["rid"], job["out"], job["start"], job["warnings"]
    state = LIVE[rid]
    store = estore = None
    dets, gts = [], []
    r4 = lambda v: round(v, 4)
    try:
        store, estore = EventStore(out / "events.db"), EvalStore(out / "eval.db")

        def on_frame(data):
            dets.append([[r4(v) for v in d] for d in data["dets"]])
            gts.append([r4(v) for v in data["gt"]] if data["gt"] else None)
            i, fr = src.last
            if i == data["frame"]:
                state["frames"].offer(i, fr)                   # dedektörün zaten çözdüğü kare: ikinci çözüm yok
            if state["streaming"]:
                state["queue"].put({"type": "frame", **data})
        s = run_clip(src, det, trk, IdAlloc(), store, estore, start, req.sensor, sc.get("match_iou", 0.5),
                     on_frame=on_frame, should_stop=state["cancel"].is_set)
        sim_end = datetime.fromisoformat(store.con.execute("SELECT MAX(end_ts) FROM clips").fetchone()[0])
        record_run_meta(store, scenario=sc.get("name", "?"), mode=job["mode"], info=info, trk=trk, sensors=[req.sensor], sim_start=start,
                        sim_end=sim_end, warnings=warnings,
                        extra={"sensor": req.sensor, "clip": req.clip, "videos": json.dumps({f"{req.sensor}/{src.seq}": str(src.video_path)}, ensure_ascii=False)})
        store.close(); store = None
        estore.close(); estore = None
        ec = sqlite3.connect(out / "eval.db")
        status = "".join("2" if fn else "3" if fp else "1" if tp else "0"
                         for _, tp, fp, fn in ec.execute("SELECT frame,tp,fp,fn FROM frame_eval ORDER BY frame"))
        ec.close()
        con = sqlite3.connect(out / "events.db"); con.row_factory = sqlite3.Row
        tracks = [dict(r) for r in con.execute("SELECT * FROM tracks ORDER BY first_frame")]
        pt = {}
        for r in con.execute("SELECT frame,track_id,cx,cy,w,h,conf FROM track_points ORDER BY frame"):
            pt.setdefault(r["frame"], []).append([r["track_id"], r4(r["cx"]), r4(r["cy"]), r4(r["w"]), r4(r["h"]), r4(r["conf"])])
        con.close()
        s["det_precision"] = s["det_tp"] / max(1, s["det_tp"] + s["det_fp"])
        s["det_recall"] = s["det_tp"] / max(1, s["det_tp"] + s["det_fn"])
        s["fa_frame_rate"] = s["fa_frames"] / max(1, s["neg_frames"])
        s["gpu"] = _gpu()
        state["meta"]["tracks"], state["sim_end"] = len(tracks), sim_end
        state["meta"]["det_ms"], state["meta"]["fps"] = (s.get("timing") or {}).get("det_ms_mean"), src.fps
        result = {"run": rid, "thr": trk["det_thr"], "dets": dets, "gt": gts, "status": status, "pt": pt, "tracks": tracks, "summary": s,
                  "detector": info, "warnings": warnings, "meta": _run_meta(job)}
        state["done"], state["result"] = True, result
        if state["streaming"]:
            state["queue"].put({"type": "complete", "tracks": tracks, "pt": pt, "status": status, "summary": s, "warnings": warnings,
                                "detector": info, "cancelled": state["cancel"].is_set()})
        return result
    except Exception as e:
        traceback.print_exc()
        state["done"], state["error"] = True, str(e)
        if state["streaming"]:
            state["queue"].put({"type": "error", "message": str(e)})
            return None
        raise HTTPException(500, f"koşu hatası: {e}")
    finally:
        if store is not None:
            store.close()
        if estore is not None:
            estore.close()
        src.close()


@app.post("/api/run")
def run(req: RunReq):
    return _execute_run(_prepare_run(req))


@app.post("/api/run/live")
def run_live(req: RunReq):
    job = _prepare_run(req, streaming=True)
    threading.Thread(target=_execute_run, args=(job,), daemon=True).start()
    return {"run": job["rid"], "thr": job["trk"]["det_thr"], "meta": _run_meta(job), "detector": job["info"], "warnings": job["warnings"]}


@app.get("/api/run/{rid}/events")
def run_events(rid: str):
    state = LIVE.get(rid)
    if not state:
        raise HTTPException(404, "koşu bulunamadı")

    def generate():
        while True:
            try:
                event = state["queue"].get(timeout=15)
            except queue.Empty:
                if state["done"]:
                    break
                yield ": beklemede\n\n"
                continue
            yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
            if event["type"] in ("complete", "error"):
                break
    return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.delete("/api/run/{rid}")
def cancel_run(rid: str):
    state = LIVE.get(rid)
    if not state:
        raise HTTPException(404, "koşu bulunamadı")
    state["cancel"].set()
    return {"ok": True}


@app.get("/api/frame/{rid}/{i}.jpg")
def frame(rid: str, i: int):
    r = LIVE.get(rid)
    data = r["frames"].get(i) if r else None
    if data is None:
        raise HTTPException(404, "kare yok")
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


# ---------------------------------------------------------------- SLM
def _llm(timeout=180):
    return LLM(LLM_CFG["base_url"], LLM_CFG["model"], LLM_CFG.get("temperature", 0.0), timeout=timeout, think=bool(LLM_CFG.get("think", False)))


def _ping():
    if time.time() - _PING["t"] > 4 or _PING["v"] is None:
        _PING.update(t=time.time(), v=_llm(timeout=3).ping())
    return _PING["v"]


class LLMCfg(BaseModel):
    base_url: str
    model: str
    think: bool = False


@app.get("/api/llm")
def llm_get():
    return {"config": LLM_CFG, "status": _ping()}


def _warmup_bg():
    """Sunucu açılışında ve SLM ayarı değişince modeli VRAM'e yükleyip orada tut (Ollama; başka sunucuda sessizce atlanır)."""
    if LLM_CFG.get("warmup", True) and not os.environ.get("AIRWATCH_NO_WARMUP"):
        threading.Thread(target=lambda: (_llm(timeout=120).warmup(LLM_CFG.get("keep_alive", -1)), _PING.update(v=None)), daemon=True).start()


@app.on_event("startup")
def _startup():
    _warmup_bg()
    if not os.environ.get("AIRWATCH_NO_WARMUP"):              # sınıflandırıcı oturumunu (CUDA) arka planda yükle: ilk soruda başlatma gecikmesi olmasın
        threading.Thread(target=lambda: track_classifier.get_classifier() if track_classifier.model_path().exists() else None, daemon=True).start()


@app.post("/api/llm/warmup")
def llm_warmup():
    ok = _llm(timeout=120).warmup(LLM_CFG.get("keep_alive", -1))
    _PING["v"] = None
    return {"ok": ok, "status": _ping()}


@app.post("/api/llm")
def llm_set(c: LLMCfg):
    LLM_CFG.update(base_url=c.base_url.strip(), model=c.model.strip(), think=c.think)
    LLM_FILE.write_text(json.dumps(LLM_CFG, ensure_ascii=False), encoding="utf-8")
    _PING["v"] = None
    _warmup_bg()
    return llm_get()


class ChatReq(BaseModel):
    run: str
    message: str
    now: str = None
    history: list = []
    session: str = "default"          # diyalog durumu (odaktaki iz, son bakış zamanı) bu anahtarla tutulur


def _chat_state(rid):
    r = LIVE.get(rid)
    if not r:
        _bad("koşu bulunamadı: arayüzde koşuyu yeniden çalıştır", 404)
    if r.get("error"):
        _bad(f"koşu hatayla bitti, sorulamaz: {r['error']}", 409)
    if not r["done"]:
        _bad("koşu sürüyor: olay deposu tamamlanmadan ajana soru sorulamaz (koşunun bitmesini bekle)", 409)
    return r


def _parse_now(req_now, con):
    end = con.execute("SELECT MAX(end_ts) FROM clips").fetchone()[0]
    if req_now:
        try:
            return datetime.fromisoformat(req_now)
        except ValueError as e:
            _bad(f"geçersiz zaman: {e}")
    if end is None:
        _bad("bu koşuda klip kaydı yok; sanal saat belirlenemedi", 409)
    return datetime.fromisoformat(end)


def _agent(r):
    if AGENT_MODE == "legacy":
        return Agent(_llm())
    return Assistant(_llm(), notes_dir=r["out"], tool_mode=LLM_CFG.get("tool_mode", "prompt"), preamble=bool(LLM_CFG.get("preamble", True)))


def _ask_kwargs(r, req):
    return {"state": r["dialog"].setdefault(req.session or "default", {})} if AGENT_MODE != "legacy" else {}


def _after_chat(r, req, res, now):
    for t in res["trace"]:
        s = TOOL_STATS.setdefault(t["tool"], {"calls": 0, "ms": 0.0, "errors": 0})
        s["calls"] += 1; s["ms"] += t["ms"]; s["errors"] += int("error" in t["result"])
        if t["tool"] == "propose_alert_rule" and t["result"].get("status") == "pending_approval":
            t["result"]["rule_id"] = _store_rule(r, t["result"], req.message, now)
    CHAT_LOG.appendleft({"ts": time.strftime("%H:%M:%S"), "q": req.message[:120], "tools": [t["tool"] for t in res["trace"]], "ms": res["latency_ms"],
                         "llm_ms": res["llm_ms"], "ok": res["error"] is None, "tokens": res["tokens"], "run": req.run,
                         "intent": res.get("intent"), "ttft_ms": res.get("ttft_ms"), "guard": res.get("guard"), "fallback": bool(res.get("fallback")),
                         "retried": bool((res.get("validation") or {}).get("retried"))})
    return res


@app.post("/api/chat")
def chat(req: ChatReq):
    r = _chat_state(req.run)
    con = sqlite3.connect(r["out"] / "events.db")
    con.row_factory = sqlite3.Row
    try:
        now = _parse_now(req.now, con)
        res = _agent(r).ask(con, req.message, now, req.history[-6:], **_ask_kwargs(r, req))
    finally:
        con.close()
    return _after_chat(r, req, res, now)


@app.post("/api/chat/stream")
def chat_stream(req: ChatReq):
    """Akışlı sohbet (SSE). Olaylar: meta (bekçi, odak iz) -> [tool (araç çağrılıyor)] -> token* -> [replace (doğrulama düzeltmesi: metnin tamamı)]
    -> done (/api/chat yanıtının aynısı). Eski ajan modunda yalnızca done gönderilir."""
    r = _chat_state(req.run)
    con = sqlite3.connect(r["out"] / "events.db", check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        now = _parse_now(req.now, con)
    except HTTPException:
        con.close()
        raise

    def generate():
        try:
            agent = _agent(r)
            gpu = (_ping() or {}).get("gpu") or {}
            if AGENT_MODE != "legacy" and gpu.get("loaded") is False:      # soğuk model: ilk cevap gecikir, kullanıcı nedenini görsün
                _warmup_bg()                                               # yüklenince yine VRAM'de sabitlensin (keep_alive)
                yield "data: " + json.dumps({"type": "status", "stage": "loading", "label": "Model belleğe yükleniyor; ilk cevap birkaç saniye sürebilir…",
                                             "tool": None, "ms": 0}, ensure_ascii=False) + "\n\n"
            if isinstance(agent, Assistant):
                events = agent.stream(con, req.message, now, req.history[-6:], **_ask_kwargs(r, req))
            else:
                events = iter([{"type": "done", **agent.ask(con, req.message, now, req.history[-6:])}])
            for ev in events:
                if ev["type"] == "done":
                    res = {k: v for k, v in ev.items() if k != "type"}
                    ev = {"type": "done", **_after_chat(r, req, res, now)}
                yield "data: " + json.dumps(ev, ensure_ascii=False, default=str) + "\n\n"
        except Exception as e:
            yield "data: " + json.dumps({"type": "error", "message": str(e)}, ensure_ascii=False) + "\n\n"
        finally:
            con.close()
    return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _run_con(rid):
    r = _chat_state(rid)
    con = sqlite3.connect(r["out"] / "events.db")
    con.row_factory = sqlite3.Row
    return r, con


@app.get("/api/run/{rid}/notices")
def run_notices(rid: str, now: str = None, since: str = None):
    """Proaktif bildirimler (deterministik, SLM yok): (since, now] aralığında yeni onaylı iz, yaklaşma, uzun süren iz, sistem uyarısı.
    Arayüz sanal saati ilerlettikçe since=önceki now ile yoklar. Nedenseldir: now sonrası bilinmez."""
    r, con = _run_con(rid)
    try:
        t_now = _parse_now(now, con)
        try:
            t_since = datetime.fromisoformat(since) if since else None
        except ValueError as e:
            _bad(f"geçersiz since: {e}")
        return {"now": iso(t_now)[:19], "since": since, "notices": intent_tools.notices(con, t_now, t_since)}
    finally:
        con.close()


@app.get("/api/run/{rid}/classify/{track_id}")
def run_classify(rid: str, track_id: int, now: str = None):
    """İz sınıflandırıcısı (ÖNERİ; karar operatörde): izin şu ana kadarki karelerinden dron / kuş benzeri olabilir mi.
    Yalnız görünür kamera, gündüz; diğer durumlarda durum='degerlendirilemedi' ve neden döner. Nedenseldir (now sonrası kare kullanılmaz)."""
    r, con = _run_con(rid)
    try:
        t_now = _parse_now(now, con)
        res = track_classifier.classify_track(con, iso(t_now), track_id)
    finally:
        con.close()
    if res.get("hata") and "izi yok" in res["hata"]:
        _bad(res["hata"], 404)
    return res


class FocusReq(BaseModel):
    track_id: Optional[int] = None         # null: odağı temizle
    session: str = "default"
    now: Optional[str] = None


@app.post("/api/run/{rid}/focus")
def run_focus(rid: str, req: FocusReq):
    """Videoda bir ize tıklandı: iz diyalog odağına alınır ("bu iz" artık o) ve iz kartı + o ize özel öneriler döner.
    Öneriler bağlama duyarlıdır: sınıflandırıcının çalışamayacağı izde (kızılötesi) tür önerisi yapılmaz. Nedensel: now sonrası bilinmez."""
    r, con = _run_con(rid)
    try:
        st = r["dialog"].setdefault(req.session or "default", {})
        if req.track_id is None:
            st.pop("focus_track", None)
            return {"focus_track": None, "card": None, "suggestions": []}
        t_now = _parse_now(req.now, con)
        card = intent_tools.track_card(con, t_now, req.track_id)
    finally:
        con.close()
    if not card["found"]:
        _bad(f"#{req.track_id} numaralı onaylı iz yok (bu anda)", 404)
    st["focus_track"] = req.track_id
    return {"focus_track": req.track_id, "card": card, "suggestions": track_suggestions(card)}


@app.get("/api/run/{rid}/notes")
def run_notes(rid: str):
    r = LIVE.get(rid)
    if not r:
        _bad("koşu bulunamadı", 404)
    return {"notes": intent_tools.read_notes(r["out"])}


@app.get("/api/run/{rid}/dialog")
def dialog_get(rid: str, session: str = "default"):
    r = LIVE.get(rid)
    if not r:
        _bad("koşu bulunamadı", 404)
    return {"session": session, "state": r["dialog"].get(session, {})}


@app.delete("/api/run/{rid}/dialog")
def dialog_reset(rid: str, session: str = "default"):
    r = LIVE.get(rid)
    if not r:
        _bad("koşu bulunamadı", 404)
    r["dialog"].pop(session, None)
    return {"ok": True}


# ---------------------------------------------------------------- kural önerileri (insan onayı)
def _save_rules(r):
    (r["out"] / "rules.json").write_text(json.dumps(list(r["rules"].values()), ensure_ascii=False, indent=1), encoding="utf-8")


def _store_rule(r, result, question, now):
    """Ajanın önerdiği kural 'pending' saklanır. Onay/ret yalnızca operatörün API çağrısıyla olur; ajan kural etkinleştiremez."""
    rule = result["rule"]
    for rid_, x in r["rules"].items():                      # aynı koşullu bekleyen öneri tekrarlanmaz
        if x["state"] == "pending" and x["rule"] == rule:
            return rid_
    rid_ = f"k{len(r['rules']) + 1}"
    r["rules"][rid_] = {"id": rid_, "rule": rule, "state": "pending", "question": question[:200], "proposed_at": iso(now)[:19],
                        "matches_when_proposed": result["matches_so_far"], "decided_at": None, "matches_at_approval": None}
    _save_rules(r)
    return rid_


@app.get("/api/run/{rid}/rules")
def rules_list(rid: str):
    r = LIVE.get(rid)
    if not r:
        _bad("koşu bulunamadı", 404)
    return {"rules": list(r["rules"].values())}


def _decide(rid, rule_id, state):
    r = _chat_state(rid)
    x = r["rules"].get(rule_id)
    if not x:
        _bad("kural önerisi bulunamadı", 404)
    if x["state"] != "pending":
        _bad(f"öneri zaten {x['state']}", 409)
    x["state"], x["decided_at"] = state, datetime.now().isoformat(timespec="seconds")
    if state == "approved":                                   # onaylanan kuralın koşu sonuna dek kaç ONAYLI izi yakaladığı
        con = sqlite3.connect(r["out"] / "events.db"); con.row_factory = sqlite3.Row
        try:
            x["matches_at_approval"] = len(_visible(con, r["sim_end"], {k: v for k, v in x["rule"].items() if k != "name"}))
        finally:
            con.close()
    _save_rules(r)
    return x


@app.post("/api/run/{rid}/rules/{rule_id}/approve")
def rule_approve(rid: str, rule_id: str):
    return _decide(rid, rule_id, "approved")


@app.post("/api/run/{rid}/rules/{rule_id}/reject")
def rule_reject(rid: str, rule_id: str):
    return _decide(rid, rule_id, "rejected")


@app.get("/api/dashboard")
def dashboard():
    tools = []
    for n, (d, p, _) in SPEC.items():
        st = TOOL_STATS.get(n, {"calls": 0, "ms": 0.0, "errors": 0})
        tools.append({"name": n, "desc": d, "params": len(p), "planned": False, "kind": "low_level", "calls": st["calls"], "errors": st["errors"],
                      "avg_ms": round(st["ms"] / st["calls"], 1) if st["calls"] else None})
    for n, (d, _) in ((n, v) for n, v in ASSISTANT_TOOLS.items() if n not in SPEC):          # aynı adlı araç (propose_alert_rule) bir kez listelenir
        st = TOOL_STATS.get(n, {"calls": 0, "ms": 0.0, "errors": 0})
        tools.append({"name": n, "desc": d, "params": None, "planned": False, "kind": "intent", "calls": st["calls"], "errors": st["errors"],
                      "avg_ms": round(st["ms"] / st["calls"], 1) if st["calls"] else None})
    tools += [{"name": n, "desc": d, "params": None, "planned": True, "calls": 0, "errors": 0, "avg_ms": None} for n, d in PLANNED]
    log = list(CHAT_LOG)
    ok = sorted(x["ms"] for x in log if x["ok"])
    rules = [x["state"] for v in LIVE.values() for x in v["rules"].values()]
    q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(f * len(xs)))] if xs else None
    tt = [x["ttft_ms"] for x in log if x.get("ttft_ms") is not None]
    assistant_stats = {"n": len(log), "ttft_median_ms": q(tt, .5), "total_median_ms": q(ok, .5), "total_p90_ms": q(ok, .9),
                       "retried": sum(bool(x.get("retried")) for x in log), "fallback": sum(bool(x.get("fallback")) for x in log),
                       "guard": sum(bool(x.get("guard")) for x in log), "errors": sum(not x["ok"] for x in log)}
    pending = [{"run": k, **x} for k, v in LIVE.items() for x in v["rules"].values() if x["state"] == "pending"]
    notes = sorted(({"run": k, **n} for k, v in LIVE.items() for n in intent_tools.read_notes(v["out"])), key=lambda n: n.get("created_at") or "", reverse=True)[:5]
    llm = llm_get()
    gpu = _gpu()
    slm_mb = ((llm.get("status") or {}).get("gpu") or {}).get("vram_mb")
    vram = None
    if gpu:
        own = gpu.get("self_mb") or 0
        vram = {"total_mb": gpu["mem_total_mb"], "used_mb": gpu["mem_used_mb"], "slm_mb": slm_mb, "airwatch_mb": own or None,
                "other_mb": max(0, gpu["mem_used_mb"] - (slm_mb or 0) - own)}
    cst = TOOL_STATS.get("classify_track", {"calls": 0, "ms": 0.0})
    classifier = {**track_classifier.status(), "calls": cst["calls"], "avg_ms": round(cst["ms"] / cst["calls"], 1) if cst["calls"] else None}
    return {"llm": llm, "tools": tools, "chat_log": log[:10], "chat_total": len(log), "median_ms": ok[len(ok) // 2] if ok else None,
            "assistant_stats": assistant_stats, "rules_pending": pending, "notes": notes, "vram": vram, "classifier": classifier,
            "runs": [{"id": k, **v["meta"]} for k, v in LIVE.items()], "schemas": {"events": EVENT_SCHEMA_VERSION, "tools": TOOLS_VERSION, "assistant": intent_tools.ASSISTANT_VERSION},
            "agent_mode": AGENT_MODE, "intents": list(INTENTS),
            "scenarios": len(scenarios()), "rules": {s: rules.count(s) for s in ("pending", "approved", "rejected")}, "gpu": gpu}


app.mount("/", StaticFiles(directory=ROOT / "app" / "static", html=True), name="static")
