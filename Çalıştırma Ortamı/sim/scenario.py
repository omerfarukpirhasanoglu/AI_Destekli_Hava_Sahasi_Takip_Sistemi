"""Senaryo dosyası (YAML/JSON) -> koşu. Klipler art arda dizilir (aralarında gap_s saniye), iki sensör aynı anda akar."""
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from . import EVENT_SCHEMA_VERSION
from .core import iso, parse_seq_start
from .detectors import CacheDetector, NoisyDetector
from .engine import aggregate, run_clip
from .events import EvalStore, EventStore
from .onnx_detector import OnnxSequenceDetector
from .sources import SequenceSource, find_seq_dir
from .tracker import IdAlloc

TRACKER_DEFAULTS = {"det_thr": 0.25, "confirm_hits": 3, "max_age": 20}


def _yaml_load(text):
    """YAML 1.1 '20190925_111757_1_1' gibi adları alt çizgili TAM SAYI, '00:02:00'ı da 120 diye okur.
    Tam sayı çözümleyicisini yalnızca düz rakamlara indiriyoruz; böylece tırnak gerekmez."""
    import re
    import yaml

    class Loader(yaml.SafeLoader):
        pass
    Loader.yaml_implicit_resolvers = {
        k: [(t, r) for t, r in v if t != "tag:yaml.org,2002:int"] for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
    Loader.add_implicit_resolver("tag:yaml.org,2002:int", re.compile(r"^[-+]?(0|[1-9][0-9]*)$"), list("-+0123456789"))
    return yaml.load(text, Loader=Loader)


def load_scenario(path):
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        d = _yaml_load(text)
    else:
        d = json.loads(text)
    d["_base"] = str(p.parent.resolve())
    return d


ONNX_LIVE_CONF = 0.05          # canlı kullanımda tespit kabul tabanı; izleyici det_thr'si bunun altına inemez
TRACKER_LIMITS = {"det_thr": (0.0, 1.0, float), "confirm_hits": (1, 30, int), "max_age": (0, 600, int),
                  "tentative_age": (0, 50, int), "gate": (0.5, 20.0, float)}
ONNX_KEYS = ("provider", "conf", "iou", "max_det", "imgsz", "threads")
DETECTOR_FACTORIES = {}


def validate_tracker(trk):
    """İzleyici ayarlarını doğrular (arayüzden gelen değerler dahil). Geçersizse ValueError."""
    for k, v in trk.items():
        if k not in TRACKER_LIMITS:
            raise ValueError(f"bilinmeyen izleyici ayarı: {k}")
        lo, hi, typ = TRACKER_LIMITS[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (typ is int and int(v) != v):
            raise ValueError(f"{k} {'tam sayı' if typ is int else 'sayı'} olmalı: {v!r}")
        if not lo <= v <= hi:
            raise ValueError(f"{k} {lo}..{hi} aralığında olmalı: {v}")
    return {k: (int(v) if TRACKER_LIMITS[k][2] is int else float(v)) for k, v in trk.items()}


def register_detector(name, factory):
    """factory(cfg, sensor, src, base) -> dedektör. Testler gerçek referanslı 'oracle'ı buradan kaydeder; çalışma zamanında yoktur."""
    DETECTOR_FACTORIES[name] = factory


def detector_modes():
    return sorted(DETECTOR_FACTORIES)


DETECTOR_DIRNAME = "All_Trained_Detectors_and_Reports"          # ana dizinde dedektörlerin toplandığı klasör (aa/All_Trained_Detectors_and_Reports/onnx)


def onnx_dir():
    """Dedektör ONNX klasörü: AIRWATCH_ONNX_DIR > aa/All_Trained_Detectors_and_Reports/onnx > (eski düzen) aa/onnx."""
    if os.environ.get("AIRWATCH_ONNX_DIR"):
        return Path(os.environ["AIRWATCH_ONNX_DIR"])
    root = Path(__file__).resolve().parents[2]
    new, old = root / DETECTOR_DIRNAME / "onnx", root / "onnx"
    return new if new.is_dir() or not old.is_dir() else old


def _onnx_model_path(cfg, sensor, base):
    models = cfg.get("onnx", {}).get("models", {})
    model = cfg.get("model") or models.get(sensor)
    if model:
        p = Path(model)
        p = p if p.is_absolute() else Path(base) / p
    else:
        p = onnx_dir() / {"infrared": "ir_onnx.onnx", "visible": "vis_onnx.onnx"}[sensor]
    if not p.is_file():
        raise FileNotFoundError(f"ONNX model bulunamadı: {p}")
    return p


def _make_onnx(cfg, sensor, src, base):
    oc = cfg.get("onnx", {})
    unknown = set(oc) - set(ONNX_KEYS) - {"models"}
    if unknown:
        raise ValueError(f"bilinmeyen onnx ayarı: {sorted(unknown)}")
    kwargs = {"conf": ONNX_LIVE_CONF, **{k: oc[k] for k in ONNX_KEYS if k in oc}}
    return OnnxSequenceDetector(src, _onnx_model_path(cfg, sensor, base), **kwargs)


def _make_cache(cfg, sensor, src, base):
    if "cache_dir" not in cfg:
        raise ValueError("cache modu için cache_dir gerekli")
    return CacheDetector(Path(base) / cfg["cache_dir"] / sensor / f"{src.seq}.json.gz", expect_n=src.n)


def _make_noisy(cfg, sensor, src, base):
    inner_mode = cfg.get("base", "cache")
    if inner_mode == "noisy":
        raise ValueError("noisy modunun tabanı noisy olamaz")
    inner = make_detector({**cfg, "mode": inner_mode}, sensor, src, base)
    return NoisyDetector(inner, src.n, src.fps, **cfg.get("noise", {}))


register_detector("onnx", _make_onnx)
register_detector("cache", _make_cache)
register_detector("noisy", _make_noisy)


def make_detector(cfg, sensor, src, base):
    mode = cfg.get("mode") or "onnx"
    if mode not in DETECTOR_FACTORIES:
        raise ValueError(f"bilinmeyen dedektör modu: {mode!r} (geçerli: {detector_modes()})")
    return DETECTOR_FACTORIES[mode](cfg, sensor, src, base)


def detector_info(det):
    return det.info() if hasattr(det, "info") else {}


def threshold_warnings(info, trk):
    """Etkin eşik = max(det_thr, dedektör tabanı). Kullanıcı det_thr'yi tabanın altına çektiyse bunu söyle."""
    w, floor = [], info.get("conf_floor")
    if floor is not None and trk["det_thr"] < floor:
        w.append(f"det_thr={trk['det_thr']} dedektörün kabul tabanının ({floor}) altında; etkin eşik {floor}. "
                 "Daha düşük eşik için dedektör conf'unu (veya önbelleği) düşürerek yeniden üret.")
    if info.get("fallback"):
        w.append(f"{info.get('requested_provider')} istendi ama CPU kullanılıyor: {info.get('fallback_reason')}.")
    return w


def record_run_meta(store, *, scenario, mode, info, trk, sensors, sim_start, sim_end, warnings, extra=None):
    """events.db meta tablosu: ajanın ve arayüzün gördüğü TEK doğruluk kaynağı (sunucu ve başsız koşucu aynı fonksiyonu kullanır)."""
    meta = {"scenario": scenario, "detector_mode": mode, "sensors": ",".join(sensors), "sim_start": iso(sim_start), "sim_end": iso(sim_end),
            "det_thr": trk["det_thr"], "confirm_hits": trk["confirm_hits"], "max_age": trk["max_age"],
            "detector_provider": info.get("provider"), "detector_requested_provider": info.get("requested_provider"),
            "detector_fallback": int(bool(info.get("fallback"))), "detector_conf": info.get("conf_floor"),
            "detector_model": info.get("model"), "warnings": json.dumps(warnings, ensure_ascii=False), **(extra or {})}
    for k, v in meta.items():
        store.set_meta(k, "" if v is None else v)


def run_scenario(sc, out_dir):
    base = Path(sc.get("_base", "."))
    root = Path(sc["dataset_root"])
    root = root if root.is_absolute() else base / root
    sensors = sc.get("sensors", ["infrared"])
    trk = {**TRACKER_DEFAULTS, **validate_tracker(sc.get("tracker", {}))}
    det_cfg = sc.get("detector", {"mode": "onnx"})
    clips = [c if isinstance(c, dict) else {"seq": str(c)} for c in sc["clips"]]
    gap = timedelta(seconds=float(sc.get("gap_s", 30)))
    start = (datetime.fromisoformat(sc["start_time"]) if sc.get("start_time")
             else parse_seq_start(clips[0]["seq"]) or datetime(2000, 1, 1))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    store, estore, ids = EventStore(out / "events.db"), EvalStore(out / "eval.db"), IdAlloc()
    cursor, results, info, videos = start, [], {}, {}
    for c in clips:
        d = find_seq_dir(root, c["seq"], c.get("split"))
        ends = []
        for sensor in sensors:
            src = SequenceSource(d, sensor)
            videos[f"{sensor}/{src.seq}"] = str(src.video_path)              # iz sınıflandırıcısı kareleri buradan okur
            det = make_detector(det_cfg, sensor, src, base)
            info = info or detector_info(det)
            results.append(run_clip(src, det, trk, ids, store, estore, cursor, sensor, sc.get("match_iou", 0.5)))
            src.close()
            ends.append(cursor + timedelta(seconds=src.n / src.fps))
        cursor = max(ends) + gap
    warnings = threshold_warnings(info, trk)
    record_run_meta(store, scenario=sc.get("name", "?"), mode=det_cfg.get("mode") or "onnx", info=info, trk=trk, sensors=sensors,
                    sim_start=start, sim_end=cursor - gap, warnings=warnings, extra={"videos": json.dumps(videos, ensure_ascii=False)})
    store.close(); estore.close()
    summary = aggregate(results)
    snap = {k: v for k, v in sc.items() if not k.startswith("_")}
    (out / "run.json").write_text(json.dumps({
        "scenario": snap, "event_schema": EVENT_SCHEMA_VERSION, "created": iso(datetime.now()), "detector": info, "warnings": warnings,
        "tracker": trk, "summary": summary, "clips": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary, results
