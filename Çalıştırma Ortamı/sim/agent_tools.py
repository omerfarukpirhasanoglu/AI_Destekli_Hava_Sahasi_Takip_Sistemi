"""Ajanın araçları (agent-tools-0.3): GERÇEK olay deposunu (events.db) sorgular. 'Şu an' = sanal saat.
Nedensellik: ajan yalnızca şu ana kadar ONAYLANMIŞ izleri bilir; sürmekte olan izlerin özeti yalnızca şu ana kadarki noktalardan yeniden hesaplanır.
Bir iz, son tespitinden sonra max_age kare geçmeden (ya da klip bitmeden) 'ended' sayılmaz: iz kapanışı da şu an'dan sonrasının bilgisidir.

0.2 -> 0.3: time_preset artık isteğe bağlı (varsayılan all); since/until (mutlak aralık) ve status filtresi; sayısal aralık doğrulaması
(sessiz kırpma yok); propose_alert_rule (yalnızca ÖNERİ, insan onayı bekler); get_system_status eşik/sağlayıcı/uyarı alanları."""
import json
from datetime import datetime, timedelta

from .core import DIRECTIONS, SECTORS, SECTOR_TR, Det, VirtualClock, iso, sector_of
from .events import summarize_track
from .tracker import Track

TOOLS_VERSION = "agent-tools-0.3"
SECT_IDS = [s for row in SECTORS for s in row]


def P(t, d, e=None, lo=None, hi=None):
    out = {"type": t, "description": d}
    if e:
        out["enum"] = e
    if lo is not None:
        out["minimum"] = lo
    if hi is not None:
        out["maximum"] = hi
    return out


COND = {"sensor": P("string", "Sensör. Belirtilmediyse yazma.", ["infrared", "visible", "any"]),
        "approach": P("string", "Hedef kameraya yaklaşıyor mu (kutu büyüyor mu).", ["approaching", "steady", "receding", "any"]),
        "direction": P("string", "Görüntü düzleminde hareket yönü.", [*DIRECTIONS, "stationary", "any"]),
        "sector": P("string", "Giriş ya da çıkış sektörü; id'yi list_sectors'tan al.", [*SECT_IDS, "any"]),
        "min_confidence": P("number", "Minimum güven (0-1). Belirtilmediyse yazma.", lo=0, hi=1)}
FILT = {"time_preset": P("string", "Şu andan geriye zaman aralığı. Belirtilmediyse tüm geçmiş.", ["last_5m", "last_15m", "last_hour", "all", "custom"]),
        "custom_minutes_ago": P("integer", "Yalnız time_preset=custom iken: kaç dakika öncesi.", lo=1, hi=100000),
        "since": P("string", "Mutlak başlangıç, 'YYYY-MM-DD HH:MM:SS'. Yalnız kullanıcı saat/tarih verdiyse."),
        "until": P("string", "Mutlak bitiş, 'YYYY-MM-DD HH:MM:SS'. Şu andan ilerisi görülmez."),
        "status": P("string", "active: şu an sürüyor; ended: bitti.", ["active", "ended", "any"]),
        **COND}
SPEC = {"query_tracks": ("Filtreye uyan onaylı izleri listeler.", {**FILT, "sort_by": P("string", "Sıralama. Varsayılan time.", ["time", "confidence", "speed", "duration"]),
                                                                    "limit": P("integer", "En fazla kaç kayıt (1-50, varsayılan 10).", lo=1, hi=50)}, []),
        "count_tracks": ("Onaylı iz sayısı; group_by ile gruplama.", {**FILT, "group_by": P("string", "Gruplama (isteğe bağlı).", ["sensor", "approach", "direction", "entry_sector", "status"])}, []),
        "get_track_details": ("Tek izin ayrıntısı ve yol özeti.", {"track_id": P("integer", "İz numarası; asla uydurma.", lo=1)}, ["track_id"]),
        "get_system_status": ("Sanal saat, sensörler, iz sayıları, dedektör ve eşik ayarları, uyarılar.", {}, []),
        "list_sectors": ("Görüntüdeki 3x3 sektör ızgarasının id'leri ve Türkçe adları.", {}, []),
        "propose_alert_rule": ("Alarm kuralı ÖNERİR; insan onaylamadan etkinleşmez. En az bir koşul gerekir.",
                               {"name": P("string", "Kuralın kısa adı."), **COND,
                                "min_duration_s": P("number", "En az bu kadar saniye süren izler.", lo=0, hi=3600)}, ["name"]),
        "cannot_answer": ("Yapılamayan, belirsiz ya da verisi olmayan istek için.", {"reason": P("string", "unsupported: yapamam; ambiguous: belirsiz; no_data_source: verim yok.", ["unsupported", "ambiguous", "no_data_source"])}, ["reason"])}
TOOLS_SPEC = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": r}}} for n, (d, p, r) in SPEC.items()]
MINUTES = {"last_5m": 5, "last_15m": 15, "last_hour": 60}
RULE_CONDS = ("sensor", "approach", "direction", "sector", "min_confidence", "min_duration_s")


def _parse_ts(v):
    return datetime.fromisoformat(str(v).strip().replace(" ", "T"))


def validate(name, args):
    if name not in SPEC:
        return [f"bilinmeyen araç: {name}"]
    if not isinstance(args, dict):
        return ["argümanlar nesne olmalı"]
    _, props, req = SPEC[name]
    errs = [f"bilinmeyen argüman: {k}" for k in args if k not in props] + [f"eksik argüman: {k}" for k in req if k not in args]
    for k, v in args.items():
        p = props.get(k)
        if not p:
            continue
        t = p["type"]
        ok = (isinstance(v, (int, float)) and not isinstance(v, bool)) if t == "number" else (isinstance(v, int) and not isinstance(v, bool)) if t == "integer" else isinstance(v, str)
        if not ok:
            errs.append(f"{k} tipi {t} olmalı")
            continue
        if "enum" in p and v not in p["enum"]:
            errs.append(f"{k}={v!r} geçersiz; izinli: {p['enum']}")
        if t in ("number", "integer") and ("minimum" in p and v < p["minimum"] or "maximum" in p and v > p["maximum"]):
            errs.append(f"{k}={v} aralık dışı ({p.get('minimum')}..{p.get('maximum')})")
    if args.get("time_preset") == "custom" and "custom_minutes_ago" not in args:
        errs.append("custom için custom_minutes_ago gerekli")
    parsed = {}
    for k in ("since", "until"):
        if isinstance(args.get(k), str):
            try:
                parsed[k] = _parse_ts(args[k])
            except ValueError:
                errs.append(f"{k} biçimi 'YYYY-MM-DD HH:MM:SS' olmalı: {args[k]!r}")
    if len(parsed) == 2 and parsed["since"] > parsed["until"]:
        errs.append("since, until'den büyük olamaz")
    if name == "propose_alert_rule" and not any(args.get(c) not in (None, "any") for c in RULE_CONDS):
        errs.append("en az bir koşul gerekli (sensor, approach, direction, sector, min_confidence, min_duration_s)")
    return errs


def _meta(con):
    return dict(con.execute("SELECT key,value FROM meta").fetchall())


def _clips(con):
    return {(r["sensor"], r["clip"]): dict(r) for r in con.execute("SELECT * FROM clips")}


def _int(v, d):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return d


def _status(r, now, max_age, c):
    """İz, son tespitinden sonra max_age+1 kare geçince (takipçi o karede kapatır) ya da klip bitince biter; şu an bunlardan önceyse sürüyordur."""
    over = datetime.fromisoformat(r["last_seen"]) + timedelta(seconds=(max_age + 1) / c["fps"])
    return "ended" if now >= min(over, datetime.fromisoformat(c["end_ts"])) else "active"


def _asof(con, row, now, clips, max_age):
    r = dict(row)
    c = clips[(r["sensor"], r["clip"])]
    if r["last_seen"] <= iso(now):
        r["status"] = _status(r, now, max_age, c)
        return r
    pts = con.execute("SELECT frame,cx,cy,w,h,conf FROM track_points WHERE track_id=? AND ts<=? ORDER BY frame", (r["track_id"], iso(now))).fetchall()
    tr = Track(hist=[(p[0], Det(p[5], p[1], p[2], p[3], p[4])) for p in pts], last_frame=pts[-1][0], public_id=r["track_id"], confirm_frame=r["confirm_frame"])
    s = summarize_track(tr, r["sensor"], r["clip"], VirtualClock(datetime.fromisoformat(c["start_ts"]), c["fps"]), c["width"] / c["height"], c["fps"], "active")
    s["status"] = "active"
    return s


def _window(now, a):
    start, end = None, iso(now)
    mins = a.get("custom_minutes_ago") if a.get("time_preset") == "custom" else MINUTES.get(a.get("time_preset"))
    if mins:
        start = iso(now - timedelta(minutes=mins))
    if "since" in a:
        s = iso(_parse_ts(a["since"]))
        start = max(start, s) if start else s
    if "until" in a:
        end = min(end, iso(_parse_ts(a["until"])))
    return start, end


def _visible(con, now, a):
    clips, max_age = _clips(con), _int(_meta(con).get("max_age"), 20)
    start, end = _window(now, a)
    rows = con.execute("SELECT * FROM tracks WHERE confirm_ts<=? ORDER BY first_seen", (iso(now),)).fetchall()
    out = []
    for row in rows:
        if a.get("sensor", "any") not in ("any", row["sensor"]):
            continue
        r = _asof(con, row, now, clips, max_age)
        if (start and r["last_seen"] < start) or r["first_seen"] > end:
            continue
        if a.get("status", "any") not in ("any", r["status"]):
            continue
        if a.get("approach", "any") not in ("any", r["approach"]) or a.get("direction", "any") not in ("any", r["direction"]):
            continue
        if a.get("sector", "any") not in ("any", r["entry_sector"], r["exit_sector"]) or r["max_conf"] < a.get("min_confidence", 0):
            continue
        if r["duration_s"] < a.get("min_duration_s", 0):
            continue
        out.append(r)
    return out


def _brief(r):
    return {"track_id": r["track_id"], "sensor": r["sensor"], "first_seen": r["first_seen"][:19], "last_seen": r["last_seen"][:19], "duration_s": r["duration_s"],
            "status": r["status"], "approach": r["approach"], "direction": r["direction"], "entry_sector": r["entry_sector"], "exit_sector": r["exit_sector"],
            "max_conf": r["max_conf"], "speed_mean": r["speed_mean"]}


def compact(res, limit=3500):
    """SLM'e giden sonucu GEÇERLİ JSON olarak sınırla: ortadan kesmek yerine satır at ve bunu açıkça işaretle (truncated/omitted)."""
    size = lambda o: len(json.dumps(o, ensure_ascii=False))
    if size(res) <= limit:
        return res
    out = dict(res)
    for key in ("tracks", "path", "groups"):
        v = out.get(key)
        if isinstance(v, list) and len(v) > 1:
            n0 = len(v)
            while len(v) > 1 and size({**out, key: v, "truncated": True, "omitted": n0 - len(v)}) > limit:
                v = v[:-1]
            out.update({key: v, "truncated": True, "omitted": n0 - len(v)})
        elif isinstance(v, dict) and len(v) > 1:
            items, n0 = list(v.items()), len(v)
            while len(items) > 1 and size({**out, key: dict(items), "truncated": True, "omitted": n0 - len(items)}) > limit:
                items = items[:-1]
            out.update({key: dict(items), "truncated": True, "omitted": n0 - len(items)})
    return out


def rule_from_args(args):
    return {"name": args["name"][:80], **{k: args[k] for k in RULE_CONDS if args.get(k) not in (None, "any")}}


def run_tool(con, name, args, now):
    errs = validate(name, args)
    if errs:
        return {"error": "invalid_call", "details": errs}
    if name in ("query_tracks", "count_tracks"):
        rs = _visible(con, now, args)
        if name == "count_tracks":
            out = {"now": iso(now)[:19], "total": len(rs)}
            if "group_by" in args:
                g = {}
                for r in rs:
                    g[str(r[args["group_by"]])] = g.get(str(r[args["group_by"]]), 0) + 1
                out["groups"] = dict(sorted(g.items(), key=lambda kv: -kv[1]))
            return out
        key = {"time": lambda r: r["first_seen"], "confidence": lambda r: r["max_conf"], "speed": lambda r: r["speed_mean"], "duration": lambda r: r["duration_s"]}[args.get("sort_by", "time")]
        rs.sort(key=key, reverse=True)
        lim = args.get("limit", 10)
        return {"now": iso(now)[:19], "total_matches": len(rs), "returned": min(lim, len(rs)), "tracks": [_brief(r) for r in rs[:lim]]}
    if name == "get_track_details":
        row = con.execute("SELECT * FROM tracks WHERE track_id=? AND confirm_ts<=?", (args["track_id"], iso(now))).fetchone()
        if not row:
            return {"error": "track_not_found", "track_id": args["track_id"]}
        r = _asof(con, row, now, _clips(con), _int(_meta(con).get("max_age"), 20))
        pts = con.execute("SELECT ts,cx,cy,w,h FROM track_points WHERE track_id=? AND ts<=? ORDER BY frame", (r["track_id"], iso(now))).fetchall()
        step = max(1, len(pts) // 8)
        return {**_brief(r), "n_points": len(pts), "sectors_visited": list(dict.fromkeys(sector_of(p[1], p[2]) for p in pts)),
                "path": [{"ts": p[0][11:19], "cx": round(p[1], 3), "cy": round(p[2], 3), "size": round((p[3] * p[4]) ** .5, 4)} for p in pts[::step][:9]]}
    if name == "get_system_status":
        meta = _meta(con)
        max_age = _int(meta.get("max_age"), 20)
        clips = _clips(con)
        rows = con.execute("SELECT * FROM tracks WHERE confirm_ts<=?", (iso(now),)).fetchall()
        last = max((r["confirm_ts"] for r in rows), default=None)
        active = sum(1 for r in rows if _status(r, now, max_age, clips[(r["sensor"], r["clip"])]) == "active")
        try:
            warnings = json.loads(meta.get("warnings") or "[]")
        except ValueError:
            warnings = []
        return {"now": iso(now)[:19], "sensors": sorted({r["sensor"] for r in con.execute("SELECT sensor FROM clips")}), "tracks_known": len(rows),
                "tracks_active": active, "last_event_time": last[:19] if last else None,
                "detector_mode": meta.get("detector_mode"), "detector_provider": meta.get("detector_provider"), "detector_conf": meta.get("detector_conf"),
                "det_thr": meta.get("det_thr"), "confirm_hits": meta.get("confirm_hits"), "max_age": meta.get("max_age"), "warnings": warnings}
    if name == "list_sectors":
        return {"sectors": [{"id": s, "name_tr": SECTOR_TR[s]} for s in SECT_IDS]}
    if name == "propose_alert_rule":
        rule = rule_from_args(args)
        n = len(_visible(con, now, {k: v for k, v in rule.items() if k != "name"}))
        return {"status": "pending_approval", "rule": rule, "matches_so_far": n, "now": iso(now)[:19],
                "note": "Bu yalnızca bir öneridir; operatör onaylamadan hiçbir kural etkinleşmez."}
    return {"status": "declined", "reason": args["reason"]}
