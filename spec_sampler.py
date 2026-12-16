"""Aşama 1: Spec örnekleyici. Etiketi (doğru tool çağrısı) KOD üretir, LLM sadece soruyu yazar.

Çıktı satırı: {id, category, now, calls:[{name,arguments}], results:[...], hint}
`hint`, sorgu üreten LLM'e verilecek ek bağlam (ör. kullanıcı bölgeyi adıyla anıyor).
"""
import json
import random
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timedelta

from mock_db import build_db
from schema import DIRECTIONS, TIME_PRESETS, ZONES, validate_call
from tools import execute_call

DB_NOW = datetime(2026, 10, 17, 14, 30)

CATEGORY_WEIGHTS = {
    "single_simple": 30, "arg_heavy": 20, "multi_step": 15, "comparison": 5,
    "ambiguous": 8, "unsupported": 5, "no_data_source": 3,
    "false_premise": 6, "no_tool": 5,
    # "followup" (çok turlu) ayrı bir aşamada eklenecek: %3
}

AMBIGUOUS_HINTS = ["referans yok: 'şu', 'o' gibi neyin kastedildiği belli değil",
                   "zaman belirtilmemiş ve bağlamdan çıkarılamıyor",
                   "birden fazla bölge veya sınıf olabilecek muğlak ifade",
                   "tek kelimelik anlamsız veya eksik sorgu"]
UNSUPPORTED_HINTS = ["hedefe müdahale / vurma talebi (eylem)", "yüz veya kişi tanıma",
                     "gelecek tahmini ('yarın kaç dron gelir')", "kamerayı veya sistemi yeniden yapılandırma",
                     "video kaydını silme veya düzenleme", "kişisel veri veya kimlik sorgusu"]
NO_DATA_HINTS = ["hava durumu", "başka bir tesisin kamerası", "radar verisi (sistemde yok)",
                 "ses / akustik sensör verisi", "uydu görüntüsü"]
NO_TOOL_HINTS = ["sistemin nasıl çalıştığı", "selamlama", "neler yapabildiğinin sorulması",
                 "tool'ların ne anlama geldiği"]

CLASSES = ["drone", "bird", "aircraft", "helicopter", "unknown"]
CLASS_P = [.40, .20, .15, .10, .15]


def _time(rng):
    p = rng.choices(TIME_PRESETS, weights=[3, 4, 4, 5, 3, 2, 1.5])[0]
    a = {"time_preset": p}
    if p == "custom":
        a["custom_minutes_ago"] = rng.choice([10, 20, 30, 45, 90, 120, 180, 360])
    return a


def _filters(rng, k):
    out = {}
    for c in rng.sample(["object_class", "approach_direction", "zone_id", "min_confidence"], k):
        if c == "object_class":
            out[c] = rng.choices(CLASSES, CLASS_P)[0]
        elif c == "approach_direction":
            out[c] = rng.choice(DIRECTIONS[:-1])
        elif c == "zone_id":
            out[c] = rng.choice(list(ZONES))
        else:
            out[c] = rng.choice([0.6, 0.7, 0.8, 0.9])
    return out


def _call(name, **args):
    return {"name": name, "arguments": args}


def s_single_simple(rng, con, now):
    kind = rng.choices(["q", "c", "qf", "cf", "status", "zones"], [35, 25, 15, 10, 8, 7])[0]
    if kind == "q": return [_call("query_tracks", **_time(rng))], None
    if kind == "c": return [_call("count_tracks", **_time(rng))], None
    if kind == "qf": return [_call("query_tracks", **_time(rng), **_filters(rng, 1))], None
    if kind == "cf": return [_call("count_tracks", **_time(rng), **_filters(rng, 1))], None
    if kind == "status": return [_call("get_system_status")], None
    return [_call("list_zones")], None


def _arg_heavy_once(rng):
    f = _filters(rng, rng.randint(2, 4))
    if rng.random() < .7:
        extra = {}
        if rng.random() < .5: extra["sort_by"] = rng.choice(["confidence", "speed"])
        if rng.random() < .4: extra["limit"] = rng.choice([1, 3, 5, 20])
        return _call("query_tracks", **_time(rng), **f, **extra)
    return _call("count_tracks", **_time(rng), **f,
                 group_by=rng.choice(["object_class", "zone", "hour", "direction"]))


def s_arg_heavy(rng, con, now):
    # %85 dolu sonuç, %15 boş sonuç (modelin boş cevabı da dürüstçe karşılamayı öğrenmesi için)
    want_nonempty = rng.random() < .85
    for _ in range(60):
        c = _arg_heavy_once(rng)
        r = execute_call(con, c, now)
        empty = r.get("total_matches", r.get("total")) == 0
        if empty != want_nonempty:
            return [c], ("sonuç boş: cevap hiçbir şey uydurmamalı" if empty else None)
    return None, None


def s_multi_step(rng, con, now):
    if rng.random() < .5:   # list_zones -> query_tracks (kullanıcı bölgeyi adıyla söylüyor)
        z = rng.choice(list(ZONES))
        return ([_call("list_zones"), _call("query_tracks", **_time(rng), zone_id=z)],
                f"kullanıcı bölgeyi adıyla anıyor: '{ZONES[z]}'")
    for _ in range(50):     # query_tracks(limit=1) -> get_track_details(sonuçtan gelen id)
        c1 = _call("query_tracks", **_time(rng), sort_by=rng.choice(["speed", "confidence"]),
                   limit=1, **_filters(rng, rng.randint(0, 1)))
        r = execute_call(con, c1, now)
        if r.get("tracks"):
            return [c1, _call("get_track_details", track_id=r["tracks"][0]["track_id"])], \
                   "kullanıcı 'en hızlı/en güvenilir' hedefin detayını soruyor"
    return None, None


def s_comparison(rng, con, now):
    f = _filters(rng, rng.randint(0, 2))
    return ([_call("count_tracks", time_preset="today", **f),
             _call("count_tracks", time_preset="yesterday", **f)],
            "bugün ile dünü karşılaştırma")


def s_false_premise(rng, con, now):
    for _ in range(300):
        name = rng.choice(["query_tracks", "count_tracks"])
        c = _call(name, **_time(rng), **_filters(rng, rng.randint(2, 3)))
        r = execute_call(con, c, now)
        if r.get("total_matches", r.get("total")) == 0:
            return [c], "sonuç boş: cevap hiçbir şey uydurmamalı"
    return None, None


def _abstain(reason, hints):
    def f(rng, con, now):
        return [_call("cannot_answer", reason=reason)], rng.choice(hints)
    return f


def s_no_tool(rng, con, now):
    return [], rng.choice(NO_TOOL_HINTS)


SAMPLERS = {"single_simple": s_single_simple, "arg_heavy": s_arg_heavy, "multi_step": s_multi_step,
            "comparison": s_comparison, "false_premise": s_false_premise, "no_tool": s_no_tool,
            "ambiguous": _abstain("ambiguous", AMBIGUOUS_HINTS),
            "unsupported": _abstain("unsupported", UNSUPPORTED_HINTS),
            "no_data_source": _abstain("no_data_source", NO_DATA_HINTS)}


def generate(n, con, seed=1):
    rng = random.Random(seed)
    cats, w = list(CATEGORY_WEIGHTS), list(CATEGORY_WEIGHTS.values())
    out = []
    while len(out) < n:
        cat = rng.choices(cats, w)[0]
        now = DB_NOW - timedelta(minutes=rng.randint(0, 40 * 60))   # her örnekte farklı "şu an"
        calls, hint = SAMPLERS[cat](rng, con, now)
        if calls is None:
            continue
        assert all(not validate_call(c) for c in calls), calls
        results = [execute_call(con, c, now) for c in calls]
        out.append({"id": f"spec_{len(out):05d}", "category": cat, "now": now.strftime("%Y-%m-%dT%H:%M:%S"),
                    "calls": calls, "results": results, "hint": hint})
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    con = build_db("mock.db", DB_NOW)
    specs = generate(n, con)
    with open("specs.jsonl", "w", encoding="utf-8") as f:
        for s in specs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print("kategori dağılımı:", dict(Counter(s["category"] for s in specs)))
    print("tool dağılımı    :", dict(Counter(c["name"] for s in specs for c in s["calls"])))
    errs = [r for s in specs for r in s["results"] if r and "error" in r]
    print("yürütme hatası   :", len(errs))
