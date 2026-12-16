"""Tek doğruluk kaynağı: tool şemaları ve çağrı doğrulama.

Yeni DL modeli / tool eklerken sadece bu dosya güncellenir; mock DB, yürütücü ve
spec örnekleyici buradaki enum'ları ve TOOLS sözlüğünü okur.

KANONİK KURAL: Varsayılan değere eşit argümanlar çağrıya YAZILMAZ.
(örn. object_class="any" yazılmaz, min_confidence=0.5 yazılmaz.)
Eğitim verisinde bu kuralın tutarlı olması modelin işini kolaylaştırır.
"""

SCHEMA_VERSION = "0.1"

TIME_PRESETS = ["last_5m", "last_15m", "last_hour", "today", "yesterday", "last_24h", "custom"]
OBJECT_CLASSES = ["drone", "bird", "aircraft", "helicopter", "unknown", "any"]
DIRECTIONS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW", "any"]
SORT_BY = ["time", "confidence", "speed"]
GROUP_BY = ["object_class", "zone", "hour", "direction"]
CANNOT_REASONS = ["unsupported", "ambiguous", "no_data_source"]

# zone_id -> Türkçe ad (kullanıcılar bölgeyi bu adlarla anar)
ZONES = {
    "zone_north_gate": "Kuzey Kapı",
    "zone_east_fence": "Doğu Çit Hattı",
    "zone_south_road": "Güney Yolu",
    "zone_west_field": "Batı Tarlası",
    "zone_hangar_area": "Hangar Bölgesi",
}
ZONE_IDS = list(ZONES) + ["any"]


def P(type_, required=False, enum=None, default=None, lo=None, hi=None):
    return {"type": type_, "required": required, "enum": enum,
            "default": default, "lo": lo, "hi": hi}


TIME_ARGS = {
    "time_preset": P("str", required=True, enum=TIME_PRESETS),
    "custom_minutes_ago": P("int", lo=1, hi=10080),  # sadece time_preset="custom" ise
}

FILTER_ARGS = {
    "object_class": P("str", enum=OBJECT_CLASSES, default="any"),
    "approach_direction": P("str", enum=DIRECTIONS, default="any"),
    "zone_id": P("str", enum=ZONE_IDS, default="any"),
    "min_confidence": P("float", default=0.5, lo=0.0, hi=1.0),
}

TOOLS = {
    "query_tracks": {
        "description": "Filtreye uyan track'leri listeler.",
        "params": {**TIME_ARGS, **FILTER_ARGS,
                   "sort_by": P("str", enum=SORT_BY, default="time"),
                   "limit": P("int", default=10, lo=1, hi=50)},
    },
    "count_tracks": {
        "description": "Filtreye uyan track sayısı; group_by ile gruplama.",
        "params": {**TIME_ARGS, **FILTER_ARGS,
                   "group_by": P("str", enum=GROUP_BY)},
    },
    "get_track_details": {
        "description": "Tek bir track'in rota, hız ve bölge geçmişi.",
        "params": {"track_id": P("str", required=True)},
    },
    "get_system_status": {"description": "Kamera, FPS, sıcaklık, son olay zamanı.", "params": {}},
    "list_zones": {"description": "Tanımlı bölgeleri döndürür.", "params": {}},
    "cannot_answer": {
        "description": "Desteklenmeyen veya belirsiz istek.",
        "params": {"reason": P("str", required=True, enum=CANNOT_REASONS)},
    },
    "propose_alert_rule": {
        "description": "Alarm kuralı ÖNERİR; uygulamaz, insan onayı bekler.",
        "params": {"object_class": P("str", enum=OBJECT_CLASSES, default="any"),
                   "zone_id": P("str", enum=ZONE_IDS, default="any"),
                   "min_confidence": P("float", default=0.5, lo=0.0, hi=1.0)},
    },
}


def validate_call(call):
    """call = {"name": str, "arguments": dict}. Hata kodlarının listesini döndürür (boşsa geçerli)."""
    name = call.get("name")
    args = call.get("arguments", {})
    if name not in TOOLS:
        return [f"unknown_tool:{name}"]
    spec = TOOLS[name]["params"]
    errs = []
    for k in args:
        if k not in spec:
            errs.append(f"unknown_arg:{k}")
    for k, p in spec.items():
        if k not in args:
            if p["required"]:
                errs.append(f"missing_arg:{k}")
            continue
        v, t = args[k], p["type"]
        if t == "int" and (not isinstance(v, int) or isinstance(v, bool)):
            errs.append(f"type:{k}"); continue
        if t == "float" and (not isinstance(v, (int, float)) or isinstance(v, bool)):
            errs.append(f"type:{k}"); continue
        if t == "str" and not isinstance(v, str):
            errs.append(f"type:{k}"); continue
        if p["enum"] and v not in p["enum"]:
            errs.append(f"enum:{k}={v}")
        if p["lo"] is not None and v < p["lo"]:
            errs.append(f"range:{k}")
        if p["hi"] is not None and v > p["hi"]:
            errs.append(f"range:{k}")
        if p["default"] is not None and v == p["default"]:
            errs.append(f"non_canonical_default:{k}")
    if "time_preset" in spec:
        preset, has = args.get("time_preset"), "custom_minutes_ago" in args
        if preset == "custom" and not has:
            errs.append("custom_requires_minutes")
        if preset != "custom" and has:
            errs.append("minutes_only_with_custom")
    return errs
