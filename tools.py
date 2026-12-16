"""Tool yürütücüleri. Hem eğitim verisi üretiminde (gerçek sonuçlar) hem de çıkarımda aynı kod kullanılır."""
from datetime import timedelta

from schema import validate_call

ISO = "%Y-%m-%dT%H:%M:%S"


def _window(args, now):
    p = args["time_preset"]
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return {
        "last_5m": (now - timedelta(minutes=5), now),
        "last_15m": (now - timedelta(minutes=15), now),
        "last_hour": (now - timedelta(hours=1), now),
        "today": (midnight, now),
        "yesterday": (midnight - timedelta(days=1), midnight),
        "last_24h": (now - timedelta(hours=24), now),
        "custom": (now - timedelta(minutes=args.get("custom_minutes_ago", 0)), now),
    }[p]


def _where(args, now):
    start, end = _window(args, now)
    conds = ["t.last_seen >= ?", "t.first_seen <= ?", "t.max_confidence >= ?"]
    params = [start.strftime(ISO), end.strftime(ISO), args.get("min_confidence", 0.5)]
    if args.get("object_class", "any") != "any":
        conds.append("t.object_class = ?"); params.append(args["object_class"])
    if args.get("approach_direction", "any") != "any":
        conds.append("t.approach_direction = ?"); params.append(args["approach_direction"])
    if args.get("zone_id", "any") != "any":
        conds.append("EXISTS (SELECT 1 FROM track_points p WHERE p.track_id=t.track_id AND p.zone_id=?)")
        params.append(args["zone_id"])
    return " AND ".join(conds), params


def _rows(con, sql, params=()):
    cur = con.execute(sql, params)
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def execute_call(con, call, now):
    errs = validate_call(call)
    if errs:
        return {"error": "invalid_call", "details": errs}
    name, args = call["name"], call.get("arguments", {})

    if name == "query_tracks":
        where, params = _where(args, now)
        order = {"time": "t.first_seen DESC", "confidence": "t.max_confidence DESC",
                 "speed": "t.max_speed_mps DESC"}[args.get("sort_by", "time")]
        total = con.execute(f"SELECT COUNT(*) FROM tracks t WHERE {where}", params).fetchone()[0]
        rows = _rows(con, f"""SELECT track_id, object_class, first_seen, last_seen, approach_direction,
                  entry_zone, max_speed_mps, max_confidence FROM tracks t WHERE {where}
                  ORDER BY {order} LIMIT ?""", params + [args.get("limit", 10)])
        return {"total_matches": total, "returned": len(rows), "tracks": rows}

    if name == "count_tracks":
        where, params = _where(args, now)
        total = con.execute(f"SELECT COUNT(*) FROM tracks t WHERE {where}", params).fetchone()[0]
        out = {"total": total}
        if "group_by" in args:
            col = {"object_class": "t.object_class", "zone": "t.entry_zone",
                   "hour": "strftime('%H', t.first_seen)",
                   "direction": "t.approach_direction"}[args["group_by"]]
            rows = con.execute(f"SELECT {col}, COUNT(*) FROM tracks t WHERE {where} GROUP BY 1 ORDER BY 2 DESC",
                               params).fetchall()
            out["groups"] = {str(k): v for k, v in rows}
        return out

    if name == "get_track_details":
        t = _rows(con, "SELECT * FROM tracks WHERE track_id=?", (args["track_id"],))
        if not t:
            return {"error": "track_not_found", "track_id": args["track_id"]}
        pts = _rows(con, "SELECT ts, x, y, zone_id, speed_mps, confidence FROM track_points "
                         "WHERE track_id=? ORDER BY ts", (args["track_id"],))
        zones = list(dict.fromkeys(p["zone_id"] for p in pts))
        from datetime import datetime
        dur = (datetime.strptime(t[0]["last_seen"], ISO) - datetime.strptime(t[0]["first_seen"], ISO)).seconds
        return {**t[0], "duration_s": dur, "zones_visited": zones, "points": pts}

    if name == "get_system_status":
        kv = dict(con.execute("SELECT key, value FROM system_status").fetchall())
        last = con.execute("SELECT MAX(last_seen) FROM tracks WHERE first_seen <= ?",
                           (now.strftime(ISO),)).fetchone()[0]
        return {**kv, "last_event_time": last, "current_time": now.strftime(ISO)}

    if name == "list_zones":
        return {"zones": _rows(con, "SELECT zone_id, name_tr FROM zones")}

    if name == "cannot_answer":
        return {"status": "declined", "reason": args["reason"]}

    if name == "propose_alert_rule":
        return {"status": "pending_human_approval", "proposed_rule": args}
