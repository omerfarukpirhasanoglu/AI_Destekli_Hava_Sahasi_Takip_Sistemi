"""Bir klibi (sekans x sensör) baştan sona koşturur: dedektör -> takip -> olay deposu + değerlendirme deposu."""
import time

from .core import VirtualClock, iou, iso
from .events import summarize_track
from .tracker import Tracker


def match_frame(gt, dets, iou_thr):
    """Karede tek hedef: (tp, fp, fn). Aynı hedefe ikinci tespit = FP (eval_detector.py ile aynı kural)."""
    if gt is None:
        return 0, len(dets), 0
    tp = 0
    for d in sorted(dets, key=lambda d: -d.conf):
        if tp == 0 and iou(gt.box(), d.box()) >= iou_thr:
            tp = 1
    return tp, len(dets) - tp, (0 if tp else 1)


def run_clip(source, detector, trk_cfg, ids, store, estore, start, sensor, match_iou=0.5,
             detector_frames=None, on_frame=None, should_stop=None):
    clock = VirtualClock(start, source.fps)
    tracker = Tracker(aspect=source.aspect, ids=ids, **trk_cfg)
    thr = tracker.det_thr
    tp_t = fp_t = fn_t = fa_frames = neg_frames = gt_frames = 0
    frame_rows, done, det_ms, run_ms = [], [], [], []

    def write_points(t, items):
        store.add_points([(t.public_id, sensor, iso(clock.at(f)), f, d.cx, d.cy, d.w, d.h, round(d.conf, 4))
                          for f, d in items])

    def finalize(t, status):
        store.add_track(summarize_track(t, sensor, source.seq, clock, source.aspect, source.fps, status))
        true_f = []
        for f, d in t.hist:
            g = source.gt(f)
            if g is not None and iou(g.box(), d.box()) >= match_iou:
                true_f.append(f)
        estore.add_track_eval((t.public_id, sensor, source.seq, len(t.hist), len(true_f), int(not true_f)))
        done.append((t, true_f))

    processed = 0
    for i in range(source.n):
        if should_stop and should_stop():
            break
        t_det = time.perf_counter()
        dets = detector.detect(i)
        det_ms.append((time.perf_counter() - t_det) * 1e3)
        lm = getattr(detector, "last_ms", None)
        if lm and "run" in lm:
            run_ms.append(lm["run"])
        if detector_frames is not None:
            detector_frames.append(dets)
        step = tracker.update(i, dets)
        newly = {id(t) for t in step.newly_confirmed}
        for t in step.newly_confirmed:
            write_points(t, t.hist)                        # onaylanmadan önceki vuruşları geriye dönük yaz
        for t, d in step.matched:
            if id(t) not in newly:
                write_points(t, [(i, d)])
        for t in step.closed:
            finalize(t, "closed")
        gt = source.gt(i)
        thr_dets = [d for d in dets if d.conf >= thr]
        tp, fp, fn = match_frame(gt, thr_dets, match_iou)
        tp_t += tp; fp_t += fp; fn_t += fn
        if gt is None:
            neg_frames += 1
            fa_frames += int(bool(thr_dets))
        else:
            gt_frames += 1
        frame_rows.append((sensor, source.seq, i, iso(clock.at(i)), int(gt is not None),
                           gt.cx if gt else None, gt.cy if gt else None, gt.w if gt else None, gt.h if gt else None,
                           len(thr_dets), tp, fp, fn))
        processed = i + 1
        if on_frame:
            on_frame({
                "frame": i,
                "dets": [[d.conf, d.cx, d.cy, d.w, d.h] for d in dets],
                "gt": [gt.cx, gt.cy, gt.w, gt.h] if gt else None,
                "status": "2" if fn else "3" if fp else "1" if tp else "0",
                "pt": [[t.public_id, d.cx, d.cy, d.w, d.h, d.conf] for t, d in step.matched],
            })
    for t in tracker.finish():
        finalize(t, "open")
    estore.add_frames(frame_rows)
    store.add_clip(sensor=sensor, clip=source.seq, start_ts=iso(start), end_ts=iso(clock.at(processed)),
                   n_frames=processed, fps=source.fps, width=source.W, height=source.H)

    covered, alarms = set(), []
    for t, true_f in done:
        covered.update(true_f)
        if true_f:
            alarms.append(max(t.confirm_frame, true_f[0]))
    g0 = next((i for i in range(source.n) if source.gt(i) is not None), None)
    lat = (min(alarms) - g0) if alarms and g0 is not None else None
    return {"sensor": sensor, "clip": source.seq, "n_frames": processed, "duration_s": processed / source.fps,
            "gt_frames": gt_frames, "neg_frames": neg_frames, "det_tp": tp_t, "det_fp": fp_t, "det_fn": fn_t,
            "fa_frames": fa_frames, "tracks_confirmed": len(done),
            "tracks_true": sum(1 for _, f in done if f), "tracks_false": sum(1 for _, f in done if not f),
            "covered_gt_frames": len(covered), "latency_frames": lat,
            "latency_s": (lat / source.fps) if lat is not None else None,
            "timing": _timing(det_ms, run_ms)}


def _timing(det_ms, run_ms):
    """Kare başına dedektör süresi (kare çözme + ön işleme + çıkarım + son işleme) ve yalnız model çıkarımı; ms."""
    if not det_ms:
        return None
    q = sorted(det_ms)
    return {"frames": len(det_ms), "det_ms_mean": round(sum(det_ms) / len(det_ms), 2), "det_ms_p95": round(q[min(len(q) - 1, int(0.95 * len(q)))], 2),
            "infer_ms_mean": round(sum(run_ms) / len(run_ms), 2) if run_ms else None}


def aggregate(results):
    out = {}
    for sensor in sorted({r["sensor"] for r in results}):
        rs = [r for r in results if r["sensor"] == sensor]
        S = lambda k: sum(r[k] for r in rs)
        hours = S("duration_s") / 3600.0
        lats = sorted(r["latency_s"] for r in rs if r["latency_s"] is not None)
        with_gt = [r for r in rs if r["gt_frames"] > 0]
        out[sensor] = {
            "clips": len(rs), "frames": S("n_frames"), "hours": round(hours, 4),
            "gt_frames": S("gt_frames"), "neg_frames": S("neg_frames"),
            "det_precision": S("det_tp") / max(1, S("det_tp") + S("det_fp")),
            "det_recall": S("det_tp") / max(1, S("det_tp") + S("det_fn")),
            "fa_frame_rate": S("fa_frames") / max(1, S("neg_frames")),
            "tracks_confirmed": S("tracks_confirmed"), "tracks_true": S("tracks_true"), "tracks_false": S("tracks_false"),
            "false_tracks_per_hour": S("tracks_false") / hours if hours > 0 else None,
            "track_recall": S("covered_gt_frames") / max(1, S("gt_frames")),
            "fragmentation_mean": (sum(r["tracks_true"] for r in with_gt) / len(with_gt)) if with_gt else None,
            "latency_median_s": lats[len(lats) // 2] if lats else None,
            "clips_never_alarmed": sum(1 for r in with_gt if r["latency_frames"] is None),
            "det_ms_mean": (sum(r["timing"]["det_ms_mean"] * r["timing"]["frames"] for r in rs if r.get("timing")) /
                            max(1, sum(r["timing"]["frames"] for r in rs if r.get("timing")))) if any(r.get("timing") for r in rs) else None,
        }
    return out
