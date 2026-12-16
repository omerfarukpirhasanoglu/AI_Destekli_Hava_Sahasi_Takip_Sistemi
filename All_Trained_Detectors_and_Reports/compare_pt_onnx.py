#!/usr/bin/env python3
"""PT ↔ ONNX karşılaştırması (tez için): aynı kareler, aynı değerlendirme kodu, iki arka uç.

  python compare_pt_onnx.py --pt best.pt --onnx onnx/ir_n_640.onnx --root yolo_data --mod infrared --label ir_n_640
  python compare_pt_onnx.py --selftest

Ne ölçer:
  1) Doğruluk: mAP50 / mAP50-95 (tek sınıf, kareda en çok bir hedef; PT ve ONNX İÇİN AYNI kod), eşiklerde precision/recall/yanlış alarm.
  2) Uyuşma: aynı karede PT ve ONNX tespitleri ne kadar örtüşüyor (IoU, güven farkı, eşleşmeyen tespit sayısı).
  3) Eşleştirilmiş fark: PT doğru-ONNX yanlış (b) ve tersi (c) kareler, McNemar kesin testi.
  4) Altküme (zorluk etiketi, hedef boyutu) recall farkı.
  5) Hız: PT, ONNX-CPU, ONNX-CUDA; ön işleme + çıkarım + son işleme. Dosya boyutları.
Test seti ile ÇALIŞTIRMADAN önce protokolü hatırla: bu bir model seçimi değil, dönüşümün doğrulaması."""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "Çalıştırma Ortamı", HERE / "Simülasyon Ortamı", HERE.parent / "Simülasyon Ortamı"):   # sim paketi: aa/Çalıştırma Ortamı/sim
    if (_p / "sim").is_dir():
        sys.path.insert(0, str(_p))
sys.path.insert(0, str(HERE))
import eval_detector as E
from sim.onnx_detector import OnnxDetector

IOU_LEVELS = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def tup(dets):
    return [(d.conf, (d.cx, d.cy, d.w, d.h)) for d in dets]


def ap_at(files, preds, gts, thr):
    """Tek sınıf, kareda en çok bir hedef. Ultralytics tarzı: kesişim zarfı + 101 noktalı yamuk integrali."""
    n_gt = sum(gts[f] is not None for f in files)
    if n_gt == 0:
        return 0.0
    recs = []
    for f in files:
        used = False
        for conf, b in sorted(preds[f], key=lambda d: -d[0]):
            hit = gts[f] is not None and not used and E.iou(gts[f], b) >= thr
            used = used or hit
            recs.append((conf, int(hit)))
    if not recs:
        return 0.0
    recs.sort(key=lambda r: -r[0])
    tp = np.array([r[1] for r in recs], float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9)
    mrec, mpre = np.concatenate(([0.0], rec, [1.0])), np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


def map_scores(files, preds, gts):
    aps = [ap_at(files, preds, gts, t) for t in IOU_LEVELS]
    return {"map50": aps[0], "map50_95": float(np.mean(aps))}


def agreement(files, a, b, thr):
    n_a = n_b = m9 = m5 = same = a_only = b_only = 0
    ious, dconf = [], []
    for f in files:
        A, B = [d for d in a[f] if d[0] >= thr], [d for d in b[f] if d[0] >= thr]
        n_a += len(A); n_b += len(B); same += int(len(A) == len(B))
        for ca, ba in A:
            best, cb = max(((E.iou(ba, bb), c) for c, bb in B), default=(0.0, 0.0))
            m9 += best >= 0.9
            if best >= 0.5:
                m5 += 1; ious.append(best); dconf.append(abs(ca - cb))
            else:
                a_only += 1
        b_only += sum(1 for _, bb in B if max((E.iou(bb, ba) for _, ba in A), default=0.0) < 0.5)
    return {"n_pt": n_a, "n_onnx": n_b, "pt_matched_iou50": m5 / max(1, n_a), "pt_matched_iou90": m9 / max(1, n_a),
            "iou_mean": float(np.mean(ious)) if ious else None, "conf_absdiff_mean": float(np.mean(dconf)) if dconf else None,
            "conf_absdiff_max": float(np.max(dconf)) if dconf else None, "frames_same_count": same / max(1, len(files)),
            "pt_only": a_only, "onnx_only": b_only}


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def discordance(files, a, b, gts, thr):
    out = {"pos": [0, 0], "neg": [0, 0]}                     # [PT_iyi_ONNX_kötü, ONNX_iyi_PT_kötü]
    for f in files:
        ta, fa, _ = E.match_frame(gts[f], a[f], thr)
        tb, fb, _ = E.match_frame(gts[f], b[f], thr)
        if gts[f] is not None:                               # hedefli kare: yakalama
            out["pos"][0] += int(ta > 0 and tb == 0); out["pos"][1] += int(ta == 0 and tb > 0)
        else:                                                # hedefsiz kare: DOĞRU = alarm yok
            out["neg"][0] += int(fa == 0 and fb > 0); out["neg"][1] += int(fa > 0 and fb == 0)
    return {k: {"pt_ok_onnx_bad": v[0], "onnx_ok_pt_bad": v[1], "mcnemar_p": mcnemar_p(*v)} for k, v in out.items()}


def analyze(rows, root, mod, pt, ox, confs, imgsz, min_images=100):
    files = [r["file"] for r in rows if r["file"] in pt]
    rows = [r for r in rows if r["file"] in pt]
    gts = {r["file"]: E.read_box(root, mod, r) for r in rows}
    rep = {"n_img": len(files), "n_pos": sum(g is not None for g in gts.values()), "conf_thresholds": confs, "metrics": {}, "agreement": {}, "discordant": {}}
    for name, d in (("pt", pt), ("onnx", ox)):
        m = map_scores(files, d, gts)
        m["op"] = {str(t): E.operating_point([{"gt": gts[f], "dets": d[f]} for f in files], t) for t in confs}
        rep["metrics"][name] = m
    for t in confs:
        rep["agreement"][str(t)] = agreement(files, pt, ox, t)
        rep["discordant"][str(t)] = discordance(files, pt, ox, gts, t)
    sizes = {f: E.box_px_size(g, mod, imgsz) for f, g in gts.items() if g}
    subs, _ = E.build_subsets(rows, sizes, min_images)
    rep["subsets"] = {}
    for name, rs in subs.items():
        fl = [r["file"] for r in rs]
        rep["subsets"][name] = {"n_img": len(fl), "n_seq": len({r["seq"] for r in rs}),
                                **{k: {str(t): E.operating_point([{"gt": gts[f], "dets": d[f]} for f in fl], t) for t in confs[:1]}
                                   for k, d in (("pt", pt), ("onnx", ox))}}
    return rep


def bench(fn, imgs, warm=15):
    for im in imgs[:warm]:
        fn(im)
    ms = [fn(im) for im in imgs]
    tot = [m["pre"] + m["run"] + m["post"] for m in ms]
    return {"n": len(ms), "total_mean": statistics.mean(tot), "total_median": statistics.median(tot),
            "total_p95": sorted(tot)[min(len(tot) - 1, int(.95 * len(tot)))], "run_mean": statistics.mean(m["run"] for m in ms)}


def make_pt_fn(model, imgsz, floor, device):
    def fn(img):
        r = model.predict(source=img, imgsz=imgsz, conf=floor, device=device, verbose=False)[0]
        b = r.boxes
        dets = list(zip(b.conf.tolist(), [tuple(x) for x in b.xywhn.tolist()])) if len(b) else []
        return dets, {"pre": r.speed["preprocess"], "run": r.speed["inference"], "post": r.speed["postprocess"]}
    return fn


def fmt(v, pct=True):
    return "—" if v is None else (f"{100 * v:.2f}" if pct else f"{v:.2f}")


def render(rep):
    t0 = str(rep["conf_thresholds"][0])
    L = [f"## {rep.get('label', '')}: PT ↔ ONNX  ({rep['n_img']} kare, {rep['n_pos']} hedefli)", "",
         "| metrik | PT | ONNX | Δ (ONNX−PT) |", "|---|---|---|---|"]
    P, O = rep["metrics"]["pt"], rep["metrics"]["onnx"]
    L += [f"| mAP50 (%) | {fmt(P['map50'])} | {fmt(O['map50'])} | {100 * (O['map50'] - P['map50']):+.2f} |",
          f"| mAP50-95 (%) | {fmt(P['map50_95'])} | {fmt(O['map50_95'])} | {100 * (O['map50_95'] - P['map50_95']):+.2f} |"]
    for t in rep["conf_thresholds"]:
        p, o = P["op"][str(t)], O["op"][str(t)]
        for k, nm in (("recall", "Recall"), ("precision", "Precision"), ("false_alarm_frame_rate", "Yanlış alarm")):
            if p[k] is not None and o[k] is not None:
                L.append(f"| {nm} @{t} (%) | {fmt(p[k])} | {fmt(o[k])} | {100 * (o[k] - p[k]):+.2f} |")
    L += ["", f"### Tespit uyuşması (güven ≥ {t0})", "", "| ölçü | değer |", "|---|---|"]
    a = rep["agreement"][t0]
    L += [f"| PT tespitlerinin ONNX'te IoU≥0.5 karşılığı (%) | {fmt(a['pt_matched_iou50'])} |", f"| IoU≥0.9 karşılığı (%) | {fmt(a['pt_matched_iou90'])} |",
          f"| eşleşenlerde ortalama IoU | {fmt(a['iou_mean'], False) if a['iou_mean'] is None else f'{a['iou_mean']:.4f}'} |",
          f"| ortalama / en büyük |Δgüven| | {fmt(a['conf_absdiff_mean'], False) if a['conf_absdiff_mean'] is None else f'{a['conf_absdiff_mean']:.4f} / {a['conf_absdiff_max']:.4f}'} |",
          f"| aynı tespit sayısı olan kareler (%) | {fmt(a['frames_same_count'])} |", f"| yalnız PT'de / yalnız ONNX'te tespit | {a['pt_only']} / {a['onnx_only']} |",
          "", f"### Eşleştirilmiş fark (güven ≥ {t0}, McNemar kesin test)", "", "| kareler | PT iyi, ONNX kötü | ONNX iyi, PT kötü | p |", "|---|---|---|---|"]
    for k, nm in (("pos", "hedefli (yakalama)"), ("neg", "hedefsiz (alarm yok)")):
        d = rep["discordant"][t0][k]
        L.append(f"| {nm} | {d['pt_ok_onnx_bad']} | {d['onnx_ok_pt_bad']} | {d['mcnemar_p']:.3f} |")
    L += ["", f"### Altkümelerde recall @{t0} (%)", "", "| altküme | img | seq | PT | ONNX | Δ |", "|---|---|---|---|---|---|"]
    for n, s in rep["subsets"].items():
        p, o = s["pt"][t0]["recall"], s["onnx"][t0]["recall"]
        if p is not None and o is not None:
            L.append(f"| {n} | {s['n_img']} | {s['n_seq']} | {fmt(p)} | {fmt(o)} | {100 * (o - p):+.2f} |")
    if rep.get("speed"):
        L += ["", "### Hız (ms/kare, tek kare)", "", "| arka uç | ort. toplam | medyan | p95 | yalnız çıkarım |", "|---|---|---|---|---|"]
        for n, s in rep["speed"].items():
            L.append(f"| {n} | {s['total_mean']:.2f} | {s['total_median']:.2f} | {s['total_p95']:.2f} | {s['run_mean']:.2f} |")
    if rep.get("files"):
        L += ["", f"Dosya boyutu: PT {rep['files']['pt_mb']:.2f} MB, ONNX {rep['files']['onnx_mb']:.2f} MB.", f"Ortam: {json.dumps(rep.get('env', {}), ensure_ascii=False)}"]
    return "\n".join(L)


def main(a):
    from ultralytics import YOLO
    import ultralytics, onnxruntime
    rows = E.load_rows(a.root, a.mod, a.split)
    if a.limit:
        rows = sorted(rows, key=lambda r: r["file"])[::max(1, len(rows) // a.limit)][:a.limit]
    model = YOLO(a.pt)
    pt_fn = make_pt_fn(model, a.imgsz, a.floor, a.device)
    ox = OnnxDetector(a.onnx, provider=a.provider, conf=a.floor, imgsz=a.imgsz)
    print(f"ONNX sağlayıcı: {ox.providers} | girdi {ox.H}x{ox.W}" + ("  ! CUDA istendi ama etkin değil" if a.provider != "cpu" and not ox.cuda_active else ""))
    pt, oxd, miss = {}, {}, 0
    for i, r in enumerate(rows):
        img = cv2.imread(str(E.img_path(a.root, a.mod, r)))
        if img is None:
            miss += 1; continue
        pt[r["file"]] = pt_fn(img)[0]
        oxd[r["file"]] = tup(ox.detect(img))
        if (i + 1) % 200 == 0:
            print(f"\r  {i + 1}/{len(rows)}", end="", flush=True)
    print(f"\r  {len(pt)}/{len(rows)} kare (okunamayan: {miss}), ONNX çıktı biçimi: {ox.fmt}")
    rep = analyze(rows, a.root, a.mod, pt, oxd, a.conf, a.imgsz, a.min_images)
    rep.update({"label": a.label, "split": a.split, "onnx_output_format": ox.fmt,
                "env": {"ultralytics": ultralytics.__version__, "onnxruntime": onnxruntime.__version__, "onnx_providers": ox.providers, "onnx_input_hw": [ox.H, ox.W]},
                "files": {"pt_mb": Path(a.pt).stat().st_size / 1e6, "onnx_mb": Path(a.onnx).stat().st_size / 1e6}})
    imgs = [im for im in (cv2.imread(str(E.img_path(a.root, a.mod, r))) for r in rows[:a.speed_n + 15]) if im is not None]
    rep["speed"] = {f"PT ({a.device or 'otomatik'})": bench(lambda im: pt_fn(im)[1], imgs)}
    for prov in ("cpu", "cuda"):
        d = OnnxDetector(a.onnx, provider=prov, conf=a.floor, imgsz=a.imgsz)
        if prov == "cuda" and not d.cuda_active:
            continue
        rep["speed"][f"ONNX ({'CUDA' if d.cuda_active else 'CPU'})"] = bench(lambda im, d=d: (d.detect(im), d.last_ms)[1], imgs)
    if a.ultralytics_check:
        try:
            rep["ultralytics_val_pt"] = E.val_subset(model, "ALL", [r for r in rows if r["file"] in pt], a.root, a.mod, a.imgsz, 4, a.device, Path(__import__("tempfile").mkdtemp()), 0.001)
        except Exception as e:
            rep["ultralytics_val_pt"] = {"hata": str(e)}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.label}_pt_vs_onnx.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    md = render(rep)
    if "ultralytics_val_pt" in rep:
        md += f"\n\nKendi mAP hesabımızın doğrulaması (PT): Ultralytics val {json.dumps(rep['ultralytics_val_pt'])} ↔ bizim mAP50 {P50(rep)}"
    (out / f"{a.label}_pt_vs_onnx.md").write_text(md)
    print("\n" + md)


def P50(rep):
    return f"{100 * rep['metrics']['pt']['map50']:.2f} / mAP50-95 {100 * rep['metrics']['pt']['map50_95']:.2f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pt"); ap.add_argument("--onnx"); ap.add_argument("--root"); ap.add_argument("--label")
    ap.add_argument("--mod", choices=["infrared", "visible"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--floor", type=float, default=0.001, help="iki arka uçta da kullanılan en düşük güven (mAP için)")
    ap.add_argument("--conf", type=float, nargs="+", default=[0.25, 0.5])
    ap.add_argument("--provider", choices=["cpu", "cuda", "auto"], default="cpu", help="doğruluk karşılaştırmasında ONNX sağlayıcısı (hız bölümü ikisini de dener)")
    ap.add_argument("--device", default=None, help="PT cihazı (örn. 0 ya da cpu)")
    ap.add_argument("--limit", type=int); ap.add_argument("--speed-n", type=int, default=300)
    ap.add_argument("--min-images", type=int, default=100)
    ap.add_argument("--ultralytics-check", action="store_true", help="kendi mAP hesabımızı Ultralytics val ile (PT'de) çapraz doğrula")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        import runpy
        runpy.run_path(str(Path(__file__).resolve().parent / "tests" / "test_onnx.py"))
    else:
        for k in ("pt", "onnx", "root", "mod", "label"):
            if not getattr(args, k):
                sys.exit(f"--{k} gerekli")
        main(args)
