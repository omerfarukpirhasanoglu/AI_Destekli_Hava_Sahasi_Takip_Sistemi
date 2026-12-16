#!/usr/bin/env python3
"""Dedektör değerlendirmesi (TEST seti). Model seçimi bittikten sonra çalıştır; bu skorlara bakarak ayar YAPMA.

  python eval_detector.py --weights best.pt --root yolo_data --mod infrared --label ir_n_640
  python eval_detector.py --selftest          # ultralytics/torch gerektirmeyen mantık testleri

Raporlar:
  - Altküme başına: görüntü/sekans sayısı, mAP50 ve mAP50-95 (Ultralytics), ve belirli güven eşiklerinde
    precision / recall / YANLIŞ ALARM ORANI (hedefsiz karelerin kaçında ≥1 tespit var).
  - Altkümeler: tüm test, her zorluk etiketi (FM, LI, TC-HARD ...), etiketsiz, hedef boyutu üçlüleri.
  - Hız: ortalama ön işleme + çıkarım + son işleme (ms/kare), bu cihazda.
Küçük altkümelerde (az sekans) sayılar oynaktır: n_seq sütununa bak.
"""
import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # torch içe aktarılmadan önce

IMG_DIMS = {"infrared": (640, 512), "visible": (1920, 1080)}   # orijinal çözünürlükler (rapordan)


# ───────────────────────── saf mantık (torch gerektirmez) ─────────────────────────
def load_rows(root, mod, split="test"):
    with open(Path(root) / f"manifest_{mod}.jsonl", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return [r for r in rows if r["split"] == split]


def img_path(root, mod, row):
    return Path(root) / mod / "images" / row["file"]


def read_box(root, mod, row):
    p = Path(root) / mod / "labels" / row["file"].replace(".jpg", ".txt")
    t = p.read_text().strip()
    if not t:
        return None
    _, x, y, w, h = [float(v) for v in t.split()[:5]]
    return (x, y, w, h)


def box_px_size(box, mod, imgsz):
    """Hedefin sqrt(w*h) boyutu, modelin gördüğü (uzun kenarı imgsz olan) görüntüde piksel cinsinden."""
    W, H = IMG_DIMS[mod]
    s = imgsz / max(W, H)
    return math.sqrt(box[2] * box[3]) * math.sqrt(W * H) * s


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match_frame(gt, dets, thr, iou_thr=0.5):
    """Bir karede tek GT. dets: [(conf, (x,y,w,h))]. Dönüş: (tp, fp, fn). Aynı hedefe ikinci tespit = FP."""
    ds = sorted((d for d in dets if d[0] >= thr), key=lambda d: -d[0])
    if gt is None:
        return 0, len(ds), 0
    tp = 0
    for _, b in ds:
        if tp == 0 and iou(gt, b) >= iou_thr:
            tp = 1
    return tp, len(ds) - tp, (0 if tp else 1)


def operating_point(frames, thr):
    tp = fp = fn = 0
    neg = neg_alarm = 0
    for f in frames:
        a, b, c = match_frame(f["gt"], f["dets"], thr)
        tp += a; fp += b; fn += c
        if f["gt"] is None:
            neg += 1
            neg_alarm += (b > 0)
    return {"precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "false_alarm_frame_rate": neg_alarm / neg if neg else None,
            "n_neg": neg, "tp": tp, "fp": fp, "fn": fn}


def collect_frames(rows, root, mod, preds):
    return [{"file": r["file"], "gt": read_box(root, mod, r), "dets": preds.get(r["file"], [])} for r in rows]


def build_subsets(rows, sizes, min_images):
    """sizes: {file: hedef px boyutu} (yalnız hedefli kareler). Üçlü sınırları test setinin kendisinden gelir."""
    subs = {"ALL": rows}
    for t in sorted({t for r in rows for t in r["tags"]}):
        subs[f"attr:{t}"] = [r for r in rows if t in r["tags"]]
    subs["attr:NO_TAG"] = [r for r in rows if not r["tags"]]
    edges = None
    pos = [r for r in rows if r["file"] in sizes]
    if len(pos) >= 3 * min_images:
        lo, hi = np.percentile([sizes[r["file"]] for r in pos], [100 / 3, 200 / 3])
        edges = (float(lo), float(hi))
        subs[f"size:small(<{lo:.0f}px)"] = [r for r in pos if sizes[r["file"]] < lo]
        subs[f"size:medium({lo:.0f}-{hi:.0f}px)"] = [r for r in pos if lo <= sizes[r["file"]] < hi]
        subs[f"size:large(>={hi:.0f}px)"] = [r for r in pos if sizes[r["file"]] >= hi]
    return {k: v for k, v in subs.items() if k == "ALL" or len(v) >= min_images}, edges


def safe_name(s):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)


# ───────────────────────── Ultralytics katmanı (burada sınanmadı) ─────────────────────────
def with_oom_retry(fn, batch, what):
    """fn(batch) CUDA bellek hatası verirse batch'i yarıya indirip yeniden dener. (sonuç, kullanılan_batch) döner."""
    while True:
        try:
            return fn(batch), batch
        except RuntimeError as e:                      # torch.OutOfMemoryError, RuntimeError'ın alt sınıfı
            if "out of memory" not in str(e).lower():
                raise
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            if batch <= 1:
                raise SystemExit(f"{what}: batch=1'de bile bellek yetmedi. --device cpu ile dene (yavaş ama çalışır) "
                                 f"ya da --val-conf 0.01 ile aday kutu sayısını azalt.")
            print(f"\n  ! {what}: CUDA bellek hatası, batch {batch} -> {max(1, batch // 2)} ile yeniden deneniyor")
            batch = max(1, batch // 2)


def run_predict(model, rows, root, mod, imgsz, device, batch):
    """Kareleri `batch` boyutlu PARÇALAR halinde işler.
    NEDEN: Ultralytics'e yol listesi verilirse listedeki TÜM görüntüleri tek batch yapar ve batch parametresini yok sayar
    (1000 kare = 1000x3x512x640x4 B = 3.66 GiB tek tensör). Parça başına en fazla `batch` görüntü veriyoruz."""
    preds, speeds, n = {}, [], 0
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        results = model.predict(source=[str(img_path(root, mod, r)) for r in chunk], imgsz=imgsz, conf=0.05,
                                device=device, verbose=False)
        for row, r in zip(chunk, results):
            bx = r.boxes
            preds[row["file"]] = list(zip(bx.conf.tolist(), [tuple(x) for x in bx.xywhn.tolist()])) if len(bx) else []
            if n >= 10:  # ısınma karelerini sayma
                speeds.append(sum(r.speed.values()))
            n += 1
        if (i // batch) % 100 == 0:
            print(f"\r  tahmin {n}/{len(rows)}", end="", flush=True)
    print(f"\r  tahmin {n}/{len(rows)}")
    return preds, (float(np.mean(speeds)) if speeds else None)


def val_subset(model, name, rows, root, mod, imgsz, batch, device, tmp, conf=0.001):
    lst, yml = tmp / f"{safe_name(name)}.txt", tmp / f"{safe_name(name)}.yaml"
    lst.write_text("\n".join(str(img_path(root, mod, r).resolve()) for r in rows))
    yml.write_text(f"path: {(Path(root) / mod).resolve()}\ntrain: {lst}\nval: {lst}\nnames:\n  0: uav\n")
    m = model.val(data=str(yml), imgsz=imgsz, batch=batch, device=device, conf=conf,
                  plots=False, verbose=False, save_json=False)
    return {"map50": float(m.box.map50), "map50_95": float(m.box.map), "p": float(m.box.mp), "r": float(m.box.mr)}


# ───────────────────────── rapor ─────────────────────────
def fmt(v, pct=True):
    return "—" if v is None else (f"{100 * v:.1f}" if pct else f"{v:.2f}")


def render(report):
    thrs = report["conf_thresholds"]
    head = ["altküme", "img", "seq", "neg", "mAP50", "mAP50-95"] + [f"R@{t}" for t in thrs] + [f"FA@{t}" for t in thrs]
    lines = [" | ".join(head), "|".join("---" for _ in head)]
    for name, s in report["subsets"].items():
        row = [name, str(s["n_img"]), str(s["n_seq"]), str(s["n_neg"]), fmt(s.get("map50")), fmt(s.get("map50_95"))]
        row += [fmt(s["op"][str(t)]["recall"]) for t in thrs] + [fmt(s["op"][str(t)]["false_alarm_frame_rate"]) for t in thrs]
        lines.append(" | ".join(row))
    return "\n".join(lines)


def main(a):
    from ultralytics import YOLO
    import ultralytics
    rows = load_rows(a.root, a.mod, a.split)
    if a.limit:
        rows = sorted(rows, key=lambda r: r["file"])[::max(1, len(rows) // a.limit)][:a.limit]
    if not rows:
        sys.exit("Manifestte bu bölme için satır yok.")
    model = YOLO(a.weights)
    print(f"{len(rows)} kare, ultralytics {ultralytics.__version__}")
    (preds, ms), bs = with_oom_retry(lambda b: run_predict(model, rows, a.root, a.mod, a.imgsz, a.device, b), a.batch, "tahmin")
    try:
        import torch; torch.cuda.empty_cache()
    except Exception:
        pass
    frames = {f["file"]: f for f in collect_frames(rows, a.root, a.mod, preds)}
    sizes = {r["file"]: box_px_size(frames[r["file"]]["gt"], a.mod, a.imgsz) for r in rows if frames[r["file"]]["gt"]}
    subsets, edges = build_subsets(rows, sizes, a.min_images)
    tmp = Path(tempfile.mkdtemp(prefix="evalsub_"))
    report = {"label": a.label, "weights": a.weights, "mod": a.mod, "split": a.split, "imgsz": a.imgsz,
              "conf_thresholds": a.conf, "val_conf": a.val_conf, "size_edges_px": edges, "ms_per_frame": ms, "subsets": {}}
    for name, rs in subsets.items():
        fr = [frames[r["file"]] for r in rs]
        s = {"n_img": len(rs), "n_seq": len({r["seq"] for r in rs}), "n_neg": sum(f["gt"] is None for f in fr),
             "op": {str(t): operating_point(fr, t) for t in a.conf}}
        if not a.skip_subset_map or name == "ALL":
            try:
                r_, bs = with_oom_retry(lambda b: val_subset(model, name, rs, a.root, a.mod, a.imgsz, b, a.device, tmp, a.val_conf), bs, f"mAP[{name}]")
                s.update(r_)
            except Exception as e:  # tek altküme hatası raporu durdurmasın
                print(f"  ! {name}: mAP hesaplanamadı ({e})")
        report["subsets"][name] = s
        print(f"  {name}: tamam", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.label}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    md = render(report)
    (out / f"{a.label}.md").write_text(md)
    print("\n" + md)
    report["batch_used"] = bs
    print(f"\nhız: {fmt(ms, False)} ms/kare (ön işleme+çıkarım+son işleme) | hedef boyutu üçlü sınırları (px, {a.imgsz} girişte): {edges}")
    print("FA = hedefsiz karelerin kaçında ≥1 tespit var (%); R = hedefli karelerde IoU≥0.5 ile yakalama (%).")
    print("neg = o altkümedeki hedefsiz kare sayısı: FA sütunu neg küçükken (≈<100) güvenilmezdir; 0.0 değeri 'sorun yok' demek değildir.")
    print(f"rapor: {out}/{a.label}.json, .md")


# ───────────────────────── kendi kendine test ─────────────────────────
def selftest():
    assert abs(iou((.5, .5, .2, .2), (.5, .5, .2, .2)) - 1) < 1e-9
    assert iou((.2, .2, .1, .1), (.8, .8, .1, .1)) == 0
    g = (.5, .5, .1, .1)
    assert match_frame(None, [(.9, g), (.3, g)], .25) == (0, 2, 0)
    assert match_frame(g, [(.9, g)], .25) == (1, 0, 0)
    assert match_frame(g, [(.9, (.1, .1, .1, .1))], .25) == (0, 1, 1)
    assert match_frame(g, [], .25) == (0, 0, 1)
    assert match_frame(g, [(.9, g), (.8, g)], .25) == (1, 1, 0)         # çift tespit = 1 FP
    assert match_frame(g, [(.2, g)], .25) == (0, 0, 1)                   # eşik altı
    fr = [{"gt": g, "dets": [(.9, g)]}, {"gt": g, "dets": []}, {"gt": None, "dets": [(.6, g)]}, {"gt": None, "dets": []}]
    op = operating_point(fr, .25)
    assert (op["tp"], op["fp"], op["fn"], op["n_neg"]) == (1, 1, 1, 2)
    assert op["false_alarm_frame_rate"] == .5 and op["recall"] == .5 and op["precision"] == .5
    # boyut: IR'de 640 giriş = orijinal çözünürlük; 1920x1080'de 3'te bire iner
    assert abs(box_px_size((0, 0, 64 / 640, 51.2 / 512), "infrared", 640) - math.sqrt(64 * 51.2)) < 1e-6
    assert abs(box_px_size((0, 0, 0.1, 0.1), "visible", 640) - 0.1 * math.sqrt(1920 * 1080) / 3) < 1e-6
    # altkümeler
    rows = [{"file": f"test/a{i}.jpg", "seq": f"s{i // 5}", "tags": (["LI"] if i % 2 else []) + (["TC"] if i % 3 == 0 else [])}
            for i in range(60)]
    sizes = {r["file"]: float(10 + i) for i, r in enumerate(rows) if i % 10 != 0}
    subs, edges = build_subsets(rows, sizes, 5)
    assert "ALL" in subs and "attr:LI" in subs and "attr:TC" in subs and "attr:NO_TAG" in subs
    sz = [k for k in subs if k.startswith("size:")]
    assert len(sz) == 3 and sum(len(subs[k]) for k in sz) == len(sizes)       # üçlüler hedefli kareleri tam böler
    assert all(r["file"] in sizes for k in sz for r in subs[k])
    subs2, _ = build_subsets(rows, sizes, 1000)
    assert list(subs2) == ["ALL"]                                              # küçük altkümeler atılır
    # etiket okuma + toplama
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "infrared/labels/test").mkdir(parents=True)
        (Path(d) / "infrared/labels/test/x.txt").write_text("0 0.5 0.5 0.1 0.2\n")
        (Path(d) / "infrared/labels/test/y.txt").write_text("")
        rr = [{"file": "test/x.jpg"}, {"file": "test/y.jpg"}]
        fr = collect_frames(rr, d, "infrared", {"test/x.jpg": [(.9, (.5, .5, .1, .2))]})
        assert fr[0]["gt"] == (.5, .5, .1, .2) and fr[1]["gt"] is None and fr[1]["dets"] == []
        assert operating_point(fr, .25)["recall"] == 1.0
    # run_predict: hiçbir model.predict çağrısı `batch`'ten fazla görüntü almamalı (3.66 GiB hatasının sebebi)
    class _T:
        def __init__(self, v): self.v = v
        def tolist(self): return self.v

    class _Bx:
        def __init__(self, n): self.n, self.conf, self.xywhn = n, _T([0.9] * n), _T([[0.5, 0.5, 0.1, 0.1]] * n)
        def __len__(self): return self.n

    class _R:
        def __init__(self, n): self.boxes, self.speed = _Bx(n), {"pre": 1.0, "inf": 2.0, "post": 0.5}

    class _M:
        def __init__(self): self.max_src, self.calls = 0, 0
        def predict(self, source, **kw):
            self.calls += 1
            self.max_src = max(self.max_src, len(source))
            return [_R(1 if "pos" in x else 0) for x in source]
    fm = _M()
    rows = [{"file": f"test/{'pos' if i % 3 else 'neg'}_{i}.jpg"} for i in range(1000)]
    pr, ms = run_predict(fm, rows, "/r", "infrared", 640, None, 4)
    assert fm.max_src == 4 and fm.calls == 250 and len(pr) == 1000
    assert pr["test/pos_1.jpg"] == [(0.9, (0.5, 0.5, 0.1, 0.1))] and pr["test/neg_0.jpg"] == [] and abs(ms - 3.5) < 1e-9
    pr, _ = run_predict(_M(), rows[:7], "/r", "infrared", 640, None, 4)       # artık parça (4+3)
    assert len(pr) == 7
    rep_ = {"conf_thresholds": [0.25], "subsets": {"ALL": {"n_img": 10, "n_seq": 2, "n_neg": 3,
            "op": {"0.25": {"recall": 0.5, "false_alarm_frame_rate": None}}}}}
    lines = render(rep_).splitlines()
    assert lines[0].split(" | ")[3] == "neg" and lines[2].split(" | ")[3] == "3"
    calls = []

    def flaky(b):
        calls.append(b)
        if b > 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 3.66 GiB")
        return "ok"
    assert with_oom_retry(flaky, 16, "t") == ("ok", 2) and calls == [16, 8, 4, 2]
    try:
        with_oom_retry(lambda b: (_ for _ in ()).throw(RuntimeError("başka bir hata")), 4, "t")
        raise AssertionError("OOM dışı hata yutulmamalı")
    except RuntimeError as e:
        assert "başka" in str(e)
    try:
        with_oom_retry(lambda b: (_ for _ in ()).throw(RuntimeError("out of memory")), 1, "t")
        raise AssertionError("batch=1'de çıkmalı")
    except SystemExit as e:
        assert "--device cpu" in str(e)
    print("selftest: tüm kontroller geçti")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--weights")
    ap.add_argument("--root")
    ap.add_argument("--mod", choices=["infrared", "visible"])
    ap.add_argument("--label")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=4, help="4 GB VRAM için küçük tut; bellek hatasında script kendisi yarıya indirir")
    ap.add_argument("--device", default=None)
    ap.add_argument("--conf", type=float, nargs="+", default=[0.25, 0.5], help="işletme noktası eşikleri")
    ap.add_argument("--val-conf", type=float, default=0.001, help="mAP için güven tabanı; bellek sorununda 0.01 dene (mAP hafif değişebilir)")
    ap.add_argument("--min-images", type=int, default=100, help="bundan küçük altkümeler raporlanmaz")
    ap.add_argument("--skip-subset-map", action="store_true", help="altküme mAP'lerini atla (hızlı); işletme noktaları yine hesaplanır")
    ap.add_argument("--limit", type=int, help="hızlı deneme için kare sayısı")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    else:
        for k in ("weights", "root", "mod", "label"):
            if not getattr(args, k):
                sys.exit(f"--{k} gerekli")
        main(args)
