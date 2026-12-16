#!/usr/bin/env python3
"""Anti-UAV (RGBT) -> YOLO dönüştürücü: oturum bazlı bölme + seyrek kare örnekleme.

  python prepare_yolo.py "/yol/drone detect" --out yolo_data --mod infrared --stride 10
  python prepare_yolo.py "/yol/drone detect" --out yolo_data --mod visible  --stride 10 --max-side 960
  python prepare_yolo.py "/yol/drone detect" --out yolo_data --mod both


BÖLME POLİTİKASI
  test : resmi test seti, DOKUNULMAZ (oturumları train/val ile kesişmez; bunu doğrularız).
  train/val : resmi train+val BİRLEŞTİRİLİR, sonra OTURUM bazında yeniden bölünür
             (gündüz/gece ayrı ayrı örneklenir). Böylece val, train'in kopyası olmaz.
  İki yaml üretilir:
    data_<mod>.yaml        deneyler için: train=images/train, val=images/val
    data_<mod>_final.yaml  son eğitim için: train=train+val; val sadece izleme amaçlı (DEĞERLENDİRME DEĞİL)

Her görüntü için manifest_<mod>.jsonl satırı yazılır (oturum, sekans, kare no, etiketler): etikete göre AP için.
Hedefsiz kareler (exist=0) --neg-stride ile daha sık örneklenir (varsayılan 2).
Yarıda kalırsa aynı komutu tekrar çalıştır: biten sekanslar atlanır.
Ayarları değiştirip yeniden üretmek için ÖNCE çıktı klasörünü sil (aksi halde eski sekanslar atlanır).
"""
import argparse
import json
import random
import sys
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2

MODS = ("infrared", "visible")


def session_of(seq):
    return seq.rsplit("_", 2)[0]          # 20190925_101846_1_3 -> 20190925_101846


def is_night(session):
    return int(session.split("_")[1][:2]) >= 18


def plan(root, val_frac, seed):
    seqs = {s: sorted(p.name for p in (root / s).iterdir() if p.is_dir()) for s in ("train", "val", "test")}
    orig = {n: s for s, v in seqs.items() for n in v}
    tv = seqs["train"] + seqs["val"]
    sess = sorted({session_of(n) for n in tv})
    leak = {session_of(n) for n in seqs["test"]} & set(sess)
    if leak:
        print("UYARI: test oturumları train/val ile kesişiyor:", sorted(leak))
    rng = random.Random(seed)
    val_sess = set()
    for night in (False, True):
        g = [s for s in sess if is_night(s) == night]
        rng.shuffle(g)
        val_sess.update(g[:max(1, round(len(g) * val_frac))] if g else [])
    assign = {n: ("val" if session_of(n) in val_sess else "train") for n in tv}
    assign.update({n: "test" for n in seqs["test"]})
    return assign, orig, sorted(val_sess), sess


def work(t):
    root, out, mod, seq, split, orig_split, stride, max_side, quality, tags, neg_stride = t
    part = out / mod / "manifest_parts" / f"{seq}.jsonl"
    if part.exists():
        return seq, Counter(skipped=1), None
    stats, rows = Counter(), []
    lab = json.load(open(root / orig_split / seq / f"{mod}.json", encoding="utf-8"))
    exist, rects = lab["exist"], lab["gt_rect"]
    cap = cv2.VideoCapture(str(root / orig_split / seq / f"{mod}.mp4"))
    off = zlib.crc32(seq.encode()) % stride        # sekanslar arası kare hizası farklı olsun
    img_dir, lbl_dir = out / mod / "images" / split, out / mod / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    i = 0
    while True:
        # hedefsiz (exist=0) kareler daha sık örneklenir: yanlış alarm ölçümü ve negatif örnek için
        neg = bool(neg_stride) and i < len(exist) and not exist[i] and i % neg_stride == 0
        want = (i % stride) == off or neg
        if want:
            ok, fr = cap.read()
        else:
            ok, fr = cap.grab(), None
        if not ok:
            break
        if want and i < len(exist):
            h, w = fr.shape[:2]
            line, keep = "", True
            if exist[i]:
                r = rects[i] if i < len(rects) else None
                if not r or len(r) != 4:
                    stats["dropped_bad_box"] += 1; keep = False
                else:
                    x, y, bw, bh = [float(v) for v in r]
                    x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
                    if bw < 2 or bh < 2 or (x2 - x1) < 2 or (y2 - y1) < 2:
                        stats["dropped_bad_box"] += 1; keep = False
                    elif (x2 - x1) * (y2 - y1) < 0.5 * bw * bh:
                        stats["dropped_mostly_outside"] += 1; keep = False
                    else:
                        if (x1, y1, x2, y2) != (x, y, x + bw, y + bh):
                            stats["clipped"] += 1
                        line = f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"
            if keep:
                sc = min(1.0, max_side / max(h, w))
                if sc < 1:
                    fr = cv2.resize(fr, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
                name = f"{seq}__{mod}__{i:05d}"
                okj, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, quality])
                (img_dir / f"{name}.jpg").write_bytes(buf.tobytes())
                (lbl_dir / f"{name}.txt").write_text(line)
                stats["pos" if line else "neg"] += 1
                rows.append({"file": f"{split}/{name}.jpg", "split": split, "orig_split": orig_split, "seq": seq,
                             "session": session_of(seq), "mod": mod, "frame": i, "exist": int(bool(line)), "tags": tags})
        i += 1
    cap.release()
    if i != len(exist):
        stats["len_mismatch"] += 1
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    return seq, stats, split


def write_yaml(out, mod):
    base = (out / mod).resolve()
    names = "names:\n  0: uav\n"
    (out / f"data_{mod}.yaml").write_text(
        f"path: {base}\ntrain: images/train\nval: images/val\ntest: images/test\n{names}")
    (out / f"data_{mod}_final.yaml").write_text(
        f"# val burada sadece izleme amaçlıdır (train ile örtüşür) - DEĞERLENDİRME İÇİN KULLANMA, test'i kullan\n"
        f"path: {base}\ntrain: [images/train, images/val]\nval: images/val\ntest: images/test\n{names}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", default="yolo_data")
    ap.add_argument("--mod", choices=["infrared", "visible", "both"], default="infrared")
    ap.add_argument("--stride", type=int, default=10, help="her N. kare (20 fps'te 10 = 0.5 sn)")
    ap.add_argument("--neg-stride", type=int, default=2, help="hedefsiz karelerde her N. kare (0 = normal stride)")
    ap.add_argument("--max-side", type=int, default=960, help="kayıtlı görüntünün uzun kenarı üst sınırı (büyütme yok)")
    ap.add_argument("--val-frac", type=float, default=0.2, help="train+val oturumlarının doğrulamaya ayrılan oranı")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    assign, orig, val_sess, sessions = plan(root, a.val_frac, a.seed)
    tag_of = {}
    for s in ("train", "val", "test"):
        p = root / "label_new" / f"{s}.json"
        if p.exists():
            tag_of.update(json.load(open(p, encoding="utf-8")))
    print(f"oturum: {len(sessions)} (train+val) | doğrulamaya ayrılan {len(val_sess)} oturum: {val_sess}")
    print("sekans: " + str(Counter(assign.values())))
    mods = MODS if a.mod == "both" else (a.mod,)
    for mod in mods:
        tasks = [(root, out, mod, n, assign[n], orig[n], a.stride, a.max_side, a.quality, tag_of.get(n, []), a.neg_stride)
                 for n in sorted(assign)]
        tot, done = Counter(), 0
        with Pool(a.workers) as pool:
            for seq, st, split in pool.imap_unordered(work, tasks):
                done += 1
                if split:
                    for k, v in st.items():
                        tot[f"{split}/{k}"] += v
                tot["skipped"] += st.get("skipped", 0)
                print(f"\r[{mod}] {done}/{len(tasks)}", end="", flush=True)
        print()
        with open(out / f"manifest_{mod}.jsonl", "w", encoding="utf-8") as f:
            for p in sorted((out / mod / "manifest_parts").glob("*.jsonl")):
                t = p.read_text()
                if t.strip():
                    f.write(t.rstrip("\n") + "\n")
        write_yaml(out, mod)
        print(f"[{mod}] özet (bu çalıştırmada):", dict(sorted(tot.items())))
    print("tamam ->", out.resolve())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main()
