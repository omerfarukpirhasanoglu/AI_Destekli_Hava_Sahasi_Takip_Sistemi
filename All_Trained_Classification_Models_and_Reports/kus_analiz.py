"""Kuş veri seti analizi ve süzme. Kullanım (proje ana dizininden):
  python kus_analiz.py birddata --out envanter_kus [--ring-max 25 --min-px 12 --max-px 320 --max-boxes 1]
Girdi: birddata/images_birds/*.png ve birddata/labels_birds/*.txt (YOLO: sınıf cx cy w h, normalize; kutular 640x640 dolgulu resme göre).
Çıktı: kus_ozellikler.csv (kutu başına), kus_ozet.json, kus_secilen.txt (süzmeyi geçen resimler), kontak_*.jpg (gözle kontrol için örnek ızgaraları).
Resimleri DEĞİŞTİRMEZ. Eşikleri kontak sayfalarına bakarak ayarla; --ring-max: kutunun çevresindeki halkada parlaklık std'si (düz gökyüzü = düşük)."""
import argparse, csv, json, random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--out", default="envanter_kus")
ap.add_argument("--ring-max", type=float, default=25.0); ap.add_argument("--min-px", type=float, default=12); ap.add_argument("--max-px", type=float, default=320)
ap.add_argument("--max-boxes", type=int, default=1); ap.add_argument("--limit", type=int, default=0, help="yalnız ilk N resim (deneme)")
a = ap.parse_args(); root = Path(a.root); out = Path(a.out); out.mkdir(exist_ok=True)
imgs = sorted((root / "images_birds").glob("*.png"))[: a.limit or None]
random.seed(0); rows, per_img = [], {}

def content_box(g):
    """Siyah dolgu çubuklarını (kenardan başlayan, tamamen siyah satır/sütunlar) at; içerik dikdörtgenini döndür."""
    dark_r, dark_c = (g.max(1) < 12), (g.max(0) < 12)
    y0 = 0
    while y0 < len(dark_r) - 1 and dark_r[y0]: y0 += 1
    y1 = len(dark_r)
    while y1 > y0 + 1 and dark_r[y1 - 1]: y1 -= 1
    x0 = 0
    while x0 < len(dark_c) - 1 and dark_c[x0]: x0 += 1
    x1 = len(dark_c)
    while x1 > x0 + 1 and dark_c[x1 - 1]: x1 -= 1
    return x0, y0, x1, y1

for ip in imgs:
    lab = root / "labels_birds" / (ip.stem + ".txt")
    boxes = [tuple(map(float, l.split()[1:5])) for l in lab.read_text().splitlines() if len(l.split()) >= 5] if lab.exists() else []
    im = Image.open(ip).convert("RGB"); W, H = im.size
    g = np.asarray(im.convert("L"), dtype=np.float32); cx0, cy0, cx1, cy1 = content_box(g)
    per_img[ip.name] = {"n": len(boxes), "pad_top": cy0, "pad_bottom": H - cy1, "pad_left": cx0, "pad_right": W - cx1}
    for i, (cx, cy, w, h) in enumerate(boxes):
        x0, y0, x1, y1 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
        mx, my = 0.25 * (x1 - x0) + 6, 0.25 * (y1 - y0) + 6
        X0, Y0, X1, Y1 = int(max(cx0, x0 - mx)), int(max(cy0, y0 - my)), int(min(cx1, x1 + mx)), int(min(cy1, y1 + my))
        sub = g[Y0:Y1, X0:X1].copy()
        if sub.size == 0: ring = float("nan")
        else:
            m = np.ones_like(sub, bool); m[int(max(0, y0 - Y0)):int(max(0, y1 - Y0)), int(max(0, x0 - X0)):int(max(0, x1 - X0))] = False
            ring = float(sub[m].std()) if m.sum() > 20 else float("nan")
        in_pad = (y0 < cy0 - 0.02 * H) or (y1 > cy1 + 0.02 * H) or (x0 < cx0 - 0.02 * W) or (x1 > cx1 + 0.02 * W)
        rows.append({"img": ip.name, "i": i, "n_boxes": len(boxes), "w_px": round((x1 - x0), 1), "h_px": round((y1 - y0), 1), "max_side": round(max(x1 - x0, y1 - y0), 1),
                     "cx": round(cx, 4), "cy": round(cy, 4), "ring_std": round(ring, 1), "in_pad": int(in_pad), "gray": int(im.getextrema() and np.abs(np.asarray(im.resize((16, 16)), dtype=np.int16)[..., 0] - np.asarray(im.resize((16, 16)), dtype=np.int16)[..., 2]).mean() < 3)})
with open(out / "kus_ozellikler.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["img"]); wr.writeheader(); wr.writerows(rows)
q = lambda v, p: float(np.nanpercentile(v, p)) if len(v) else None
ms = [r["max_side"] for r in rows]; rg = [r["ring_std"] for r in rows]
nb = np.bincount([min(v["n"], 5) for v in per_img.values()], minlength=6)
sel = []
for img, v in per_img.items():
    rs = [r for r in rows if r["img"] == img]
    if len(rs) == 0 or len(rs) > a.max_boxes: continue
    if all(a.min_px <= r["max_side"] <= a.max_px and r["ring_std"] <= a.ring_max and not r["in_pad"] for r in rs): sel.append(img)
(out / "kus_secilen.txt").write_text("\n".join(sel), encoding="utf-8")
S = {"resim": len(per_img), "kutu": len(rows), "kutu_sayisi_dagilimi_0_1_2_3_4_5plus": nb.tolist(), "max_kenar_px_p10_p25_p50_p75_p90": [q(ms, p) for p in (10, 25, 50, 75, 90)],
     "kutu_max_kenar_<=40px_oran": float(np.mean([m <= 40 for m in ms])) if ms else None, "kutu_max_kenar_>=300px_oran": float(np.mean([m >= 300 for m in ms])) if ms else None,
     "ring_std_p10_p25_p50_p75_p90": [q(rg, p) for p in (10, 25, 50, 75, 90)], "ring_std_<=ring_max_oran": float(np.mean([r <= a.ring_max for r in rg])) if rg else None,
     "dolguya_tasan_kutu_orani": float(np.mean([r["in_pad"] for r in rows])) if rows else None, "gri_resim_orani": float(np.mean([r["gray"] for r in rows])) if rows else None,
     "dolgu_ust_alt_medyan_px": [float(np.median([v["pad_top"] for v in per_img.values()])), float(np.median([v["pad_bottom"] for v in per_img.values()]))],
     "secilen_resim": len(sel), "esikler": {"ring_max": a.ring_max, "min_px": a.min_px, "max_px": a.max_px, "max_boxes": a.max_boxes}}
(out / "kus_ozet.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(S, ensure_ascii=False, indent=1))

def sheet(name, rs, n=48):
    rs = random.sample(rs, min(n, len(rs))); 
    if not rs: return
    S_ = 128; G = Image.new("RGB", (S_ * 8, S_ * ((len(rs) + 7) // 8)))
    for k, r in enumerate(rs):
        im = Image.open(root / "images_birds" / r["img"]).convert("RGB"); W, H = im.size
        lb = [tuple(map(float, l.split()[1:5])) for l in (root / "labels_birds" / (Path(r["img"]).stem + ".txt")).read_text().splitlines() if l.strip()][r["i"]]
        cx, cy, w, h = lb; s = max(w * W, h * H) * 1.8 + 24; box = (int(cx * W - s / 2), int(cy * H - s / 2), int(cx * W + s / 2), int(cy * H + s / 2))
        c = im.crop(box).resize((S_, S_)); d = ImageDraw.Draw(c); k_ = S_ / s
        d.rectangle([(cx * W - w * W / 2 - box[0]) * k_, (cy * H - h * H / 2 - box[1]) * k_, (cx * W + w * W / 2 - box[0]) * k_, (cy * H + h * H / 2 - box[1]) * k_], outline=(255, 0, 0)); d.text((2, 2), f"{r['max_side']:.0f}px r{r['ring_std']:.0f}", fill=(255, 255, 0))
        G.paste(c, ((k % 8) * S_, (k // 8) * S_))
    G.save(out / f"kontak_{name}.jpg"); print("yazıldı:", out / f"kontak_{name}.jpg")
sheet("kucuk_en_kucuk_%5", [r for r in rows if ms and r["max_side"] <= q(ms, 5)])
sheet("ring_dusuk_ucus_adayi", [r for r in rows if r["ring_std"] <= a.ring_max and not r["in_pad"]])
sheet("ring_yuksek_dal_yer_adayi", [r for r in rows if r["ring_std"] > a.ring_max])
sheet("cok_kutulu", [r for r in rows if r["n_boxes"] >= 2])
sheet("dolguya_tasan", [r for r in rows if r["in_pad"]])
print(f"süzmeyi geçen resim: {len(sel)} / {len(per_img)} -> {out/'kus_secilen.txt'}")
