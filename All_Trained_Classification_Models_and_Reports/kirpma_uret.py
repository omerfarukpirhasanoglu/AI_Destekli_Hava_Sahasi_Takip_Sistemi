"""Dron / kuş / diğer sınıflandırıcı için kırpma veri seti üretir (YALNIZ görünür sensör). Çıktı: ImageFolder (Ultralytics `yolo classify` ve torchvision uyumlu).
  python kirpma_uret.py --anti "drone detect" --kus birddata --kus-liste envanter_kus/kus_secilen.txt --out siniflandirma_veri
Tasarım (v2; v1'de seamlessClone dikdörtgen hale ve kuş-dron keskinlik farkı bıraktı):
  * İki sınıf (dron, kuş) AYNI işlem hattından geçer: nesne maskesi -> hedef boyuta küçült -> bulanıklık/gürültü/JPEG -> Anti-UAV arka planına
    'renk farkı' birleştirme:  sonuç = arka_plan + alfa * (nesne - nesnenin_kendi_gökyüzü_rengi).  Kaynağın gökyüzü rengi/halesi taşınmaz.
  * Kuş keskinliği dron keskinliği dağılımına eşlenir (büyük kuş resimleri küçültülünce dronlardan daha keskin kalıyordu; kısayol olurdu).
  * Kadraj, etiket kutusuna değil maskenin sıkı kutusuna göre alınır (kuş etiket kutuları gevşek). Doğal dron kırpmaları GT kutusuna göre.
  * Hedef boyut, o bölümün gerçek dron kutu boyutu dağılımından örneklenir.
  * Bölümler kaynağa göre ayrılır: dron ve arka plan YALNIZ kendi bölümünün Anti-UAV sekanslarından; kuş resimleri ad özetiyle %80/10/10.
  * doğal (yapıştırılmamış) gerçek dron kırpmaları <out>/dogal/<bölüm>/dron: EĞİTİME GİRMEZ, kısayol testi içindir.
  * 'diger': dron içermeyen karelerden arka plan yamaları + (isteğe bağlı) --zor-negatif <dizin>/{train,val,test}/*.jpg (hattın gerçek yanlış izleri).
Çıktı: <out>/{train,val,test}/{dron,kus,diger}/*.jpg, <out>/dogal/..., manifest.csv, uretim_ozet.json, kontak_*.jpg"""
import argparse, collections, csv, hashlib, json, random
from pathlib import Path
import cv2, numpy as np
from kirpma_ortak import FN, feats, crop_sharp

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--anti", required=True); ap.add_argument("--kus", required=True); ap.add_argument("--kus-liste", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--size", type=int, default=96, help="çıktı kenarı (px)"); ap.add_argument("--per-seq", type=int, default=8, help="sekans başına dron nesne kırpması")
ap.add_argument("--bg-per-seq", type=int, default=3, help="sekans başına arka plan karesi"); ap.add_argument("--n-train", type=int, default=3000, help="sınıf başına (dron/kus/diger)")
ap.add_argument("--n-val", type=int, default=500); ap.add_argument("--n-test", type=int, default=500); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-seq", type=int, default=0, help="bölüm başına en fazla sekans (deneme)")
ap.add_argument("--no-sharp-match", action="store_true", help="keskinlik eşlemesini kapat (karşılaştırma için)")
ap.add_argument("--gri", action="store_true", help="tüm çıktıları gri tona çevir (3 kanal): renk/doygunluk kısayolunu keser, IR ile de uyumlu")
ap.add_argument("--gece", choices=["at", "dahil"], default="at", help="at: karanlık (gece) kareler/dronlar veri setine girmez; dahil: gece dronları gece arka planlarına yapıştırılır")
ap.add_argument("--gece-esik", type=float, default=40, help="gri medyanı bunun altındaysa gece say (0-255)")
ap.add_argument("--bg-mix", type=float, default=0.5, help="arka plan karelerinin bu oranı DRON İÇEREN karelerden (dronun uzağına yapıştırılır): doğal kırpmaların çevresine benzer arka plan; 0 = yalnız dron içermeyen kareler")
ap.add_argument("--doku-yama", type=float, default=0.3, help="diger düz arka plan yamalarının bu oranı yüksek dokulu (bina/direk kenarı benzeri) pencerelerden seçilir")
ap.add_argument("--no-unsharp", action="store_true", help="çok bulanık kalan örnekleri netleştirmeyi kapat")
ap.add_argument("--zor-negatif", default=None, help="<dizin>/{train,val,test}/*.jpg: hattın yanlış iz kırpmaları -> diger")
a = ap.parse_args(); R = random.Random(a.seed); np.random.seed(a.seed); out = Path(a.out); S = a.size
N = {"train": a.n_train, "val": a.n_val, "test": a.n_test}
manifest, counts, rejects = [], collections.Counter(), collections.Counter()

def save(img, split, cls, kind, src, folder=None):
    d = (out / folder / split / cls) if folder else (out / split / cls)
    d.mkdir(parents=True, exist_ok=True); name = f"{kind}_{counts[(folder, split, cls)]:06d}.jpg"; counts[(folder, split, cls)] += 1
    if a.gri: img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(d / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92]); manifest.append({"yol": str((d / name).relative_to(out)), "sinif": cls, "bolum": split, "tur": kind, "kaynak": src})

def read_frame(cap, i):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read(); return f if ok else None

def ctx_crop(img, x, y, w, h, k=1.6):
    s = max(w, h) * k + 8; cx, cy = x + w / 2, y + h / 2; H, W = img.shape[:2]
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2)); x1, y1 = int(x0 + s), int(y0 + s)
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad: img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT); x0 += pad; y0 += pad; x1 += pad; y1 += pad
    return cv2.resize(img[y0:y1, x0:x1], (S, S), interpolation=cv2.INTER_AREA)

# ---------------- maske / keskinlik ----------------
def lab(img): return cv2.cvtColor(np.clip(img, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)

def ring_mask(h, w):
    rw = max(2, int(0.08 * min(h, w))); r = np.zeros((h, w), bool); r[:rw, :] = r[-rw:, :] = True; r[:, :rw] = r[:, -rw:] = True; return r

def soft_alpha(obj):
    """Kırpmanın dış halkasını 'gökyüzü' sayıp ondan farkla yumuşak alfa üretir. Döner (alfa, gökyüzü_rengi_BGR) ya da None."""
    h, w = obj.shape[:2]
    if min(h, w) < 12: return None
    ring = ring_mask(h, w); L = lab(obj); d = np.linalg.norm(L - np.median(L[ring], axis=0), axis=2)
    bgc = np.median(obj[ring].astype(np.float32), axis=0)
    lo = max(2.5, 1.6 * float(np.percentile(d[ring], 95)))
    cen = np.zeros((h, w), bool); cen[int(.15 * h):int(.85 * h), int(.15 * w):int(.85 * w)] = True
    peak = float(np.percentile(d[cen], 98))
    if peak < lo * 1.5: return None                                   # nesne gürültüden ayırt edilemiyor
    hi = max(lo * 1.8, 0.35 * peak); t = np.clip((d - lo) / (hi - lo), 0, 1); al = t * t * (3 - 2 * t)
    b = cv2.morphologyEx((d > (lo + hi) / 2).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8); ids = [i for i in np.unique(lb[cen]) if i > 0]
    if not ids: return None
    mx = max(st[i, cv2.CC_STAT_AREA] for i in ids); keep = [i for i in ids if st[i, cv2.CC_STAT_AREA] >= 0.2 * mx]   # ince HUD çizgilerini ele
    k = max(3, (int(0.04 * max(h, w)) // 2) * 2 + 1)
    reg = cv2.dilate(np.isin(lb, keep).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32); al = al * reg
    if al.mean() < 0.01 or al[ring].mean() > 0.1: return None        # nesne yok / kenara taşıyor
    return al.astype(np.float32), bgc

def prep(obj):
    """Kaynak çözünürlükte maske çıkar, maskenin sıkı kutusu + %25 pay ile kırp. (obj, alfa, gökyüzü_rengi, (bx,by,bw,bh))"""
    r = soft_alpha(obj)
    if r is None: return None
    al, bgc = r; ys, xs = np.where(al > 0.3)
    if len(xs) < 12: return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1; m = int(0.25 * max(x1 - x0, y1 - y0)) + 2; h, w = al.shape
    X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)
    return obj[Y0:Y1, X0:X1].copy(), al[Y0:Y1, X0:X1].copy(), bgc, (x0 - X0, y0 - Y0, x1 - x0, y1 - y0)

# ---------------- işlem hattı ----------------
def render(pre, bg, target, sg, seed, avoid=None):
    """Aynı işlem hattı: dron ve kuş için ortak, `seed` ile tekrarlanabilir (aynı örnek farklı `sg` ile yeniden üretilebilsin). Dönen: S x S bağlamlı yama ya da None."""
    rr = random.Random(seed); npr = np.random.RandomState(seed % (2 ** 31))
    obj, al, _, (bx, by, bw, bh) = pre; h, w = obj.shape[:2]; r = target / max(bw, bh); nw, nh = max(6, int(round(w * r))), max(6, int(round(h * r)))
    if r < 1: obj = cv2.GaussianBlur(obj, (0, 0), sigmaX=0.45 / r)                     # küçültmede anti-alias
    o = cv2.resize(obj, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC).astype(np.float32)
    al = cv2.resize(al, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    ys0, xs0 = np.where(al > 0.3)
    if len(xs0) < 8: return None
    k_px = (1.6 * (max(xs0.max() - xs0.min(), ys0.max() - ys0.min()) + 1) + 8) / S                  # 1 nihai kırpma pikseli = k_px nesne pikseli
    if sg > 0.05:                                                                       # ek bulanıklık: sg NİHAİ 96 px kırpma pikseli cinsinden; hem doku hem siluet kenarı (alfa) bulanır
        o = cv2.GaussianBlur(o, (0, 0), sg * k_px); al = cv2.GaussianBlur(al, (0, 0), sg * k_px)
    elif sg < -0.05:                                                                    # netleştirme (unsharp mask): sg = -miktar
        ob = cv2.GaussianBlur(o, (0, 0), 1.0 * k_px); o = o + (-sg) * (o - ob); alb = cv2.GaussianBlur(al, (0, 0), 1.0 * k_px); al = np.clip(al + (-sg) * (al - alb), 0, 1)
    bgn = float(np.std(cv2.Laplacian(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), cv2.CV_32F))) / 12
    o = (o - o.mean()) * rr.uniform(0.7, 1.15) + o.mean() + rr.uniform(-12, 12)
    o += npr.normal(0, max(0.5, bgn) * rr.uniform(0.5, 1.5), o.shape)
    o = np.clip(o, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", o, [cv2.IMWRITE_JPEG_QUALITY, rr.randint(70, 95)]); o = cv2.imdecode(enc, 1).astype(np.float32)
    oh, ow = o.shape[:2]; ys, xs = np.where(al > 0.2)
    if len(xs) < 8: return None
    H, W = bg.shape[:2]; m = int(0.8 * max(oh, ow)) + 8
    if W < 2 * m + ow or H < 2 * m + oh: return None
    for _try in range(25):
        x, y = rr.randint(m, W - m - ow), rr.randint(m, H - m - oh)
        if avoid is None: break
        bxm, bym, bwm, bhm = x + xs.min(), y + ys.min(), xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min(); sc = max(bwm, bhm) * 1.6 + 8; cx_, cy_ = bxm + bwm / 2, bym + bhm / 2
        gx0, gy0, gx1, gy1 = avoid; pad_ = 0.25 * max(gx1 - gx0, gy1 - gy0)
        if cx_ + sc / 2 < gx0 - pad_ or cx_ - sc / 2 > gx1 + pad_ or cy_ + sc / 2 < gy0 - pad_ or cy_ - sc / 2 > gy1 + pad_: break          # bağlam penceresi gerçek dronla örtüşmesin
    else: return None
    rm = ring_mask(oh, ow); sky = np.median(o[rm], axis=0)                              # bozulmuş nesnenin kendi gökyüzü rengi
    res = bg.astype(np.float32); res[y:y + oh, x:x + ow] = np.clip(res[y:y + oh, x:x + ow] + al[..., None] * (o - sky), 0, 255)
    return ctx_crop(res.astype(np.uint8), x + xs.min(), y + ys.min(), xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min())

def gen(pre, bg, t, s_t, avoid=None):
    """Nihai kırpmanın keskinliği (kisayol_testi ile AYNI ölçü) hedef s_t'ye yaklaşana kadar ek bulanıklık ya da netleştirme (kapalı döngü). Hedef doğal dron dağılımından, iki sınıf için de."""
    seed = R.getrandbits(31)
    if s_t is None or a.no_sharp_match: return render(pre, bg, t, R.uniform(0.0, 0.7), seed, avoid)
    s_t = min(s_t, 0.6)                                                                 # ölçü küçük nesnelerde sıçrar; uçları kırp
    p = render(pre, bg, t, 0.0, seed, avoid)
    if p is None: return None
    s0 = crop_sharp(p)
    if s0 < s_t * 0.8 and not a.no_unsharp:                                             # doğaldan bulanık: netleştirme miktarını tara
        best, bd = p, abs(s0 - s_t)
        for amt in (0.5, 1.0, 1.5, 2.0):
            q = render(pre, bg, t, -amt, seed, avoid)
            if q is not None:
                d_ = abs(crop_sharp(q) - s_t)
                if d_ < bd: best, bd = q, d_
        return best
    if s0 <= s_t * 1.05: return p                                                       # zaten uygun
    lo_, hi_, best = 0.0, 6.0, p
    for _ in range(7):
        mid = (lo_ + hi_) / 2; q = render(pre, bg, t, mid, seed, avoid)
        if q is None: hi_ = mid; continue
        best = q
        if crop_sharp(q) > s_t: lo_ = mid
        else: hi_ = mid
    return best

# ---- gece/gündüz ve arka plan saklama (1080p kareler JPEG olarak tutulur; RAM)
def gray_med(img): return float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[::8, ::8]))
def ring_gray(img): h, w = img.shape[:2]; return float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[ring_mask(h, w)]))
def enc_bg(f): return cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
def dec_bg(b): return cv2.imdecode(np.frombuffer(b, np.uint8), 1)
gece = collections.Counter()

# ---- Anti-UAV (görünür): bölüm başına havuz (üretimden sonra bellekten atılır)
root = Path(a.anti)
def build_pool(split):
    objs, bgs, sizes, nat, natsh = [], [], [], 0, []
    seqs = sorted(p.parent for p in (root / split).rglob("visible.json")) if (root / split).is_dir() else []
    for sd in seqs[: a.max_seq or None]:
        vp = next((sd / ("visible" + e) for e in (".mp4", ".avi") if (sd / ("visible" + e)).exists()), None)
        if vp is None: continue
        d = json.loads((sd / "visible.json").read_text()); ex, gt = d["exist"], d["gt_rect"]
        good = [i for i, (e, r) in enumerate(zip(ex, gt)) if e and r and len(r) == 4 and r[2] >= 8 and r[3] >= 8]; empty = [i for i, e in enumerate(ex) if not e]
        sz = [max(gt[i][2], gt[i][3]) for i in good[:: max(1, len(good) // 400)]]; day_n = tot_n = 0
        pick = lambda L, n: [L[int(k * len(L) / n)] for k in range(n)] if len(L) >= n else L
        cap = cv2.VideoCapture(str(vp))
        for i in pick(good, a.per_seq):
            f = read_frame(cap, i)
            if f is None: continue
            x, y, w, h = map(float, gt[i]); nc = ctx_crop(f, x, y, w, h); night = ring_gray(nc) < a.gece_esik; tot_n += 1; day_n += (not night)
            if night:
                gece[(split, "dron_gece")] += 1
                if a.gece == "at": continue
            mg = 0.25; X0, Y0, X1, Y1 = int(max(0, x - mg * w)), int(max(0, y - mg * h)), int(min(f.shape[1], x + w * (1 + mg))), int(min(f.shape[0], y + h * (1 + mg)))
            if X1 - X0 > 8 and Y1 - Y0 > 8:
                pre = prep(f[Y0:Y1, X0:X1].copy())
                if pre is None: rejects[(split, "dron")] += 1
                else: objs.append((pre, sd.name))
            save(nc, split, "dron", "dogal", sd.name, folder="dogal"); nat += 1; v = crop_sharp(nc); natsh += [v] if v > 0 else []
        n_pres = int(round(a.bg_per_seq * a.bg_mix)) if good else 0; n_emp = a.bg_per_seq - n_pres
        if len(empty) < n_emp: n_pres += n_emp - len(empty); n_emp = len(empty)           # dron içermeyen kare yoksa dron içerenden tamamla
        for i, avoid_ in [(j, None) for j in pick(empty, n_emp)] + [(j, (lambda r_: (r_[0], r_[1], r_[0] + r_[2], r_[1] + r_[3]))(gt[j])) for j in pick(good[len(good) // 7:], n_pres)]:
            f = read_frame(cap, i)
            if f is None: continue
            nb = gray_med(f) < a.gece_esik; gece[(split, "bg_gece")] += nb
            if nb and a.gece == "at": continue
            bgs.append((enc_bg(f), sd.name, nb, avoid_))
        cap.release()
        if a.gece != "at" or (tot_n and day_n * 2 >= tot_n): sizes += sz
    P = {"objs": objs, "bgs_day": [b for b in bgs if not b[2]], "bgs_night": [b for b in bgs if b[2]], "sizes": sizes, "natsh": natsh}
    print(f"{split}: sekans {len(seqs)} | dron nesne {len(objs)} (maske reddi {rejects[(split, 'dron')]}) | arka plan gündüz/gece {len(P['bgs_day'])}/{len(P['bgs_night'])} | doğal dron kırpması {nat} | gece: dron {gece[(split, 'dron_gece')]}, arka plan {gece[(split, 'bg_gece')]} ({'atıldı' if a.gece == 'at' else 'dahil'})")
    return P

# ---- kuş resimleri: ad özetiyle bölüm
birds = {"train": [], "val": [], "test": []}
for line in Path(a.kus_liste).read_text().split():
    h = int(hashlib.md5(line.encode()).hexdigest(), 16) % 100; sp = "train" if h < 80 else "val" if h < 90 else "test"
    ip = Path(a.kus) / "images_birds" / line; lp = Path(a.kus) / "labels_birds" / (Path(line).stem + ".txt")
    if not ip.exists() or not lp.exists(): continue
    L = [l.split() for l in lp.read_text().splitlines() if len(l.split()) >= 5]
    if len(L) != 1: continue
    im = cv2.imread(str(ip)); H, W = im.shape[:2]; _, cx, cy, w, h = map(float, L[0][:5]); x0, y0, x1, y1 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
    mg = 0.25; X0, Y0, X1, Y1 = int(max(0, x0 - mg * (x1 - x0))), int(max(0, y0 - mg * (y1 - y0))), int(min(W, x1 + mg * (x1 - x0))), int(min(H, y1 + mg * (y1 - y0)))
    if X1 - X0 > 20 and Y1 - Y0 > 20:
        pre = prep(im[Y0:Y1, X0:X1].copy())
        if pre is None: rejects[(sp, "kus")] += 1
        else: birds[sp].append((pre, line))
print({k: len(v) for k, v in birds.items()}, "kuş nesnesi | maske reddi", {k[0]: v for k, v in rejects.items() if k[1] == "kus"})

# ---- üretim
sharp_report, size_report = {}, {}
for split in ("train", "val", "test"):
    P = build_pool(split); size_report[split] = [float(np.percentile(P["sizes"], q)) for q in (10, 50, 90)] if P["sizes"] else None
    if not P["bgs_day"] or not P["objs"] or not birds[split] or not P["sizes"]: print(f"{split}: eksik havuz, atlandı"); continue
    nsh = P["natsh"] if len(P["natsh"]) >= 20 else None; sharp_report[f"{split}/dogal"] = [round(float(np.percentile(nsh, q)), 4) for q in (10, 50, 90)] if nsh else None
    for cls, pool in (("dron", P["objs"]), ("kus", birds[split])):
        made, tries, ss = 0, 0, []
        while made < N[split] and tries < N[split] * 6:
            tries += 1; obj, src = R.choice(pool); t = max(10, R.choice(P["sizes"]) * R.uniform(0.8, 1.2))
            grp = P["bgs_night"] if (cls == "dron" and float(obj[2].mean()) < a.gece_esik) else P["bgs_day"]       # gece dronu gece arka planına, gündüz olan gündüze
            if not grp: continue
            benc, bsrc, _, avd = R.choice(grp); patch = gen(obj, dec_bg(benc), t, R.choice(nsh) * R.uniform(0.9, 1.1) if nsh else None, avd)
            if patch is None: continue
            save(patch, split, cls, "yap", f"{src}|{bsrc}"); made += 1; ss.append(crop_sharp(patch))
        sharp_report[f"{split}/{cls}"] = [round(float(np.percentile(ss, q)), 4) for q in (10, 50, 90)] if ss else None
    allb = P["bgs_day"] + P["bgs_night"]
    for _ in range(N[split]):                                  # diğer: dron içermeyen arka plan yamaları (aynı boyut dağılımı)
        benc, bsrc, _, avd = R.choice(allb); bg = dec_bg(benc); t = max(10, R.choice(P["sizes"]) * R.uniform(0.8, 1.2)); H, W = bg.shape[:2]; sw = int(t * 1.6 + 8)
        if W <= sw or H <= sw: continue
        cand = []
        for _k in range(8 if R.random() < a.doku_yama else 1):
            for _try in range(20):
                x, y = R.randint(0, W - sw), R.randint(0, H - sw)
                if avd is None or x + sw < avd[0] or x > avd[2] or y + sw < avd[1] or y > avd[3]: break
            else: continue
            cand.append((x, y))
        if not cand: continue
        if len(cand) > 1: x, y = max(cand, key=lambda xy: float(np.abs(cv2.Laplacian(cv2.cvtColor(bg[xy[1]:xy[1] + sw, xy[0]:xy[0] + sw], cv2.COLOR_BGR2GRAY), cv2.CV_32F)).mean()))
        else: x, y = cand[0]
        save(cv2.resize(bg[y:y + sw, x:x + sw], (S, S), interpolation=cv2.INTER_AREA), split, "diger", "arka", bsrc)
    if a.zor_negatif and (Path(a.zor_negatif) / split).is_dir():
        for p in sorted((Path(a.zor_negatif) / split).glob("*.jpg")):
            im = cv2.imread(str(p))
            if im is None: continue
            if ring_gray(im) < a.gece_esik:
                gece[(split, "zor_gece")] += 1
                if a.gece == "at": continue
            save(cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA), split, "diger", "zor", p.name)
    del P

with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["yol", "sinif", "bolum", "tur", "kaynak"]); w.writeheader(); w.writerows(manifest)
summ = {f"{k[0] or 'ana'}/{k[1]}/{k[2]}": v for k, v in counts.items()}
(out / "uretim_ozet.json").write_text(json.dumps({"argumanlar": vars(a), "sayilar": summ, "dron_kutu_px_p10_p50_p90": size_report, "keskinlik_p10_p50_p90": sharp_report,
                                                  "maske_reddi": {f"{k[0]}/{k[1]}": v for k, v in rejects.items()}, "gece": {f"{k[0]}/{k[1]}": v for k, v in gece.items()}}, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(summ, ensure_ascii=False, indent=1)); print("keskinlik, nihai kırpma (p10/p50/p90):", json.dumps(sharp_report)); print("gece:", dict((f"{k[0]}/{k[1]}", v) for k, v in gece.items()))
def sheet(fs, name):
    if fs: G = np.zeros((S * ((len(fs) + 7) // 8), S * 8, 3), np.uint8); [G.__setitem__((slice((k // 8) * S, (k // 8 + 1) * S), slice((k % 8) * S, (k % 8 + 1) * S)), cv2.imread(str(p))) for k, p in enumerate(fs)]; cv2.imwrite(str(out / name), G)
for cls in ("dron", "kus", "diger"):                            # kontak sayfaları: sınıf başına 24 örnek (+ doğal dronlar)
    fs = sorted((out / "train" / cls).glob("*.jpg")); sheet(R.sample(fs, min(24, len(fs))), f"kontak_train_{cls}.jpg")
fs = sorted((out / "dogal").rglob("*.jpg")); sheet(R.sample(fs, min(24, len(fs))), "kontak_dogal_dron.jpg")
print("bitti:", out)
