"""Zor klibin (tracker çıktısı) izlerini ELLE etiketlemek için numaralı sayfalar ve kırpmalar üretir. Etiketler YALNIZ nihai değerlendirme içindir, eğitime asla girmez.
  python iz_etiketle.py --run runs/<koşu> --dataset-root "<drone detect yolu>" --klip 20190925_124000_1_5 --sensor visible
Girdi : <run>/events.db (tracks, track_points) + <dataset-root>/{test,val,train}/<klip>/<sensor>.mp4
Çıktı : <run>/iz_etiket/sayfa/iz_<track_id>.jpg   üstte iz boyunca eşit aralıklı kırpmalar (modelin göreceği kadraj), altta ortadaki kare + kutu
        <run>/iz_etiket/kirpma/<track_id>/*.jpg    (iz_degerlendir.py bu kırpmaları kullanır)
        <run>/iz_etiket/etiketler.csv              doldurulacak şablon: track_id,etiket,not
Sayfalarda modelin tahmini ve gerçek referans (GT/eval.db) YOK; kör etiketleme için. Sayfada yalnız izleyicinin kendi sayıları (kare, süre, hız) görünür.
Etiket değerleri: dron | kus | diger | belirsiz
  dron   : görüntüde gerçekten dron var (etiketsiz/ikinci dron dahil)    kus : gerçek kuş
  diger  : bina, direk, yazı, sis, ışık, böcek, statik nesne vb. (dron ya da kuş değil)    belirsiz: emin değilsin (değerlendirmeden çıkarılır, sayısı raporlanır)"""
import argparse, csv, sqlite3, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from siniflandirici import kirp, halka_gri, kontrast

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", required=True); ap.add_argument("--dataset-root", required=True); ap.add_argument("--klip", default="20190925_124000_1_5"); ap.add_argument("--sensor", default="visible")
ap.add_argument("--n", type=int, default=12, help="iz başına en çok kaç kırpma"); ap.add_argument("--cell", type=int, default=128)
a = ap.parse_args(); run = Path(a.run); out = run / "iz_etiket"; (out / "sayfa").mkdir(parents=True, exist_ok=True)
con = sqlite3.connect(str(run / "events.db")); con.row_factory = sqlite3.Row
clip = con.execute("select * from clips where clip=? and sensor=?", (a.klip, a.sensor)).fetchone()
if clip is None: raise SystemExit(f"events.db'de ({a.klip}, {a.sensor}) klibi yok. Mevcut: {[tuple(r) for r in con.execute('select sensor, clip from clips')]}")
W, H = clip["width"], clip["height"]
vp = next((Path(a.dataset_root) / s / a.klip / f"{a.sensor}{e}" for s in ("test", "val", "train") for e in (".mp4", ".avi") if (Path(a.dataset_root) / s / a.klip / f"{a.sensor}{e}").exists()), None)
if vp is None: raise SystemExit(f"video yok: {a.dataset_root}/{{test,val,train}}/{a.klip}/{a.sensor}.mp4")
cap = cv2.VideoCapture(str(vp)); vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); W, H = vw or W, vh or H
def read(i):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = cap.read(); return f if ok else None
tracks = con.execute("select * from tracks where clip=? and sensor=? order by track_id", (a.klip, a.sensor)).fetchall()
print(f"{a.klip} / {a.sensor}: {len(tracks)} iz · video {vp} ({W}x{H})")
C = a.cell; rows_out, summ = [], []
for t in tracks:
    pts = con.execute("select * from track_points where track_id=? and sensor=? order by frame", (t["track_id"], a.sensor)).fetchall()
    if not pts: continue
    sel = [pts[i] for i in np.unique(np.linspace(0, len(pts) - 1, min(a.n, len(pts))).round().astype(int))]
    kd = out / "kirpma" / str(t["track_id"]); kd.mkdir(parents=True, exist_ok=True); crops, mid_frame = [], None
    for q in sel:
        f = read(q["frame"])
        if f is None: continue
        c = kirp(f, q["cx"], q["cy"], q["w"], q["h"]); crops.append(c); cv2.imwrite(str(kd / f"{q['frame']:05d}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if q is sel[len(sel) // 2]: mid_frame = (f, q)
    if not crops: continue
    cols = 8; rws = (len(crops) + cols - 1) // cols; top = np.zeros((C * rws, C * cols, 3), np.uint8)
    for k, c in enumerate(crops): r, cc = divmod(k, cols); top[r * C:(r + 1) * C, cc * C:(cc + 1) * C] = cv2.resize(c, (C, C), interpolation=cv2.INTER_CUBIC); cv2.rectangle(top, (cc * C, r * C), ((cc + 1) * C - 1, (r + 1) * C - 1), (40, 40, 40), 1)
    f, q = mid_frame if mid_frame else (None, None); Wd = C * cols
    if f is not None:
        full = f.copy(); x, y, w, h = (q["cx"] - q["w"] / 2) * W, (q["cy"] - q["h"] / 2) * H, q["w"] * W, q["h"] * H; cv2.rectangle(full, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 255), max(2, W // 400))
        full = cv2.resize(full, (Wd // 2, int(H * (Wd // 2) / W)), interpolation=cv2.INTER_AREA)
        s = int(max(w, h) * 5 + 40); x0, y0 = int(np.clip(x + w / 2 - s / 2, 0, max(0, W - s))), int(np.clip(y + h / 2 - s / 2, 0, max(0, H - s))); zoom = cv2.resize(f[y0:y0 + s, x0:x0 + s], (Wd // 2, Wd // 2), interpolation=cv2.INTER_CUBIC)
        bot = np.zeros((max(full.shape[0], zoom.shape[0]), Wd, 3), np.uint8); bot[:full.shape[0], :Wd // 2] = full; bot[:zoom.shape[0], Wd // 2:] = zoom
    else: bot = np.zeros((10, Wd, 3), np.uint8)
    hdr = np.zeros((44, Wd, 3), np.uint8); rg_, kn = float(np.median([halka_gri(c) for c in crops])), float(np.median([kontrast(c) for c in crops]))
    cv2.putText(hdr, f"IZ {t['track_id']}   kare {t['first_frame']}-{t['last_frame']}   n_det {t['n_det']}   sure {t['duration_s']:.1f}s   hiz {t['speed_mean']:.3f}   boyut {t['start_size']:.3f}->{t['end_size']:.3f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hdr, f"yon {t['direction']}   giris {t['entry_sector']}  cikis {t['exit_sector']}   parlaklik {rg_:.0f}   kontrast {kn:.0f}   (alt: orta kare + kutu, sag: yakin gorunum)", (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "sayfa" / f"iz_{t['track_id']}.jpg"), np.vstack([hdr, top, bot]), [cv2.IMWRITE_JPEG_QUALITY, 90]); rows_out.append(t["track_id"]); summ.append((t["track_id"], t["n_det"], t["first_frame"], t["last_frame"]))
tpl = out / "etiketler.csv"
if tpl.exists(): print("UYARI: etiketler.csv zaten var, ÜZERİNE YAZILMADI (etiketlerini korumak için).")
else:
    with open(tpl, "w", newline="", encoding="utf-8") as fh: w_ = csv.writer(fh); w_.writerow(["track_id", "etiket", "not"]); [w_.writerow([i, "", ""]) for i in rows_out]
print(f"{len(rows_out)} iz sayfası: {out / 'sayfa'}\nşablon: {tpl}  (etiket: dron | kus | diger | belirsiz)")
