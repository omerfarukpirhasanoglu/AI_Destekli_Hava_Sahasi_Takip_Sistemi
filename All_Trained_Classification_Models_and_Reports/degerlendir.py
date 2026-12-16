"""Eğitilmiş sınıflandırıcıyı DOĞAL veride değerlendirir (eğitimde hiç görülmeyen, yapıştırılmamış kırpmalar).
  python degerlendir.py --agirlik egitim_calisma/gri_v1/weights/best.pt --veri sv_tam_gri --zor zor_neg --ad gri_v1 [--gri]
Kümeler (val ve test için ayrı raporlanır; eşiği val'de seç, test'te raporla):
  A  ana        : veri/<bölüm>/{dron,kus,diger} (yapıştırma + arka plan + zor negatif; 'diger' tür kırılımıyla)
  B  doğal GT   : veri/dogal/<bölüm>/dron              (GT kutusu kırpması, gündüz)  -> dron recall
  C  doğal tespit: zor/det_dron/<bölüm>/*.jpg          (DEDEKTÖR kutusu = çalışma zamanı kadrajı, gündüz) -> dron recall
  D  zor negatif: zor/<bölüm>/*.jpg                    (dedektörün gerçek yanlış izleri, gündüz) -> 'dron' diyen oran = süzülemeyen yanlış alarm
  E  gerçek kuş : zor/gercek_kus/<bölüm>/*.jpg          (elle ayıklanan gerçek kuşlar; BÖLÜM BAZLI: train'dekiler eğitimde kullanılabilir, test'tekiler yalnız ölçüm) -> 'kus' oranı
Ek: eşik analizi (C pozitif; D+E negatif), AUC, kalibrasyon (ECE), özet tablo (rapor/ozet_tablo.csv: koşular yan yana).
Sekans bazlı: B/C/D için sekans başına döküm (rapor/<ad>/sekans_ozeti.csv), SEKANS kümeli bootstrap güven aralığı (aynı sekansın kareleri bağımsız değildir;
Wilson aralığı bunu yok sayar) ve kontrast katmanlı dron recall'ı (düşük kontrastta ne olduğunu gösterir).
Gece (karanlık) kırpmalar --gece-esik altında atılır. --gri: eğitim gri veriyle yapıldıysa renkli doğal kırpmaları griye çevirir."""
import argparse, csv, json, re, sys, collections
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kirpma_ortak import ring_gray, feats, FN

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--agirlik", required=True); ap.add_argument("--veri", required=True); ap.add_argument("--zor", default=None); ap.add_argument("--ad", required=True)
ap.add_argument("--hatalar", action="store_true", help="hata sayfaları üret (rapor/<ad>/hatalar/): D'de dron/kuş denenler, C/B'de kaçan dronlar")
ap.add_argument("--tablo-yok", action="store_true", help="ozet_tablo.csv'ye satır ekleme (aynı koşuyu yeniden değerlendirirken)")
ap.add_argument("--gri", action="store_true"); ap.add_argument("--gece-esik", type=float, default=40); ap.add_argument("--out", default="rapor"); ap.add_argument("--imgsz", type=int, default=96)
a = ap.parse_args(); veri = Path(a.veri); zor = Path(a.zor) if a.zor else None; out = Path(a.out) / a.ad; out.mkdir(parents=True, exist_ok=True)
from ultralytics import YOLO
model = YOLO(a.agirlik); NAMES = {v: k for k, v in model.names.items()}; ORDER = ["dron", "kus", "diger"]
for c in ORDER:
    if c not in NAMES: raise SystemExit(f"modelde '{c}' sınıfı yok: {model.names}")
IDX = [NAMES[c] for c in ORDER]

def load(files, night_filter=True, gri=a.gri):
    ims, kept, dropped = [], [], 0
    for p in files:
        im = cv2.imread(str(p))
        if im is None: continue
        if night_filter and ring_gray(im) < a.gece_esik: dropped += 1; continue
        if gri: im = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        ims.append(im); kept.append(p)
    return ims, kept, dropped

def probs(ims):
    P = []
    for i in range(0, len(ims), 256):
        for r in model.predict(ims[i:i + 256], imgsz=a.imgsz, verbose=False): P.append(r.probs.data.cpu().numpy())
    return np.array(P)[:, IDX] if P else np.zeros((0, 3))          # sütunlar: dron, kus, diger

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return ((c - h) / d, (c + h) / d)

def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    s = np.r_[pos, neg]; r = s.argsort().argsort() + 1.0
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1: r[m] = r[m].mean()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

def ece(conf, ok, bins=10):
    if len(conf) == 0: return float("nan"), []
    e, rows = 0.0, []
    for b in range(bins):
        m = (conf >= b / bins) & (conf < (b + 1) / bins + (1e-9 if b == bins - 1 else 0))
        if m.sum(): e += m.mean() * abs(conf[m].mean() - ok[m].mean()); rows.append((b / bins, int(m.sum()), float(conf[m].mean()), float(ok[m].mean())))
    return float(e), rows

tur, kay = {}, {}
if (veri / "manifest.csv").exists():
    for r in csv.DictReader(open(veri / "manifest.csv", encoding="utf-8")): tur[r["yol"].replace("\\", "/")] = r["tur"]; kay[r["yol"].replace("\\", "/")] = r.get("kaynak", "?")
NAME_RE = re.compile(r"^(?:tp|neg)_(.+)_(\d{5})_(\d{4})_c[\d.]+\.jpg$")
def seq_of(k, p):
    if k == "B": return kay.get(str(p.relative_to(veri)).replace("\\", "/"), "?")
    m = NAME_RE.match(p.name); return m.group(1) if m else "?"

def kume_boot(seqs, hit, it=4000, seed=0):
    """Sekans kümeli bootstrap: sekansları yerine koyarak çek; oran = toplam isabet / toplam örnek. Sekans sayısı az ise aralık geniş çıkar (doğru olan budur)."""
    seqs = np.asarray(seqs); hit = np.asarray(hit, float); u = sorted(set(seqs))
    if len(u) < 2: return (float("nan"), float("nan"))
    h = np.array([hit[seqs == q].sum() for q in u]); n = np.array([(seqs == q).sum() for q in u]); rg = np.random.RandomState(seed); b = rg.randint(0, len(u), (it, len(u)))
    r = h[b].sum(1) / n[b].sum(1); return (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)))

CON_EDGES = [0, 10, 20, 40, 80, 256]
R, L, rows_sum = {}, [f"# Değerlendirme: {a.ad}", "", f"ağırlık `{a.agirlik}` · veri `{a.veri}` · zor `{a.zor}` · gri={a.gri} · gece eşiği {a.gece_esik}", ""], {}
for split in ("val", "test"):
    res, S = {}, {}
    # A
    fA, yA = [], []
    for ci, c in enumerate(ORDER):
        for p in sorted((veri / split / c).glob("*.jpg")): fA.append(p); yA.append(ci)
    if fA:
        ims, kept, _ = load(fA, night_filter=False, gri=False); PA = probs(ims); yA = np.array(yA); pr = PA.argmax(1); cm = np.zeros((3, 3), int)
        for t, q in zip(yA, pr): cm[t, q] += 1
        S["A_acc"] = float((pr == yA).mean()); res["A"] = {"karisiklik_satir_gercek": cm.tolist(), "dogruluk": S["A_acc"], "n": len(yA)}
        res["A"]["diger_tur_kirilimi"] = {}
        for t in sorted({tur.get(str(p.relative_to(veri)).replace("\\", "/"), "?") for p, y in zip(kept, yA) if y == 2}):
            m = np.array([y == 2 and tur.get(str(p.relative_to(veri)).replace("\\", "/"), "?") == t for p, y in zip(kept, yA)]); res["A"]["diger_tur_kirilimi"][t] = {"n": int(m.sum()), "recall_diger": float((pr[m] == 2).mean())}
        S["A_zor_recall"] = res["A"]["diger_tur_kirilimi"].get("zor", {}).get("recall_diger")
    # B, C, D, E
    sets = {"B": sorted((veri / "dogal" / split / "dron").glob("*.jpg")), "C": sorted((zor / "det_dron" / split).glob("*.jpg")) if zor else [], "D": sorted((zor / split).glob("*.jpg")) if zor else [],
            "E": sorted((zor / "gercek_kus" / split).glob("*.jpg")) if zor else []}
    PP, KEPT, IMS, SEQ = {}, {}, {}, {}
    for k, fs in sets.items():
        if not fs: continue
        ims, kept, dropped = load(fs); 
        if not ims: continue
        P = probs(ims); PP[k] = P; KEPT[k] = kept; IMS[k] = ims; SEQ[k] = [seq_of(k, q) for q in kept]; n = len(P); pred = P.argmax(1)
        res[k] = {"n": n, "gece_atilan": dropped, "tahmin_dron": int((pred == 0).sum()), "tahmin_kus": int((pred == 1).sum()), "tahmin_diger": int((pred == 2).sum())}
    ci_ = FN.index("kontrast"); CON = {k: np.array([feats(im)[ci_] for im in IMS[k]]) for k in PP}
    pos = PP.get("C", PP.get("B")); negs = [PP[k][:, 0] for k in ("D", "E") if k in PP]
    if "B" in res: S["B_recall"] = res["B"]["tahmin_dron"] / res["B"]["n"]
    if "C" in res: S["C_recall"] = res["C"]["tahmin_dron"] / res["C"]["n"]
    if "D" in res: S["D_gecen"] = res["D"]["tahmin_dron"] / res["D"]["n"]
    if "E" in res: S["E_kus"] = res["E"]["tahmin_kus"] / res["E"]["n"]
    if pos is not None and negs:
        neg = np.concatenate(negs); S["AUC_dron_vs_yanlis"] = auc(pos[:, 0], neg); res["esik"] = {}
        for t in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99): res["esik"][str(t)] = {"gercek_dron_kabul": float((pos[:, 0] >= t).mean()), "yanlis_iz_kabul": float((neg >= t).mean())}
        S["TPR@0.9"], S["FPR@0.9"] = res["esik"]["0.9"]["gercek_dron_kabul"], res["esik"]["0.9"]["yanlis_iz_kabul"]
    # kalibrasyon: doğal kümeler (etiket: C/B dron, D diger, E kus)
    cs, oks = [], []
    for k, lab in (("C" if "C" in PP else "B", 0), ("D", 2), ("E", 1)):
        if k in PP: cs.append(PP[k].max(1)); oks.append((PP[k].argmax(1) == lab).astype(float))
    if cs:
        e, rel = ece(np.concatenate(cs), np.concatenate(oks)); S["ECE_dogal"] = e; res["kalibrasyon"] = {"ECE": e, "kutular(alt,n,guven,dogruluk)": rel}
    with open(out / f"tahminler_{split}.csv", "w", newline="", encoding="utf-8") as fh:        # kalibrasyon_oylama.py girdisi: modelsiz çevrimdışı analiz
        w_ = csv.writer(fh); w_.writerow(["kume", "dosya", "sekans", "p_dron", "p_kus", "p_diger", "kontrast"])
        for k in PP:
            for q, sq_, pr_, c_ in zip(KEPT[k], SEQ[k], PP[k], CON[k]): w_.writerow([k, q.name, sq_, round(float(pr_[0]), 5), round(float(pr_[1]), 5), round(float(pr_[2]), 5), round(float(c_), 2)])
    seq_rows = []
    for k in ("B", "C", "D"):
        if k not in PP: continue
        hit = (PP[k].argmax(1) == 0).astype(float); sq = np.array(SEQ[k]); lo, hi = kume_boot(sq, hit); ot = np.array(["_".join(q.split("_")[:2]) for q in sq]); olo, ohi = kume_boot(ot, hit); mk = float(np.mean([hit[sq == q].mean() for q in set(sq)])); wl, wh = wilson(int(hit.sum()), len(hit)); cnt = collections.Counter()
        for q, h_ in zip(sq, hit): cnt[q] += 1 if (h_ == 0 and k != "D") or (h_ == 1 and k == "D") else 0      # B/C: kaçan dron; D: geçen yanlış iz
        for q in sorted(set(sq)):
            m = sq == q; seq_rows.append([split, k, q, int(m.sum()), int(hit[m].sum()), round(float(hit[m].mean()), 3)])
        tot_err = sum(cnt.values()); top = cnt.most_common(3)
        res[k]["sekans"] = {"n_sekans": len(set(sq)), "oran": float(hit.mean()), "wilson": [wl, wh], "kume_ga": [lo, hi], "n_oturum": len(set(ot)), "oturum_ga": [olo, ohi], "makro_sekans": mk, "hata_sayisi": tot_err, "en_cok_hata": [[q, c] for q, c in top],
                           "ilk3_payi": (sum(c for _, c in top) / tot_err) if tot_err else None}
        if k in ("B", "C"):
            con = CON[k]; rows_c = []
            for e0, e1 in zip(CON_EDGES[:-1], CON_EDGES[1:]):
                m = (con >= e0) & (con < e1)
                if m.sum(): rows_c.append({"kontrast": f"{e0}-{e1}", "n": int(m.sum()), "recall": float(hit[m].mean()), "sekans": len(set(sq[m]))})
            res[k]["kontrast_katman"] = rows_c
    if seq_rows:
        with open(out / f"sekans_ozeti_{split}.csv", "w", newline="", encoding="utf-8") as fh: w_ = csv.writer(fh); w_.writerow(["bolum", "kume", "sekans", "n", "dron_diyen", "oran"]); w_.writerows(seq_rows)
    R[split] = {"ozet": S, "ayrinti": res}
    if a.hatalar:
        hd = out / "hatalar"; hd.mkdir(exist_ok=True)
        def sheet_err(k, name, mask_fn, col, desc, limit=48, cell=128, cols=8):
            if k not in PP: return
            P, fs = PP[k], KEPT[k]; idx = [i for i in range(len(P)) if mask_fn(P[i])]; idx.sort(key=lambda i: -P[i][col] if desc else P[i][col]); idx = idx[:limit]
            if not idx: return
            rows_ = (len(idx) + cols - 1) // cols; G = np.zeros((cell * rows_, cell * cols, 3), np.uint8)
            with open(hd / f"{name}_{split}_indeks.csv", "w", newline="", encoding="utf-8") as fh:
                w_ = csv.writer(fh); w_.writerow(["no", "dosya", "p_dron", "p_kus", "p_diger", "sekans"])
                for n_, i in enumerate(idx, 1):
                    im = cv2.resize(cv2.imread(str(fs[i])), (cell, cell), interpolation=cv2.INTER_CUBIC); r_, c_ = divmod(n_ - 1, cols)
                    cv2.rectangle(im, (0, 0), (cell, 15), (0, 0, 0), -1); cv2.putText(im, f"{n_}  d{P[i][0]:.2f} k{P[i][1]:.2f} g{P[i][2]:.2f}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
                    G[r_ * cell:(r_ + 1) * cell, c_ * cell:(c_ + 1) * cell] = im; cv2.rectangle(G, (c_ * cell, r_ * cell), ((c_ + 1) * cell - 1, (r_ + 1) * cell - 1), (40, 40, 40), 1); w_.writerow([n_, fs[i].name, round(float(P[i][0]), 4), round(float(P[i][1]), 4), round(float(P[i][2]), 4), SEQ[k][i]])
            cv2.imwrite(str(hd / f"{name}_{split}.jpg"), G)
        sheet_err("D", "D_dron_dedi", lambda p: p.argmax() == 0, 0, True)          # zor negatif ama 'dron' denenler (en güvenli yanlış önce)
        sheet_err("D", "D_kus_dedi", lambda p: p.argmax() == 1, 1, True)
        sheet_err("C", "C_kacan_dron", lambda p: p.argmax() != 0, 0, False)         # dedektörün bulduğu gerçek dron ama 'dron' denmeyenler (en kötü önce)
        sheet_err("B", "B_kacan_dron", lambda p: p.argmax() != 0, 0, False)
    L += [f"## {split}", ""]
    if "A" in res:
        cm = np.array(res["A"]["karisiklik_satir_gercek"]); L += ["**A: ana küme** (satır gerçek, sütun tahmin)", "", "| gerçek \\ tahmin | dron | kus | diger | recall |", "|---|---|---|---|---|"]
        for i, c in enumerate(ORDER): L.append(f"| {c} | {cm[i, 0]} | {cm[i, 1]} | {cm[i, 2]} | {cm[i, i] / max(1, cm[i].sum()):.3f} |")
        L += ["", f"doğruluk {res['A']['dogruluk']:.3f}; diger kırılımı: " + ", ".join(f"{t}: n={v['n']} recall={v['recall_diger']:.3f}" for t, v in res["A"]["diger_tur_kirilimi"].items()), ""]
    names = {"B": "B doğal GT dron (recall = dron diyen)", "C": "C doğal DEDEKTÖR dron (recall)", "D": "D zor negatifler (dron diyen = süzülemeyen)", "E": "E gerçek kuş (kus diyen)"}
    L += ["| küme | n | gece atılan | dron | kus | diger | ana oran (%95 GA) |", "|---|---|---|---|---|---|---|"]
    for k in "BCDE":
        if k not in res: continue
        r = res[k]; hit = {"B": r["tahmin_dron"], "C": r["tahmin_dron"], "D": r["tahmin_dron"], "E": r["tahmin_kus"]}[k]; lo, hi = wilson(hit, r["n"])
        L.append(f"| {names[k]} | {r['n']} | {r['gece_atilan']} | {r['tahmin_dron']} | {r['tahmin_kus']} | {r['tahmin_diger']} | {hit / r['n']:.3f} ({lo:.3f}-{hi:.3f}) |")
    if "esik" in res:
        L += ["", f"**Eşik analizi** (pozitif: {'C' if 'C' in res else 'B'}; negatif: D+E) · AUC {S['AUC_dron_vs_yanlis']:.3f}", "", "| p(dron) ≥ | gerçek dron kabul | yanlış iz kabul |", "|---|---|---|"]
        for t, v in res["esik"].items(): L.append(f"| {t} | {v['gercek_dron_kabul']:.3f} | {v['yanlis_iz_kabul']:.3f} |")
    if "ECE_dogal" in S: L += ["", f"kalibrasyon (doğal kümeler): ECE {S['ECE_dogal']:.3f}"]
    sk = [(k, res[k]) for k in "BCD" if k in res and "sekans" in res[k]]
    if sk:
        L += ["", "**Sekans bazlı (kümeli) güven aralığı**: aynı sekansın kareleri bağımsız değil; etkin örnek sayısı ≈ sekans sayısı. Wilson dar. Oturum (aynı kayıt = aynı sahne/ışık) bazlı aralık en temkinlisidir; 'sekans-makro' = sekans başına oranların ortalaması (uzun, kolay sekansların baskınlığını giderir).", "",
              "| küme | sekans | oran | sekans-makro | Wilson | sekans-kümeli GA | oturum | oturum-kümeli GA | hata | en çok hata veren 3 sekans (hata) | ilk 3'ün payı |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, r in sk:
            q = r["sekans"]; L.append(f"| {k} | {q['n_sekans']} | {q['oran']:.3f} | {q['makro_sekans']:.3f} | {q['wilson'][0]:.3f}-{q['wilson'][1]:.3f} | {q['kume_ga'][0]:.3f}-{q['kume_ga'][1]:.3f} | {q['n_oturum']} | {q['oturum_ga'][0]:.3f}-{q['oturum_ga'][1]:.3f} | {q['hata_sayisi']} | "
                                      + ", ".join(f"{s_} ({c})" for s_, c in q["en_cok_hata"]) + f" | {'-' if q['ilk3_payi'] is None else format(q['ilk3_payi'], '.0%')} |")
        L += ["", "(B/C: hata = dron denmeyen; D: hata = dron denen yanlış iz)"]
        for k, r in sk:
            if "kontrast_katman" in r:
                L += ["", f"**{k}: kontrasta göre dron recall** (kontrast = nesne bölgesi p95-p5, 0-255)", "", "| kontrast | n | sekans | recall |", "|---|---|---|---|"]
                L += [f"| {x['kontrast']} | {x['n']} | {x['sekans']} | {x['recall']:.3f} |" for x in r["kontrast_katman"]]
    L.append("")
    rows_sum[split] = S
# şekiller
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for sp, c in (("val", "tab:blue"), ("test", "tab:red")):
        rel = R.get(sp, {}).get("ayrinti", {}).get("kalibrasyon", {}).get("kutular(alt,n,guven,dogruluk)")
        if rel: ax[0].plot([r[2] for r in rel], [r[3] for r in rel], "o-", color=c, label=f"{sp} (n={sum(r[1] for r in rel)})")
        es = R.get(sp, {}).get("ayrinti", {}).get("esik")
        if es: ax[1].plot([v["yanlis_iz_kabul"] for v in es.values()], [v["gercek_dron_kabul"] for v in es.values()], "o-", color=c, label=sp); [ax[1].annotate(t, (v["yanlis_iz_kabul"], v["gercek_dron_kabul"]), fontsize=7) for t, v in es.items()]
    ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set_title("Kalibrasyon (doğal kümeler)"); ax[0].set_xlabel("güven"); ax[0].set_ylabel("doğruluk"); ax[0].legend()
    ax[1].set_title("Eşik: gerçek dron kabul vs yanlış iz kabul"); ax[1].set_xlabel("yanlış iz kabul"); ax[1].set_ylabel("gerçek dron kabul"); ax[1].legend(); plt.tight_layout(); plt.savefig(out / "grafikler.png", dpi=110); L += ["![grafikler](grafikler.png)"]
except ImportError: pass
(out / "degerlendirme.md").write_text("\n".join(L), encoding="utf-8"); (out / "degerlendirme.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
tab = Path(a.out) / "ozet_tablo.csv"; new = not tab.exists()
if a.tablo_yok: tab = None
keys = ["A_acc", "A_zor_recall", "B_recall", "C_recall", "D_gecen", "E_kus", "AUC_dron_vs_yanlis", "TPR@0.9", "FPR@0.9", "ECE_dogal"]
if tab is not None:
  with open(tab, "a", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    if new: w.writerow(["ad", "bolum", "veri", "gri"] + keys)
    for sp in ("val", "test"):
        w.writerow([a.ad, sp, a.veri, a.gri] + [("" if rows_sum.get(sp, {}).get(k) is None else round(rows_sum[sp][k], 4)) for k in keys])
print("\n".join(L)); print("\nrapor:", out / "degerlendirme.md", "| tablo:", tab if tab is not None else "(yazılmadı)", "| hatalar:" if a.hatalar else "", (out / "hatalar") if a.hatalar else "")
