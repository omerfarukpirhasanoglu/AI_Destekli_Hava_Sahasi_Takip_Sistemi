"""Kalibrasyon (sıcaklık ölçekleme), düşük kontrastta çekimser kalma ve iz düzeyinde oylama benzetimi. MODEL GEREKMEZ: degerlendir.py'nin yazdığı
rapor/<ad>/tahminler_{val,test}.csv dosyalarından çalışır.
  python kalibrasyon_oylama.py --rapor rapor/gri_v2 [--kontrast-esik 40] [--k 1 3 5]
Ne yapar:
  1) Sıcaklık T'yi VAL'de bulur (ikili: dron / dron değil; sınıf-dengeli log-kayıp), TEST'te kalibrasyonu (ECE, Brier, güvenilirlik tablosu) önce/sonra raporlar.
  2) Çekimser kural: kontrast < eşik ise sınıflandırıcı karar vermez ('değerlendirilemedi'). Kapsama ve çekimser-sonrası doğruluk raporlanır.
  3) İz düzeyi oylama benzetimi: aynı sekanstan k kırpma çek, kalibre p(dron) ortalamasını al, eşikle kabul et. Sekans başına oran -> sekans-makro ortalama, oturum-kümeli GA.
     DİKKAT: pozitif iz (C: aynı dron) için gerçekçi; negatif taraf İYİMSERDİR (aynı sekansın yanlış izleri farklı nesneler olabilir, gerçek bir yanlış iz tek nesnedir ve
     kareleri birbirine daha çok benzer, oylama daha az kazandırır). Gerçek ölçüm için gerçek izler gerekir (zor klip).
Pozitif = B, C (dron); negatif = D, E (zor yanlış izler, gerçek kuşlar). Eşik ve T'yi test'e bakarak seçme."""
import argparse, csv, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--rapor", required=True); ap.add_argument("--kontrast-esik", type=float, default=40); ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
ap.add_argument("--esikler", type=float, nargs="+", default=[0.5, 0.7, 0.9, 0.95, 0.99]); ap.add_argument("--cekim", type=int, default=400, help="sekans başına rastgele alt küme sayısı")
ap.add_argument("--boot", type=int, default=3000); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); rd = Path(a.rapor); rg = np.random.RandomState(a.seed)

def load(split):
    f = rd / f"tahminler_{split}.csv"
    if not f.exists(): return None
    R = list(csv.DictReader(open(f, encoding="utf-8")))
    return {"kume": np.array([r["kume"] for r in R]), "seq": np.array([r["sekans"] for r in R]), "P": np.array([[float(r["p_dron"]), float(r["p_kus"]), float(r["p_diger"])] for r in R]),
            "con": np.array([float(r["kontrast"]) for r in R])}

def temp(P, T):
    L = np.log(np.clip(P, 1e-9, 1)) / T; L -= L.max(1, keepdims=True); E = np.exp(L); return E / E.sum(1, keepdims=True)

def nll(p, y, w): p = np.clip(p, 1e-6, 1 - 1e-6); return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())

def bal_w(y): return np.where(y == 1, 0.5 / max(1, y.sum()), 0.5 / max(1, (1 - y).sum()))

def ece(p, y, bins=10, w=None):
    """w verilirse ağırlıklı (sınıf-dengeli) ECE: T de dengeli kayıpla bulunduğu için ölçü tutarlı olsun (eşit öncül varsayımı)."""
    w = np.ones(len(p)) if w is None else w; e, rows = 0.0, []
    for b in range(bins):
        m = (p >= b / bins) & (p < (b + 1) / bins + (1e-9 if b == bins - 1 else 0))
        if m.sum(): ws = w[m].sum(); e += ws / w.sum() * abs((w[m] * p[m]).sum() / ws - (w[m] * y[m]).sum() / ws); rows.append((b / bins, int(m.sum()), float((w[m] * p[m]).sum() / ws), float((w[m] * y[m]).sum() / ws)))
    return float(e), rows

def pos_mask(d): return np.isin(d["kume"], ["B", "C"])
def neg_mask(d): return np.isin(d["kume"], ["D", "E"])
def sess(s): return "_".join(s.split("_")[:2])

V, Tt = load("val"), load("test")
if Tt is None: raise SystemExit("tahminler_test.csv yok: degerlendir.py'yi güncel sürümle yeniden çalıştır")
L = [f"# Kalibrasyon ve iz düzeyi analizi: {rd.name}", "", f"kontrast eşiği {a.kontrast_esik} · pozitif B,C · negatif D,E · T val'de bulunur, test'te raporlanır", ""]
T = 1.0
if V is not None and pos_mask(V).sum() and neg_mask(V).sum():
    m = pos_mask(V) | neg_mask(V); y = pos_mask(V)[m].astype(float); w = np.where(y == 1, 0.5 / y.sum(), 0.5 / (1 - y).sum()); grid = np.linspace(0.3, 6, 115)
    scores = [nll(temp(V["P"][m], t)[:, 0], y, w) for t in grid]; T = float(grid[int(np.argmin(scores))])
    L += [f"**Sıcaklık T = {T:.2f}** (val, sınıf-dengeli ikili log-kayıp; T>1 = model aşırı güvenli; val negatifleri az: D={int((V['kume'] == 'D').sum())}, E={int((V['kume'] == 'E').sum())})", ""]
else: L += ["val yok/yetersiz: T=1 (kalibrasyon yok)", ""]
for d in (V, Tt):
    if d is not None: d["pc"] = temp(d["P"], T)[:, 0]; d["p0"] = d["P"][:, 0]

# 1) kalibrasyon
L += ["## 1. Kalibrasyon (ikili: dron mu?)", "", "Dengeli ölçüler: pozitif ve negatif sınıf eşit ağırlıkta (T de böyle bulundu; yani 'dron' ile 'yanlış iz' önsel olarak eşit olasıymış gibi kalibre).", "", "| bölüm | küme | n | dengeli ECE önce | sonra | dengeli Brier önce | sonra |", "|---|---|---|---|---|---|---|"]
for nm, d in (("val (T burada bulundu)", V), ("**test**", Tt)):
    if d is None: continue
    for lab, mk in (("runtime benzeri: C+D+E", np.isin(d["kume"], ["C", "D", "E"])), ("hepsi: B+C+D+E", np.ones(len(d["kume"]), bool))):
        if mk.sum() == 0: continue
        y = pos_mask(d)[mk].astype(float); wb = bal_w(y); e0, _ = ece(d["p0"][mk], y, w=wb); e1, _ = ece(d["pc"][mk], y, w=wb)
        L.append(f"| {nm} | {lab} | {int(mk.sum())} | {e0:.3f} | {e1:.3f} | {float((wb * (d['p0'][mk] - y) ** 2).sum() / wb.sum()):.3f} | {float((wb * (d['pc'][mk] - y) ** 2).sum() / wb.sum()):.3f} |")
mk = np.isin(Tt["kume"], ["C", "D", "E"]); y = pos_mask(Tt)[mk].astype(float); wb = bal_w(y); _, rel0 = ece(Tt["p0"][mk], y, w=wb); _, rel1 = ece(Tt["pc"][mk], y, w=wb)
L += ["", "Test güvenilirlik (C+D+E, sınıf-dengeli ağırlık), p(dron) kutuları: önce → sonra (n = ham kırpma sayısı)", "", "| kutu | n önce | p̄ önce | gerçek dron oranı önce | n sonra | p̄ sonra | gerçek oranı sonra |", "|---|---|---|---|---|---|---|"]
d1 = {r[0]: r for r in rel1}
for r in rel0:
    q = d1.get(r[0]); L.append(f"| {r[0]:.1f}-{r[0] + .1:.1f} | {r[1]} | {r[2]:.2f} | {r[3]:.2f} | " + (f"{q[1]} | {q[2]:.2f} | {q[3]:.2f} |" if q else "- | - | - |"))
# 2) çekimser
thr = a.kontrast_esik; L += ["", f"## 2. Çekimser kural: kontrast < {thr:g} ise 'değerlendirilemedi'", "", "| küme | n | çekimser | kapsama |", "|---|---|---|---|"]
for k in "BCDE":
    mk = Tt["kume"] == k
    if mk.sum(): n_u = int((Tt["con"][mk] < thr).sum()); L.append(f"| {k} | {int(mk.sum())} | {n_u} | {1 - n_u / mk.sum():.3f} |")
L += ["", "Test, kalibre p(dron) ile. 'karar verilenlerde' yalnızca kontrastı yeterli kırpmalar; 'tüm C' çekimserleri kaçırılmış dron sayar (en kötü durum).", "",
      "| p ≥ | C: karar verilenlerde kabul | C: tüm kırpmalarda kabul | D+E: karar verilenlerde kabul | D+E: çekimsersiz kabul (karşılaştırma) | B: karar verilenlerde kabul |", "|---|---|---|---|---|---|"]
okC = (Tt["kume"] == "C") & (Tt["con"] >= thr); allC = Tt["kume"] == "C"; okN = neg_mask(Tt) & (Tt["con"] >= thr); allN = neg_mask(Tt); okB = (Tt["kume"] == "B") & (Tt["con"] >= thr)
f = lambda m_, t: (f"{float((Tt['pc'][m_] >= t).mean()):.3f} (n={int(m_.sum())})" if m_.sum() else "-")
for t in a.esikler: L.append(f"| {t:g} | {f(okC, t)} | " + (f"{float((Tt['pc'][okC] >= t).sum() / max(1, allC.sum())):.3f}") + f" | {f(okN, t)} | {f(allN, t)} | {f(okB, t)} |")
# 3) oylama
L += ["", "## 3. İz düzeyi oylama benzetimi (aynı sekanstan k kırpmanın kalibre p(dron) ortalaması)", "",
      "Sekans başına kabul oranı → sekans-makro ortalama; GA = oturum-kümeli bootstrap. Negatif taraf iyimser sınırdır (yukarıdaki not). Yalnızca kontrastı yeterli kırpmalar kullanılır.", "",
      "| k | taraf | uygun sekans | " + " | ".join(f"p≥{t:g}" for t in a.esikler) + " |", "|---|---|---|" + "---|" * len(a.esikler)]
def vote(maskset, k):
    rates, ss = [], []
    for q in sorted(set(Tt["seq"][maskset])):
        idx = np.where(maskset & (Tt["seq"] == q))[0]
        if len(idx) < k: continue
        sc = np.array([Tt["pc"][rg.choice(idx, k, replace=False)].mean() for _ in range(a.cekim)]); rates.append([float((sc >= t).mean()) for t in a.esikler]); ss.append(sess(q))
    return np.array(rates), np.array(ss)
res = {}
for k in a.k:
    for lab, ms in (("gerçek dron (C)", (Tt["kume"] == "C") & (Tt["con"] >= thr)), ("yanlış iz (D+E)", neg_mask(Tt) & (Tt["con"] >= thr))):
        R_, S_ = vote(ms, k)
        if len(R_) == 0: L.append(f"| {k} | {lab} | 0 | " + " | ".join("-" for _ in a.esikler) + " |"); continue
        u = sorted(set(S_)); cells = []
        for j in range(len(a.esikler)):
            mu = float(R_[:, j].mean()); bs = []
            for _ in range(a.boot):
                pick = rg.choice(len(u), len(u)); sel = np.concatenate([np.where(S_ == u[i])[0] for i in pick]); bs.append(R_[sel, j].mean())
            cells.append(f"{mu:.3f} ({np.percentile(bs, 2.5):.2f}-{np.percentile(bs, 97.5):.2f})")
        L.append(f"| {k} | {lab} | {len(R_)} seq / {len(u)} oturum | " + " | ".join(cells) + " |"); res[f"k{k}_{lab}"] = [float(R_[:, j].mean()) for j in range(len(a.esikler))]
L += ["", "Okuma: k=1 satırı tek kare kararıdır (sekans-makro); k büyüdükçe gerçek dron kabulü korunup yanlış iz kabulü düşüyorsa oylama işe yarıyor demektir.",
      "Önerilen çıktı (asistan/operatör için): `dron_olasiligi` (kalibre), `kare_sayisi`, `karar_verilen_kare_sayisi`, `durum` ∈ {yuksek, orta, dusuk, degerlendirilemedi}; 'kuş' ASLA kesin etiket olarak gösterilmez."]
(rd / "kalibrasyon_rapor.md").write_text("\n".join(L), encoding="utf-8"); (rd / "kalibrasyon_ozet.json").write_text(json.dumps({"T": T, "kontrast_esik": thr, "oylama": res, "esikler": a.esikler}, indent=1, ensure_ascii=False), encoding="utf-8")
print("\n".join(L)); print("\nrapor:", rd / "kalibrasyon_rapor.md")
