"""Kısayol (sızıntı) testi: sınıflandırıcıyı eğitmeden ÖNCE, üretilen kırpma veri setinde 'nesne dışı' ipuçları sınıfı ele veriyor mu?
  python kisayol_testi.py siniflandirma_veri [--out kisayol_rapor]
Girdi: üretici betiğin çıktısı (train|val|test/{dron,kus,diger}, dogal/<bölüm>/dron).
Testler (el yapımı öznitelik + GradientBoosting; küçük, hızlı):
  T1 yalnız-halka     : kırpmanın dış bandından (nesne yok) dron-vs-kuş.        Beklenen ~0.50. >0.62 ise arka plan/dikiş sınıfı ele veriyor.
  T2 yalnız-stil      : keskinlik, gürültü, blok izi (nesnenin 'ne' olduğu değil 'nasıl işlendiği'). Beklenen <~0.62.
  T3 doğal-vs-yapıştırma : doğal dron kırpmaları ile yapıştırılmış dronlar ayırt edilebiliyor mu? AUC yüksekse yapıştırma izi taşıyor,
                        model gerçek (doğal) izlerde sapabilir. Beklenen AUC ~0.5-0.7.
  T4 tüm öznitelik    : bilgi için (şekil/kontrast dahil; yüksek çıkması sızıntı DEĞİL, sınıflar gerçekten farklı).
Eşikler sezgiseldir; kesin karar için asıl ölçüt sonunda doğal dronlarda recall ve gerçek yanlış izlerde 'diger' oranıdır."""
import argparse, json
from pathlib import Path
import cv2, numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("root"); ap.add_argument("--out", default="kisayol_rapor"); ap.add_argument("--max", type=int, default=3000, help="grup başına en fazla görüntü")
a = ap.parse_args(); root = Path(a.root); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

from kirpma_ortak import FN, feats
RING_I = [FN.index(k) for k in ("halka_B", "halka_G", "halka_R", "halka_mavilik", "halka_std", "halka_lap")]
STYLE_I = [FN.index(k) for k in ("keskinlik", "halka_lap", "blok_izi", "gurultu")]

def load(folder):
    fs = sorted(folder.glob("*.jpg"))
    if len(fs) > a.max: fs = [fs[int(i * len(fs) / a.max)] for i in range(a.max)]
    return np.array([feats(cv2.imread(str(p))) for p in fs], np.float32) if fs else np.zeros((0, len(FN)), np.float32)

G = {}
for sp in ("train", "val", "test"):
    for cls in ("dron", "kus", "diger"): G[f"{sp}/{cls}"] = load(root / sp / cls)
    G[f"dogal/{sp}"] = load(root / "dogal" / sp / "dron")
G["dogal/hepsi"] = np.vstack([G[f"dogal/{s}"] for s in ("train", "val", "test")])
lines = ["# Kısayol testi raporu", "", f"Veri: `{root}`", "", "## Öznitelik medyanları (IQR)", "", "| grup | n | " + " | ".join(FN) + " |", "|---|---|" + "---|" * len(FN)]
for k in ("dogal/hepsi", "train/dron", "train/kus", "train/diger", "test/dron", "test/kus"):
    X = G[k]
    if len(X): lines.append(f"| {k} | {len(X)} | " + " | ".join(f"{np.median(X[:, j]):.2f} ({np.percentile(X[:, j], 25):.2f}-{np.percentile(X[:, j], 75):.2f})" for j in range(len(FN))) + " |")
res = {}
try:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import roc_auc_score, accuracy_score
    def run(name, Xa, Xb, Ya, Yb, cols, note):
        if min((Ya == 0).sum(), (Ya == 1).sum(), (Yb == 0).sum(), (Yb == 1).sum()) < 10: res[name] = {"not": "örnek az"}; return
        m = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0).fit(Xa[:, cols], Ya); p = m.predict_proba(Xb[:, cols])[:, 1]
        res[name] = {"acc": round(float(accuracy_score(Yb, p > .5)), 3), "auc": round(float(roc_auc_score(Yb, p)), 3), "n_train": int(len(Ya)), "n_test": int(len(Yb)), "not": note}
    def pair(A, B):
        return np.vstack([A, B]), np.r_[np.zeros(len(A)), np.ones(len(B))]
    allc = list(range(len(FN)))
    Xa, Ya = pair(G["train/dron"], G["train/kus"]); Xb, Yb = pair(G["test/dron"], G["test/kus"])
    run("T1_yalniz_halka (dron vs kus)", Xa, Xb, Ya, Yb, RING_I, "beklenen ~0.50; >0.62 sızıntı şüphesi")
    run("T2_yalniz_stil (dron vs kus)", Xa, Xb, Ya, Yb, STYLE_I, "beklenen <~0.62")
    run("T4_tum_oznitelik (dron vs kus)", Xa, Xb, Ya, Yb, allc, "bilgi; yüksek olması normal")
    Xa, Ya = pair(G["dogal/train"], G["train/dron"]); Xb, Yb = pair(G["dogal/test"], G["test/dron"])
    if len(G["dogal/val"]): Xb, Yb = pair(np.vstack([G["dogal/val"], G["dogal/test"]]), np.vstack([G["val/dron"], G["test/dron"]]))
    run("T3_dogal_vs_yapistirma_dron (AUC)", Xa, Xb, Ya, Yb, allc, "AUC>0.75: yapıştırma izi var; doğal izlerde sapma riski")
    run("T3b_dogal_vs_yapistirma_dron, yalniz_halka", Xa, Xb, Ya, Yb, RING_I, "arka planı doğal mı görünüyor")
    lines += ["", "## Sınıflandırıcı testleri", "", "| test | doğruluk | AUC | n_eğit/n_test | not |", "|---|---|---|---|---|"]
    for k, v in res.items(): lines.append(f"| {k} | {v.get('acc', '-')} | {v.get('auc', '-')} | {v.get('n_train', '-')}/{v.get('n_test', '-')} | {v['not']} |")
except ImportError:
    lines += ["", "scikit-learn yok: `pip install scikit-learn` sonra yeniden çalıştırın (sınıflandırıcı testleri atlandı)."]
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    show = [("keskinlik", "kenar dikliği"), ("kontrast", "kontrast"), ("nesne_alan", "nesne alanı (orta bölge)"), ("halka_mavilik", "halka B/R"), ("halka_lap", "halka |Laplace|"), ("gurultu", "halka gürültü")]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    for axx, (k, t) in zip(ax.ravel(), show):
        j = FN.index(k)
        for g, c in (("dogal/hepsi", "k"), ("train/dron", "tab:blue"), ("train/kus", "tab:orange"), ("train/diger", "tab:gray")):
            if len(G[g]): v = G[g][:, j]; lo_, hi_ = np.percentile(np.vstack([G['dogal/hepsi'], G['train/dron'], G['train/kus']])[:, j], [1, 99]); axx.hist(np.clip(v, lo_, hi_), bins=30, density=True, histtype="step", color=c, label=g, linewidth=1.6 if g == "dogal/hepsi" else 1.1)
        axx.set_title(t, fontsize=10)
    ax[0, 0].legend(fontsize=8); plt.tight_layout(); plt.savefig(out / "dagilimlar.png", dpi=110)
    lines += ["", "![dağılımlar](dagilimlar.png)"]
except ImportError: pass
(out / "kisayol_rapor.md").write_text("\n".join(lines), encoding="utf-8"); (out / "kisayol_ozet.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n".join(lines))
