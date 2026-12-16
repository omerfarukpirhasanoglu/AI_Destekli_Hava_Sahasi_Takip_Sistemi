"""Dron / kuş / diğer sınıflandırıcıyı eğitir (Ultralytics classify). Veri: kirpma_uret.py çıktısı (ImageFolder).
  python egit.py --veri sv_tam_gri --ad gri_v1 [--model yolo26n-cls.pt] [--epochs 40] [--zor-carpan 4]
Ne yapar:
  1) <calisma>/<ad>/veri/ altında eğitim klasörü kurar (sabit bağ/kopya): zor negatifler (zor_*.jpg, 'diger') --zor-carpan kez çoğaltılır;
     çünkü gündüz zor negatif sayısı azdır (~%4). Doğal dron kırpmaları (dogal/) ve zor_neg/ ASLA eğitime girmez.
  2) Ultralytics ile eğitir; küçük imgsz (96), etiket yumuşatma (kalibrasyon için), dikey+yatay çevirme (gökyüzünde yön yok).
  1b) --zor-temiz zor_neg: eğitimin 'diger/zor_*' kırpmaları veri klasöründeki ESKİ kopyalar yerine zor_neg/train'den (elle temizlenmiş) alınır, gündüz süzülür,
      --gri ise griye çevrilir; zor_neg/gercek_kus/train (elle ayıklanan GERÇEK kuşlar) 'kus' sınıfına --kus-carpan kez eklenir. val/test'e dokunulmaz (test temiz kalır).
  3) recete.json yazar (argümanlar, veri özeti, sürümler): eğitim kaydı. Sonra: python degerlendir.py ... (komut ekrana yazılır)."""
import argparse, json, os, platform, shutil, sys
import cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kirpma_ortak import ring_gray

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--veri", required=True); ap.add_argument("--ad", required=True); ap.add_argument("--calisma", default="egitim_calisma")
ap.add_argument("--model", default="yolo26n-cls.pt", help="önceden eğitilmiş .pt ya da sıfırdan .yaml"); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--patience", type=int, default=12)
ap.add_argument("--imgsz", type=int, default=96); ap.add_argument("--batch", type=int, default=128); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--zor-carpan", type=int, default=4); ap.add_argument("--device", default=None); ap.add_argument("--scale", type=float, default=0.2, help="rastgele kırpma ölçeği (nesne kesilmesin diye küçük)")
ap.add_argument("--zor-temiz", default=None, help="temizlenmiş zor_neg klasörü (train yanlış izleri + gercek_kus/train)"); ap.add_argument("--kus-carpan", type=int, default=8); ap.add_argument("--gri", action="store_true", help="veri gri ise zor-temiz kırpmalarını griye çevir"); ap.add_argument("--gece-esik", type=float, default=40)
ap.add_argument("--label-smoothing", type=float, default=0.05); ap.add_argument("--dropout", type=float, default=0.1)
a = ap.parse_args(); veri = Path(a.veri); run = Path(a.calisma).resolve() / a.ad; dd = run / "veri"
if dd.exists(): shutil.rmtree(dd)
def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)
stats = {}
for split in ("train", "val", "test"):
    for cdir in sorted((veri / split).glob("*")) if (veri / split).is_dir() else []:
        fs = sorted(cdir.glob("*.jpg")); n_extra = 0
        if a.zor_temiz and split == "train" and cdir.name == "diger": fs = [p for p in fs if not p.name.startswith("zor_")]; n_old = len(sorted(cdir.glob("zor_*.jpg")))     # eski kopyalar eğitime girmez
        else: n_old = 0
        for p in fs: link(p, dd / split / cdir.name / p.name)
        if split == "train" and cdir.name == "diger" and a.zor_carpan > 1:
            for p in fs:
                if p.name.startswith("zor_"):
                    for k in range(1, a.zor_carpan): link(p, dd / split / cdir.name / f"{p.stem}_x{k}.jpg"); n_extra += 1
        stats[f"{split}/{cdir.name}"] = {"dosya": len(fs), "carpan_ek": n_extra, **({"eski_zor_atilan": n_old} if n_old else {})}
if a.zor_temiz:
    zt = Path(a.zor_temiz)
    def add(files, cls, prefix, mult):
        n_in = n_night = 0
        for p in files:
            im = cv2.imread(str(p))
            if im is None: continue
            if ring_gray(im) < a.gece_esik: n_night += 1; continue
            if a.gri: im = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            first = dd / "train" / cls / f"{prefix}{p.stem}.jpg"; first.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(first), im, [cv2.IMWRITE_JPEG_QUALITY, 92]); n_in += 1
            for k in range(1, mult): link(first, dd / "train" / cls / f"{prefix}{p.stem}_x{k}.jpg")
        return {"kaynak": len(list(files)), "gece_atilan": n_night, "eklenen": n_in, "carpan": mult}
    stats["temiz/zor(diger)"] = add(sorted((zt / "train").glob("*.jpg")), "diger", "zor_", a.zor_carpan)
    stats["temiz/gercek_kus(kus)"] = add(sorted((zt / "gercek_kus" / "train").glob("*.jpg")), "kus", "gk_", a.kus_carpan)
print(json.dumps(stats, ensure_ascii=False))
import torch, ultralytics
from ultralytics import YOLO
dev = a.device if a.device is not None else (0 if torch.cuda.is_available() else "cpu")
def main():
    m = YOLO(a.model)
    m.train(data=str(dd), epochs=a.epochs, patience=a.patience, imgsz=a.imgsz, batch=a.batch, workers=a.workers, seed=a.seed, deterministic=True, device=dev,
        project=str(run.parent), name=a.ad, exist_ok=True, fliplr=0.5, flipud=0.5, scale=a.scale, label_smoothing=a.label_smoothing, dropout=a.dropout, cos_lr=True, plots=True, verbose=False)
    rec = {"argumanlar": vars(a), "veri_ozeti": stats, "uretim_ozet": json.loads((veri / "uretim_ozet.json").read_text(encoding="utf-8")) if (veri / "uretim_ozet.json").exists() else None,
       "surumler": {"ultralytics": ultralytics.__version__, "torch": torch.__version__, "python": platform.python_version()}, "cihaz": str(dev)}
    (run / "recete.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nbitti. Değerlendirme:\n  python degerlendir.py --agirlik", run / "weights" / "best.pt", "--veri", a.veri, "--zor zor_neg --ad", a.ad, "(gri varyant için --gri ekle)")
if __name__ == "__main__":
    main()
