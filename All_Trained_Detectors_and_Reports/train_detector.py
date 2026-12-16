#!/usr/bin/env python3
"""UAV tespiti eğitimi (Ultralytics YOLO26). Colab ve yerel makinede aynı komut.

COLAB İÇİN (Drive'dan doğrudan okumak çok yavaş: zip'i yerel diske aç):
  from google.colab import drive; drive.mount('/content/drive')
  !cp /content/drive/MyDrive/yolo_data.zip /content/ && unzip -q /content/yolo_data.zip -d /content
  !pip install -q ultralytics
  !python train_detector.py --root /content/yolo_data --mod infrared --model yolo26n.pt \\
        --project /content/drive/MyDrive/runs --name ir_n_640
Oturum kesilirse AYNI komuta --resume ekle (son kontrol noktasından devam eder).

NOT: Eğitim sırasındaki 'val' = oturum bazlı doğrulama oturumları (test DEĞİL). Test'e sadece eval_detector.py ile,
     model seçimi bittikten sonra dokun. --final: train+val birlikte eğitir (val sadece izleme amaçlı).
Önce ne olacağını görmek için: --dry-run (ultralytics gerekmez).
"""
import argparse
import json
from pathlib import Path


def build_yaml(root, mod, final):
    base = (Path(root) / mod).resolve()
    train = "[images/train, images/val]" if final else "images/train"
    note = "# final: val train ile örtüşür; sadece izleme, DEĞERLENDİRME DEĞİL\n" if final else ""
    text = f"{note}path: {base}\ntrain: {train}\nval: images/val\ntest: images/test\nnames:\n  0: uav\n"
    out = Path(root) / f"train_{mod}{'_final' if final else ''}.yaml"
    return out, text


def find_last(project, name):
    """Ultralytics bazen koşu klasörünü numaralandırır (ad2, ad3) ya da proje yolunu iç içe açar: en yeni last.pt'yi bul."""
    c = list(Path(project).glob(f"**/{name}*/weights/last.pt"))
    return max(c, key=lambda p: p.stat().st_mtime) if c else None


def build_args(a):
    gray = a.mod == "infrared"
    return dict(
        epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=a.device,
        project=a.project, name=a.name, seed=a.seed, patience=a.patience, amp=not a.no_amp, cache=a.cache or False,
        fraction=a.fraction,
        close_mosaic=10, mosaic=1.0, fliplr=0.5, flipud=0.0, degrees=0.0, scale=a.scale,
        hsv_h=0.0 if gray else 0.015, hsv_s=0.0 if gray else 0.7, hsv_v=0.4, plots=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="prepare_yolo.py çıktı klasörü (içinde infrared/ visible/)")
    ap.add_argument("--mod", choices=["infrared", "visible"], required=True)
    ap.add_argument("--model", default="yolo26n.pt", help="yolo26n.pt / yolo26s.pt ... (COCO önceden eğitilmiş)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16, help="-1: otomatik (VRAM'in ~%%60'ı)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default=None)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--scale", type=float, default=0.4, help="ölçek augmentasyonu; küçük hedefte fazla büyütmeyin")
    ap.add_argument("--cache", choices=["ram", "disk"], default=None)
    ap.add_argument("--fraction", type=float, default=1.0, help="eğitim verisinin oranı: süre ölçmek için 0.1 ile 1 epoch dene")
    ap.add_argument("--no-amp", action="store_true", help="GTX 16xx'te NaN/kararsızlık olursa")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    yaml_path, yaml_text = build_yaml(a.root, a.mod, a.final)
    kw = build_args(a)
    if a.dry_run:
        print("# yaml ->", yaml_path, "\n" + yaml_text)
        print("# model:", a.model, "| resume:", a.resume)
        print(json.dumps(kw, indent=2, default=str))
        return
    yaml_path.write_text(yaml_text)

    from ultralytics import YOLO  # geç içe aktarma: --dry-run torch istemez
    if a.resume:
        last = find_last(a.project, a.name)
        if last is None:
            raise SystemExit(f"Devam edilecek kontrol noktası bulunamadı: {a.project}/**/{a.name}*/weights/last.pt")
        print("Devam edilen:", last)
        m = YOLO(str(last))
        m.train(resume=True)
    else:
        if (Path(a.project) / a.name).exists():
            print(f"UYARI: {Path(a.project) / a.name} zaten var; Ultralytics adı numaralandırabilir (--resume için yolu kontrol et).")
        m = YOLO(a.model)
        m.train(data=str(yaml_path), **kw)
    sd = getattr(getattr(m, "trainer", None), "save_dir", None)
    print("En iyi ağırlık:", (Path(sd) / "weights" / "best.pt") if sd else "(Ultralytics'in 'Results saved to' satırına bak)")


if __name__ == "__main__":
    main()
