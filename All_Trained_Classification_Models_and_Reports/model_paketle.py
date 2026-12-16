"""Nihai modeli entegrasyon paketine çevirir: ONNX + model kartı (.json) ve .pt'ye karşı sayısal doğrulama.
  python model_paketle.py --agirlik egitim_calisma/gri_v2/weights/best.pt --cikti model/airwatch_cls_v1 [--gri] [--T 1.0] [--yuksek 0.9] [--orta 0.5]
Yazar: <cikti>.onnx, <cikti>.json (sınıf sırası, gri, T, eşikler, kapsam kuralları, sürümler). Sonra `siniflandirici.IzSiniflandirici("<cikti>.onnx")` bu kartı okur.
T / eşikler: kalibrasyon_oylama.py raporundan (val'de bulunan T). Kart, hangi değerlerin kullanıldığını kayıt altına alır."""
import argparse, json, platform, shutil, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
ap = argparse.ArgumentParser(); ap.add_argument("--agirlik", required=True); ap.add_argument("--cikti", required=True); ap.add_argument("--gri", action="store_true")
ap.add_argument("--T", type=float, default=1.0); ap.add_argument("--yuksek", type=float, default=0.9); ap.add_argument("--orta", type=float, default=0.5)
ap.add_argument("--kontrast-esik", type=float, default=40); ap.add_argument("--gece-esik", type=float, default=40); ap.add_argument("--max-kare", type=int, default=9); ap.add_argument("--min-kare", type=int, default=3); ap.add_argument("--imgsz", type=int, default=96)
ap.add_argument("--not", dest="notu", default="")
a = ap.parse_args(); out = Path(a.cikti); out.parent.mkdir(parents=True, exist_ok=True)
from ultralytics import YOLO
import ultralytics, onnxruntime
m = YOLO(a.agirlik); names = {v: k for k, v in m.names.items()}; siniflar = [c for c in ("dron", "kus", "diger") if c in names]
assert siniflar == ["dron", "kus", "diger"], m.names
src = Path(m.export(format="onnx", imgsz=a.imgsz, simplify=True, dynamic=False, opset=17)); shutil.copy(src, out.with_suffix(".onnx"))
kart = {"siniflar": siniflar, "sinif_indeks_pt": [names[c] for c in siniflar], "gri": bool(a.gri), "T": a.T, "yuksek": a.yuksek, "orta": a.orta, "kontrast_esik": a.kontrast_esik, "gece_esik": a.gece_esik,
        "max_kare": a.max_kare, "min_kare": a.min_kare, "imgsz": a.imgsz, "kirpma": {"baglam_carpani": 1.6, "boyut": 96, "kenar": "yansitma"}, "kapsam": "yalniz gorunur (visible) sensor, gunduz; gece, IR, dusuk kontrast ve < min_kare kapsam ici kare icin karar verilmez",
        "kaynak_agirlik": str(a.agirlik), "not": a.notu or "Oneri niteligindedir; karar operatore aittir.", "surumler": {"ultralytics": ultralytics.__version__, "onnxruntime": onnxruntime.__version__, "python": platform.python_version()}}
out.with_suffix(".json").write_text(json.dumps(kart, ensure_ascii=False, indent=1), encoding="utf-8")
# doğrulama: aynı rastgele kırpmalarda .pt ve .onnx olasılıkları
from siniflandirici import IzSiniflandirici
rg = np.random.RandomState(0); crops = [np.clip(rg.normal(rg.randint(60, 200), rg.randint(5, 40), (a.imgsz, a.imgsz, 3)), 0, 255).astype(np.uint8) for _ in range(32)]
A = IzSiniflandirici(a.agirlik, gri=a.gri, T=1.0)._prob(crops); B = IzSiniflandirici(str(out.with_suffix(".onnx")), gri=a.gri, T=1.0)._prob(crops)
print(f"doğrulama: en büyük mutlak fark {float(np.abs(A - B).max()):.5f}; aynı argmax {float((A.argmax(1) == B.argmax(1)).mean()):.3f}")
assert float(np.abs(A - B).max()) < 5e-3, "ONNX .pt ile uyuşmuyor"
shutil.copy(Path(__file__).resolve().parent / "siniflandirici.py", out.parent / "siniflandirici.py")
ad = out.name
(out.parent / "ENTEGRASYON.md").write_text(f"""# Airwatch iz sınıflandırıcısı: entegrasyon notu

Paket: `{ad}.onnx` (model), `{ad}.json` (model kartı: sınıf sırası, eşikler, kapsam), `siniflandirici.py` (tek dosya, referans gerçekleme), bu not.
Kaynak ağırlık: `{a.agirlik}`. ONNX, .pt ile sayısal olarak doğrulandı (en büyük olasılık farkı ~0).

## Ne yapar, ne yapmaz
Bir izin kırpmalarına bakıp **"dron olabilir mi"** konusunda bir ÖNERİ üretir. Kesin hüküm değildir ("bu dron", "bu kuş" demez); model hata yapabilir; **karar her zaman operatöre aittir.**
Sınıflandırıcı otomatik veto/onay için kullanılmaz: çıktı yalnızca operatöre ve asistana ek bilgidir.

## Kullanım (classify_track)
```python
from siniflandirici import IzSiniflandirici, kirp
clf = IzSiniflandirici("{ad}.onnx")        # .json kartını yanında arar; kart YOKSA hata verir (ONNX sınıf sırası alfabetiktir: diger, dron, kus; kart bunu düzeltir)
# izin track_points satırlarından (frame, cx, cy, w, h: NORMALİZE merkez-xywh) en çok 9 nokta, iz boyunca eşit aralıklı:
crops = [kirp(frame_bgr, cx, cy, w, h) for (frame_bgr, cx, cy, w, h) in noktalar]      # eğitimdeki kadraj: 1.6x bağlam, 96x96
sonuc = clf.sinifla_iz(crops, sensor="visible")                                         # sensor 'visible' değilse karar verilmez
```
Kare okuma örneği: `iz_etiketle.py` (events.db `track_points` -> video karesi -> `kirp`). Kırpma kadrajı eğitimdekiyle AYNI olmalı; `kirp` dışında bir kırpma kullanmayın.

## Çıktı alanları
| alan | anlam |
|---|---|
| `durum` | `yuksek` (p≥{a.yuksek}) · `orta` (p≥{a.orta}) · `dusuk` · `degerlendirilemedi` |
| `dron_olasiligi` | kare ortalaması p(dron) (T={a.T}); **kalibre olasılık DEĞİL**, yaklaşık düzey; asistana ham sayı vermek yerine `durum` kullanın |
| `kus_benzeri_olasiligi`, `ipucu` | `dron_olabilir` / `kus_benzeri_olabilir` / boş; kuş ipucu zayıftır |
| `kare_sayisi`, `karar_verilen_kare` | verilen / kapsam içi kırpma sayısı |
| `neden` | `degerlendirilemedi` ise: `gece`, `dusuk_kontrast`, `yetersiz_kare` (kapsam içi < {a.min_kare}), `sensor_kapsam_disi`, `kirpma_yok` |
| `uyari` | sabit metin: öneri niteliğindedir, karar operatöre aittir |

## Kapsam (dışında karar verilmez)
Yalnızca **görünür (visible) sensör, gündüz**. Kızılötesi/gece izleri, kontrastı < {a.kontrast_esik:g} olan kırpmalar ve {a.min_kare}'ten az kapsam içi kare için `degerlendirilemedi` döner. Bu durumda iz yine operatöre gider; sınıflandırıcı fikir vermez.

## Asistanın (SLM) ifade kuralları
- `yuksek`: "sınıflandırıcı bu izde dron olabileceğine dair güçlü kanıt buldu; karar sizin." (kesin dil yok)
- `orta`: "sınıflandırıcı kararsız." (bu bantta kırpmaların çoğu gerçekte dron değildi; bunu güvence ya da alarm gibi sunmayın)
- `dusuk`: "sınıflandırıcı bu izde dron kanıtı bulamadı" — **"dron değil" ya da güvence olarak ASLA sunulmaz**; yanılabilir (özellikle silik, sisli, küçük hedeflerde).
- `degerlendirilemedi`: nedenini söyleyin (gece/IR/düşük kontrast/yetersiz kare); "fikrim yok" anlamındadır.
- `ipucu = kus_benzeri_olabilir` ise en fazla "kuş benzeri olabilir" denir. Kuş tanıma gerçek kuşlarla çok az örnekte denendi.
- Her yanıtta/öneride: sınıflandırıcı bir öneridir, karar operatöre aittir. Ham olasılığı kesinlik gibi aktarmayın.

## Bilinen sınırlar (dürüst liste)
- Düşük kontrastlı, sisli sahnelerde (ör. 20190925_134301 oturumu) ve küçük silik hedeflerde dronları kaçırır; çekimser kural bunu kısmen kapatır.
- Akşam/alacakaranlık ve LED'li dronlar eğitimde yoktu; bazen "kuş benzeri" çıkabilir.
- Statik nesneler (çatı cisimleri, direkler) ve ekran yazısı (OSD) kırpma düzeyinde dron gibi görünebilir: bunlar izleyici işidir (hareketsizlik, sabit bölge maskesi), sınıflandırıcı tek başına çözemez.
- Kalibrasyon yok (T={a.T}): olasılıklar özellikle 0,9 üstünde hafif aşırı güvenlidir (test: ~%95 isabet). Eşikler önceden sabitlendi ({a.yuksek}/{a.orta}), test'e bakarak ayarlanmadı.
- Kuş sınıfı gerçek kuşlarla 20 kırpmada (≈3-4 uçuş) denendi; sonuç yön gösterir, kesin değildir.
- IR sensör desteklenmez (zor klip IR olarak denendi: kapsam dışı davranış).

## Doğrulama özeti (gri_v2, Anti-UAV test sekansları, 8 oturum / 73 sekans; eğitimde hiç görülmedi)
- Kare düzeyi, kontrast ≥ 40: dedektörün bulduğu gerçek dron kırpmalarının %98,6'sı p≥0,9; zor yanlış iz + gerçek kuş kırpmalarının %7,5'i p≥0,9 (n=146). Oturum-kümeli güven aralıkları geniştir.
- İz düzeyi benzetim (aynı sekanstan k kare ortalaması, p≥0,9): k=1 gerçek dron 0,967 / yanlış iz 0,171; k=3: 0,983 / ~0; k=5: 1,0 / 0. Negatif taraf iyimser sınırdır (aynı sekansta farklı nesneler karışabilir; uygun yanlış iz sekansı 26→15→13).
- Bu yüzden `min_kare={a.min_kare}` ve kare ortalaması kullanılır.
""", encoding="utf-8")
print("yazıldı:", out.with_suffix(".onnx"), out.with_suffix(".json"), out.parent / "siniflandirici.py", out.parent / "ENTEGRASYON.md")
