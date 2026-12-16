# Airwatch iz sınıflandırıcısı: entegrasyon notu

Paket: `classifier.onnx` (model), `classifier.json` (model kartı: sınıf sırası, eşikler, kapsam), `classifier.py` (tek dosya, referans gerçekleme), bu not.
Kaynak onnx modeli: `All_Trained_Classification_Models_and_Reports/onnx/classifier.onnx`. ONNX, .pt ile sayısal olarak doğrulandı (en büyük olasılık farkı ~0).

## Ne yapar, ne yapmaz
Bir izin kırpmalarına bakıp **"dron veya kuş olabilir mi"** konusunda bir ÖNERİ üretir. Kesin hüküm değildir ("bu dron", "bu kuş" demez); model hata yapabilir; **karar her zaman operatöre aittir.**
Sınıflandırıcı otomatik veto/onay için kullanılmaz: çıktı yalnızca operatöre ve asistana ek bilgidir.

## Kullanım (classify_track)
```python
from classifier import IzSiniflandirici, kirp
clf = IzSiniflandirici("classifier.onnx")        # .json kartını yanında arar; kart YOKSA hata verir (ONNX sınıf sırası alfabetiktir: diger, dron, kus; kart bunu düzeltir)
# izin track_points satırlarından (frame, cx, cy, w, h: NORMALİZE merkez-xywh) en çok 9 nokta, iz boyunca eşit aralıklı:
crops = [kirp(frame_bgr, cx, cy, w, h) for (frame_bgr, cx, cy, w, h) in noktalar]      # eğitimdeki kadraj: 1.6x bağlam, 96x96
sonuc = clf.sinifla_iz(crops, sensor="visible")                                         # sensor 'visible' değilse karar verilmez
```
Kare okuma örneği: `iz_etiketle.py` (events.db `track_points` -> video karesi -> `kirp`). Kırpma kadrajı eğitimdekiyle AYNI olmalı; `kirp` dışında bir kırpma kullanmayın.

## Çıktı alanları
| alan | anlam |
|---|---|
| `durum` | `yuksek` (p≥0.9) · `orta` (p≥0.5) · `dusuk` · `degerlendirilemedi` |
| `dron_olasiligi` | kare ortalaması p(dron) (T=1.0); **kalibre olasılık DEĞİL**, yaklaşık düzey; asistana ham sayı vermek yerine `durum` kullanın |
| `kus_benzeri_olasiligi`, `ipucu` | `dron_olabilir` / `kus_benzeri_olabilir` / boş; kuş ipucu zayıftır |
| `kare_sayisi`, `karar_verilen_kare` | verilen / kapsam içi kırpma sayısı |
| `neden` | `degerlendirilemedi` ise: `gece`, `dusuk_kontrast`, `yetersiz_kare` (kapsam içi < 3), `sensor_kapsam_disi`, `kirpma_yok` |
| `uyari` | sabit metin: öneri niteliğindedir, karar operatöre aittir |

## Kapsam (dışında karar verilmez)
Yalnızca **görünür (visible) sensör, gündüz**. Kızılötesi/gece izleri, kontrastı < 40 olan kırpmalar ve 3'ten az kapsam içi kare için `degerlendirilemedi` döner. Bu durumda iz yine operatöre gider; sınıflandırıcı fikir vermez. SLM durumu anlatabilir.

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
- Kuş sınıfı gerçek kuşlarla 20 kırpmada (≈3-4 uçuş) denendi; sonuç yön gösterir, kesin değildir.
- IR sensör desteklenmez (zor klip IR olarak denendi: kapsam dışı davranış).

## Doğrulama özeti (Anti-UAV test sekansları, 8 oturum / 73 sekans; eğitimde hiç görülmedi)
- Kare düzeyi, kontrast ≥ 40: dedektörün bulduğu gerçek dron kırpmalarının %98,6'sı p≥0,9; zor yanlış iz + gerçek kuş kırpmalarının %7,5'i p≥0,9 (n=146). Oturum-kümeli güven aralıkları geniştir.
- İz düzeyi benzetim (aynı sekanstan k kare ortalaması, p≥0,9): k=1 gerçek dron 0,967 / yanlış iz 0,171; k=3: 0,983 / ~0; k=5: 1,0 / 0. Negatif taraf iyimser sınırdır (aynı sekansta farklı nesneler karışabilir; uygun yanlış iz sekansı 26→15→13).
- Bu yüzden `min_kare=3` ve kare ortalaması kullanılır.
