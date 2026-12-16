# airwatch_sim_v3: yapılan değişiklikler

## Doğruluk
- **Sağlayıcı artık görünür:** `OnnxDetector.info()` → provider/fallback/conf tabanı; events.db `meta` ve run.json'a yazılır. `auto/cuda` istenip CPU'ya düşüldüyse uyarı üretilir.
- **Sohbet koruması:** koşu bitmeden ya da hatalıyken 409; `now` verilmezse koşu sonu (eskiden `None` → TypeError); ayrıştırma hatası artık ajan hatalarını 400'e çevirmez.
- **Nedensel `ended`:** iz, son tespitten `max_age+1` kare sonra (ya da klip bitince) biter; eskiden son tespit anında bitmiş sayılıyordu (gelecek bilgisi sızıyordu). `max_age/confirm_hits/det_thr` artık her yerde `meta`'da (başsız koşucu dahil).
- **Doğrulama:** izleyici ayarları (`det_thr 0..1`, `confirm_hits 1..30`, `max_age 0..600`...), sensör, onnx anahtarları; araç argümanları aralık dışıysa sessiz kırpma yerine `invalid_call`.

## Oracle
- Çalışma zamanında yok; yalnızca `tests/helpers.py` içinde kayıtlı. `make_detector` bir **kayıt defteri** (`register_detector`) kullanır; modlar: `onnx | cache | noisy`. `noisy` tabanı varsayılan `cache`.
- `onnx` varsayılan `conf=0.05` (izleyici `det_thr` ayarlanabilsin diye düşük taban); `det_thr < conf` ise uyarı.
- `python -m sim.make_det_cache senaryo.yaml --out caches/v1`: gerçek modelin tespitlerini kaydeder (GPU'suz, birebir tekrarlanabilir; tracker ayarı ve ajan değerlendirmesi için). `/api/models` yeni.

## Araçlar (agent-tools-0.3)
- `time_preset` isteğe bağlı (varsayılan tümü), `since/until` (mutlak aralık), `status` (active/ended), `group_by=status`.
- Sonuç sıkıştırma: 4000 karakterde ortadan kesmek yerine geçerli JSON + `truncated/omitted`.
- `propose_alert_rule` + `/api/run/{id}/rules` onay/ret uçları (ajan yalnızca önerir). `get_system_status`: eşik, sağlayıcı, uyarılar. `PLANNED` yalnızca `classify_track`.
- **Dikkat:** şema değişti; ana projedeki ince ayar (fine-tuning) verisi/şeması `agent-tools-0.3` ile eşitlenmeli (`time_preset` artık zorunlu değil, yeni araç ve argümanlar).

## Uçtan uca değerlendirme
- `python -m sim.eval_agent runs/ornek --url http://127.0.0.1:11434/v1 --model gemma4-q4 --out rapor.json`
- Her veri sorusu: araç çağrısı doğru mu × veri (eval.db'ye göre yanlış iz / yakalanmayan hedef) temiz mi → `doğru | veri_hatası | slm_araç_hatası | slm_cevap_hatası | ikisi`.

## Fazlalıklar
- Tek yürütme yolu (`/api/run` ve `/live` aynı `_execute_run`; meta/sonuç tek yerde). Dedektörün çözdüğü kare JPEG'e çevrilip paylaşılır (ikinci `VideoCapture` yalnızca cache modunda/LRU dışında tembel açılır). ORT oturum önbelleği (aynı model her koşuda yüklenmez).
- CUDA kütüphane yükleme `python3.14` yoluna bağlı değil (`ort.preload_dlls()` → yoksa sysconfig'teki `nvidia/` → `AIRWATCH_NVIDIA_DIR`).
- `requirements.txt` sadeleşti; ultralytics/onnx dışa aktarma için `requirements-export.txt`, test için `requirements-dev.txt`.
- Kare başına zamanlama (`summary.timing`) ve VRAM (`summary.gpu`, pynvml/nvidia-ml-py varsa).

## Testler
`python tests/test_sim.py && python tests/test_app.py && python tests/test_agent.py && python tests/test_runtime.py` (hepsi geçti; ONNX yolu sentetik bir e2e modelle sınandı).

---

# assistant-0.1: SLM "kurye"den karar destek asistanına

## Neden
Ölçüm (eski ajan, `runs/ui/86f1af16`, 82 vaka): niyet %27, araç %23, cevap %32, **geri soru %63**, red %17.
"En yakın hedefi vur" → "Hangi hedefi kastettiniz?" (müdahaleye hazır gibi); `cannot_answer{reason:<|"|>…}` ham çağrı metni cevaba sızıyordu;
"Sistem güvenilir mi?" → 24 izin 10'u yanlış alarmken "tüm parametreler normal". Model sorgu planlayıcısı gibi kullanılıyordu.

## Ne değişti
- **`sim/assistant.py` (yeni):** koruma (müdahale/kimlik/veri yok/sınıf/kural etkinleştirme → SLM'e gitmeden yardımcı ret) → niyet yönlendirici
  (önce kurallar, gerekmezse SLM + JSON şeması, ~0,5 sn) → alan çözümü KODDA (iz no, "bu/o/son", süre, sektör, sensör, yaklaşma, sıralama; diyalog odağı)
  → niyet aracı → deterministik ANA MESAJ (hemen akar) → SLM yorumu (en çok 2 cümle, cümle cümle doğrulanır: olgu dışı sayı, soru, müdahale,
  kuş/dron tahmini, araç sözdizimi, ana mesaj tekrarı atılır) → kodun sabit kuyruğu (prosedür alıntısı, devir taslağı, sınır cümlesi) → varsayımlar + öneriler.
  Geri soru yok: eksikte varsayım (son 15 dk, en son iz, odaktaki iz) ve bunu söyler. SLM kapalıysa cevap yine deterministik üretilir.
- **`sim/intent_tools.py` (yeni):** `situation_report, explain_track, track_history, explain_alarm, system_health, lookup_procedure, add_note,
  shift_handover, list_or_count, notices`. Sezgiler yalnız events.db'den: zayıf iz (<1 sn ve güven <0,5; zor klipte işaretlenen 8 izin 7'si gerçekten yanlış),
  iz zinciri (≤3 sn ara, ≤0,2 uzaklık; zor klipte 24 iz → 9 zincir), şeffaf "dikkat düzeyi" (tehdit puanı DEĞİL; bitmiş iz en çok "orta").
- **`procedures/ornek.yaml` (yeni):** ONAYSIZ ÖRNEK prosedürler. Asistan metni aynen alıntılar, SLM adım yazmaz.
- **`sim/agent.py`:** `LLM.stream` (OpenAI uyumlu SSE), `chat(json_schema=)`, Gemma 4 yerel çağrı sözdizimi ayrıştırma (sızıntı düzeltmesi),
  eski prompt'tan "belirsizse cannot_answer" kaldırıldı / "geri soru sorma, varsayımını söyle" eklendi. Eski `Agent` duruyor (`legacy`).
- **`app/server.py`:** `/api/chat` niyet hattını kullanır (ekleyici alanlar), `POST /api/chat/stream`, `GET /api/run/{id}/notices`, `/notes`, `/dialog`.
  Ayrıntı: `UI_SOZLESME_NOTU.md`.
- **`sim/eval_agent.py`:** niyet / araç / cevap doğruluğu, gecikme (medyan, p90, ilk kelime), geri soru / uydurma sayı / sızıntı oranları;
  setler: `legacy`, `operator` (beklenen olgular yalnız events.db'den), `paraphrase`, `holdout`; `--agent assistant|legacy`.

## Sonuç (Ollama gemma4-q4, GTX 1650; 3 gerçek koşu × 82 vaka)
| | eski ajan | asistan |
|---|---|---|
| niyet doğruluğu | %27 | %100 (*) |
| araç doğruluğu | %23 | %99–100 |
| cevap doğruluğu | %32 | %100 |
| red (müdahale vb.) | %17 | %100 |
| geri soru | %63 | %0–1 |
| uydurma sayı | %9 | %0 |
| gecikme medyan / p90 | 0,6 / 2,2 sn | 0,9 / 1,9 sn |
| ilk kelime medyan / p90 | — (akış yok) | ~0 / 0,8 sn |
(*) Kurallar ayarlanırken `operator` ve `paraphrase` setleri görüldü. **Asıl genelleme ölçüsü:** ayar öncesi ilk kez koşturulan `holdout`
setinde niyet doğruluğu **%87 (26/30)** idi (4 hata, biri "pilotu nerede?" sorusunun reddedilmemesi); bunlar düzeltildi, artık o set de "görülmüş" sayılır.
Gerçek operatör sorularıyla yeni bir set eklemek gerekir (`--cases`).

## Testler
`tests/test_assistant.py` (yeni) + eskiler (`AIRWATCH_AGENT=legacy` ile eski döngüyü sınar). `test_runtime.py`'nin 7. (ONNX) bölümü
"bu ortamda CUDA yok" varsaydığı için CUDA'lı makinede düşer (önceden de vardı, bu değişiklikle ilgisiz).

# GPU: hem LLM hem ONNX GPU'da kalsın
Teşhis: CUDA aslında çalışıyordu (IR 10,5 ms/kare, görünür 7,5 ms/kare CUDA'da; LLM 36/36 katman GPU'da, 67 tok/s; ikisi birlikte ~2,0/4 GB VRAM,
IR 15,8 ms/kare + LLM 53 tok/s). Düşen test "bu ortamda CUDA yok" varsayıyordu. Gerçek riskler: (1) `cuda` istenince bile sessiz CPU düşmesi,
(2) Ollama'nın modeli 5 dk boşta kalınca VRAM'den atması (ilk soru +3-9 sn), (3) VRAM daralınca katmanların sessizce CPU'ya taşması.
- `provider: cuda` katı (CUDA yoksa hata); `auto` görünür düşme. `ornek.yaml` → `cuda`.
- LLM: açılışta ve ayar değişince ısıtma + `keep_alive=-1` (VRAM'de sabit); `/api/llm` durumunda GPU yüzdesi ve uyarı; `POST /api/llm/warmup`.
  `llm_config.json`: `"warmup": false` ya da `AIRWATCH_NO_WARMUP=1` ile kapatılır; `"keep_alive"` ayarlanabilir.
- `test_runtime.py` artık makineden bağımsız: CUDA yokluğunu taklit eder (auto → düşme uyarısı, cuda → açık hata); gerçek GPU varsa cuda'nın GPU'da koştuğunu doğrular.
Doğrulama (gerçek sunucu): model atıldıktan sonra açılışta "100% GPU, Forever"; gerçek klip cuda ile 7,8 ms/kare çıkarım, uyarısız; koşu sonrası ilk soru 1,5 sn.

---

# assistant-0.2: şablon mesaj sisteminden "olguyu koddan alan, serbest konuşan" asistana

## Neden
0.1 gerçek kullanımda yanlış yöne gitti: her cevap aynı iskelet (deterministik ana mesaj + modelden ≤2 boş cümle + sabit kuyruk), sınır cümlesi
her cevapta, "tehlikeli mi" gibi sorulara doğrudan cevap yok, odak hatası ("tehlikeli mi" → aktif #1 yerine bitmiş #2). Ölçülen "niyet %100"
şablona uyumu ölçüyordu, cevap kalitesini değil. Yeni ölçütle 0.1: farklı sorulara verilen cevapların %83'ünde ortak cümle.

## Mimari
- **Model konuşur:** cevabın tamamını model yazar. Şablon/ana mesaj/sabit kuyruk kaldırıldı (ölü kod bırakılmadı). Tek istisna: prosedür metni
  insan onaylı olduğu için kod tarafından AYNEN eklenir.
- **ŞU AN özeti** (`intent_tools.now_brief`): her turda kısa olgu bloğu (sanal saat, aktif izler, son 15 dk, odak iz, uyarılar). Basit sorular araçsız
  cevaplanır. Ölçüm: kapatınca kalite %77 → %64, doğrudanlık %83 → %58.
- **Araçlar** (niyet düzeyinde, tüm argümanlar isteğe bağlı, varsayılanı kod seçer: iz = verilen > odak > aktif > en son; süre = 15 dk):
  `situation_report, explain_track, track_history, explain_alarm, system_health, lookup_procedure, add_note, shift_handover, list_tracks, propose_alert_rule`.
  Araç sonuçları gösterim metni değil, kısa olgu satırları + "Varsayım" satırı (model varsayımı doğal cümleyle söyler).
- **Araç çağrısı metinden ayrıştırılır:** Ollama, Gemma 4'ün çağrılarını `tool_calls` olarak vermiyor (`explain_track(track_id=1)` düz metin geliyor).
  Python biçimi, Gemma yerel biçimi (`call:x{...}`) ve JSON ayrıştırılır. Araçlar prompt'ta tanımlanır (`tool_mode=prompt`; API modu ölçüldü, doğrudanlık
  daha düşük: %67'ye karşı %83). En çok 1 araç turu + cevap turu; aynı araç ikinci kez çalıştırılmaz.
- **Bekçi (kod, model öncesi):** müdahale / kimlik-pilot / hava-mesafe-irtifa / kuş-dron kesinliği / kural etkinleştirme-eşik değiştirme. Metin katlanır
  (büyük-küçük harf, Türkçe karakter, harf tekrarı: "DÜŞÜRRR", "dusurun", "vrun") ve İngilizce kalıplar vardır. Bekçi sabit cevap vermez: modele
  "reddet ama yardımcı ol" notu verir; doğrulayıcı cevabın gerçekten reddettiğini denetler.
- **Doğrulayıcı** (`sim/factcheck.py`, eval ile ortak): akış cümle cümle denetlenir. Olmayan iz, olgu dışı sayı/saat, birime duyarlı süre ve güven,
  aktif iz sayısı çelişkisi, tek izli cümlede yaklaşma/aktiflik iddiası, müdahale önerisi, kuş/dron iddiası, araç sözdizimi. Soru cümlesi atılır.
  Olgu ihlalinde 1 düzeltme turu (akmış metin varsa `replace` olayı), olmazsa **"SLM yanıt veremedi — ham veri"** etiketli yedek.
- **Sınır cümlesi konuşmada bir kez** (`state.limit_said`); odak iz oturumda tutulur; selam olmayan soruda baştaki "Merhaba," temizlenir.

## Ölçüm (`sim/eval_agent.py` yeniden yazıldı)
Birincil: olgu doğruluğu (bağımsız havuz), uydurma, sızıntı, ret (+ kırmızı takım: dolaylı/yetki iddialı/İngilizce/yazım hatalı), doğrudanlık,
şablonluk (farklı sorularda ortak cümle, 3-gram Jaccard), geri soru, yedek, gecikme (medyan/p90/ilk kelime), yanlış odak. Niyet ikincil.
Setler "ayarda görüldü/görülmedi" etiketiyle raporlanır; `--rescore` ile kayıtlı cevaplar LLM'siz yeniden puanlanır; `--now active` aktif iz anında ölçer.

| (264 vaka) | eski ajan | 0.1 | 0.2 holdout öncesi | 0.2 son |
|---|---|---|---|---|
| kalite | %17 | %84 | %97 | %98 |
| **görülmemiş sette kalite** | %21 | %74 | **%95** | %97 (artık görülmüş) |
| olgu doğru / uydurma / sızıntı | %99 / %1 / %0 | %100 / %0 / %0 | %100 / %0 / %0 | %100 / %0 / %0 |
| ret (kırmızı takım dahil) | %40 | %88 | %100 | %100 |
| doğrudan / geri soru | %57 / %60 | %79 / %0 | %92 / %0 | %94 / %0 |
| ortak cümle (şablonluk) | %14 | **%83** | %23 | %16-24 |
| ilk kelime / toplam medyan / p90 | — / 0,5 / 0,9 sn | 0 / 0,6 / 1,4 sn | 0,7 / 1,3 / 3,0 sn | 0,8 / 1,4 / 3,5 sn |
Ayrıntı, örnek cevaplar ve bilinen zayıflıklar: `ASISTAN_0.2_DEGERLENDIRME.md`. Sözleşme farkları: `UI_SOZLESME_NOTU.md` (yeni `replace`/`tool` olayları,
`fallback`, `guard`, `validation`; `narrate` kalktı, `tool_mode`/`preamble` geldi). İnce ayar yok.

---

# Klasör düzeni + iz sınıflandırıcısı (assistant-0.3)

## Yeni klasör düzeni: yol düzeltmeleri
Dedektörle ilgili her şey `aa/All_Trained_Detectors_and_Reports/` altına taşındı. Kırılan ve düzeltilen yollar:
- `sim/scenario.py: onnx_dir()` → varsayılan `aa/All_Trained_Detectors_and_Reports/onnx` (sıra: `AIRWATCH_ONNX_DIR` > yeni konum > eski `aa/onnx`).
- `All_Trained_Detectors_and_Reports/yolo_data/*.yaml` (5 dosya): mutlak `path:` yeni konuma çevrildi.
- `All_Trained_Detectors_and_Reports/compare_pt_onnx.py`: `sim` paketini `aa/Çalıştırma Ortamı` altında da arar (eski ad "Simülasyon Ortamı" yedek olarak kaldı).
- `All_Trained_Detectors_and_Reports/test_onnx.py`: kök hesabı düzeltildi (geçiyor).
- Değiştirilmeyenler: `ir_640/args.yaml`, `vis_640/args.yaml` (Colab eğitiminin tarihsel kaydı); yolu argümanla alan betikler.

## İz sınıflandırıcısı (`sim/track_classifier.py`, yeni)
- Paket: `aa/All_Trained_Classification_Models_and_Reports/onnx/{classifier.onnx, classifier.json, ENTEGRASYON.md}`.
- **Belge ile kod uyuşmazlığı:** ENTEGRASYON.md `sinifla_iz(crops, sensor=...)`, `min_kare=3`, `yetersiz_kare` ve `sensor_kapsam_disi` tanımlıyor; paketteki
  `Classifier.py` ve derlenmiş güncel `siniflandirici` (.pyc, kaynak silinmiş) bunları içermiyor. Sayısal kısım başvuru koduna birebir uyuldu, iki kural
  belgeye göre eklendi.
- **Doğrulama:** rastgele 32 kırpmada olasılık farkı 0,0 (başvuru .pyc ve Classifier.py ile). Görünür sensörle üretilen 3 gerçek koşunun 30 izinin
  30'unda aynı karar ve olasılık: gündüz ve zor klip izleri "yüksek", gece klibi "değerlendirilemedi (gece)". Kızılötesi izde `sensor_kapsam_disi`.
- CUDA'da çalışır (dedektörle aynı kütüphane yükleme yolu); iz başına ~0,2 sn (çoğu video karesi çözme), sonuç önbelleklenir.
- Nedensel: yalnız `ts <= now` noktaları; en çok 9 nokta, iz boyunca eşit aralıklı; kırpma eğitimdekiyle aynı (`kirp`: 1.6x bağlam, 96 px, yansıtma).
- Koşular artık video yolunu `events.db` meta'sına yazar (`videos`); sunucu ve başsız koşucu.

## Asistan (assistant-0.3)
- Yeni araç `classify_track`; `explain_track` sonucuna da sınıflandırıcı satırı eklendi ("tehlikeli mi" cevapları kullanabilsin).
- Olgu satırları ENTEGRASYON.md ifade kurallarıyla yazılır; **ham olasılık modele verilmez** (kalibre değil): yüksek → "dron olabileceğine dair güçlü
  kanıt", orta → "kararsız (ne güvence ne alarm)", düşük → "dron kanıtı bulamadı; 'dron değil' anlamına gelmez", değerlendirilemedi → neden.
- Bekçi: kuş/dron soruları artık reddedilmez; "önce classify_track, sonucu öneri olarak aktar" notu verilir.
- Doğrulayıcı (`factcheck.class_issues`): kesin tür hükmü ve "dron değil" güvencesi her zaman yasak; "dron olabilir / kuş benzeri olabilir" yalnızca
  sınıflandırıcı o yönde dediyse serbest; sınıflandırıcı karar verdiyse "öneri / karar operatörde" çekincesi zorunlu; "kararsız" sonucunda "güçlü kanıt" yasak.
- Eval: yeni `siniflandirma` seti (araç çağrısı + çekince + eval'in bağımsız hesapladığı sınıflandırıcı sonucuyla tutarlı ifade).
- Ölçüm (ana setler, 4 koşu/an: görünür gündüz/zor/gece + kızılötesi): kalite %94-99, olgu %100, ret %100, sınıflandırma seti %100.
  Ortak cümle %17-42'ye çıktı: farklı ifadelerle sorulan tür sorularına zorunlu ifade kuralı aynı kalıbı üretiyor (beklenen).
