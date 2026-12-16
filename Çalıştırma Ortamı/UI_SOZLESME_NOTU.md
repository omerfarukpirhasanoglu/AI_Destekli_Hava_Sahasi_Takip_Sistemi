# Arayüz sözleşmesi (index.html / dashboard.html'e DOKUNULMADI)

Sunucu, mevcut uç noktaları ve alan adlarını korur; yeni alanlar **eklemelidir**, hiçbiri zorunlu değil.
Senin arayüzünde yapman gerekenler (sırayla önem):

1. **Oracle'ı kaldır.** `buildCfg()` içindeki `opt(['oracle','noisy','cache'])` → `opt(['onnx','cache','noisy'])`
   (ya da `GET /api/models` → `detector_modes`). `pickScn()` içindeki `s.detector.mode||'oracle'` → `||'onnx'`.
   `mode:"oracle"` gönderirsen sunucu **400 "bilinmeyen dedektör modu"** döner. Boş mod (`""`) senaryodaki değere düşer.
2. **Uyarıları göster.** `/api/run` ve `/api/run/live` yanıtı (ve SSE `complete` olayı) artık şunları taşır:
   `warnings: [str]`, `detector: {model, provider: "cpu"|"cuda", requested_provider, fallback: bool, fallback_reason, conf_floor, iou, imgsz}`.
   `fallback:true` → "CUDA istendi ama CPU kullanılıyor" rozeti göster. `det_thr < conf_floor` ise uyarı metni hazır gelir.
3. **Eşik kaydırıcısı:** `det_thr` alt sınırı `detector.conf_floor` olmalı (altı etkisizdir). Sınırlar: `GET /api/models` → `tracker_limits`
   (`det_thr 0..1`, `confirm_hits 1..30`, `max_age 0..600`). Sınır dışı değer **400** döner (eskiden sessizce kabul edilirdi).
4. **Sohbet 409:** koşu bitmeden `/api/chat` **409** döner (`detail` metni Türkçe, doğrudan gösterilebilir). `now` göndermezsen koşu sonu kullanılır.
5. **Zamanlama / GPU (isteğe bağlı):** `summary.timing = {frames, det_ms_mean, det_ms_p95, infer_ms_mean}`, `summary.gpu = {name, mem_used_mb, mem_total_mb} | null`.
6. **Kural önerileri (yeni, isteğe bağlı):** ajan `propose_alert_rule` çağırırsa `trace[i].result = {status:"pending_approval", rule, matches_so_far, rule_id}`.
   Operatör: `GET /api/run/{run}/rules`, `POST /api/run/{run}/rules/{id}/approve`, `.../reject`. Ajan kural etkinleştiremez; yalnızca öneri.
7. **dashboard.html:** `GET /api/dashboard` aynı alanlar + `rules: {pending, approved, rejected}`, `gpu`. `tools` listesinde artık 7 gerçek araç,
   `planned` yalnızca `classify_track`. `schemas.tools = "agent-tools-0.3"`.

Değişmeyenler: `/api/scenarios`, `/api/run` gövdesi, `/api/frame/{run}/{i}.jpg`, `/api/run/{id}/events` (SSE), `DELETE /api/run/{id}`, `/api/llm`.

---

# Asistan (assistant-0.1) eklemeleri — hepsi EKLEYİCİ, mevcut alanlar aynen duruyor

Varsayılan ajan artık niyet hattıdır (`AIRWATCH_AGENT=legacy` ya da `llm_config.json` içinde `"agent": "legacy"` ile eski araç döngüsüne dönülür).
`/api/chat` yanıtındaki eski alanlar (`answer, trace, rounds, latency_ms, llm_ms, tokens, error`) aynen var; `trace[i] = {tool, args, result, ms}` biçimi aynı.

## `/api/chat` isteği — yeni isteğe bağlı alan
- `session: str = "default"`: diyalog durumu (odaktaki iz, son bakış zamanı) bu anahtarla sunucuda tutulur. Göndermezsen her şey "default" oturumuna gider.
  "Bu iz", "o", "sonuncusu" gibi göndermeler buradan çözülür; `history` yine gönderilebilir (yedek olarak son asistan mesajındaki `#N` okunur).

## `/api/chat` yanıtı — yeni alanlar
| alan | tip | anlamı / arayüzde kullanımı |
|---|---|---|
| `intent` | str | durum, iz_anlat, gecmis, alarm_nedeni, guvenilirlik, ne_yapmali, liste_sayim, kural, not, devir, red, sohbet |
| `intent_source` | str | koruma (müdahale reddi, SLM'siz) · kural · slm · slm>durum · yedek |
| `focus_track` | int\|null | odaktaki iz: haritada/listede vurgula |
| `headline` | str\|null | **0.2:** model cevabının ilk cümlesi (yedekte `null`); artık ayrı bir şablon cümle değildir |
| `assumptions` | [str] | asistanın yaptığı varsayımlar ("Son 15 dakikaya baktım…"); cevapta parantez içinde de geçer, istersen ayrı rozet yap |
| `suggestions` | [{label, message}] | **cevap altı takip düğmeleri**: tıklanınca `message`'ı yeni soru olarak gönder |
| `facts` | [str] | SLM'e verilen olgular (hata ayıklama/şeffaflık; göstermek zorunlu değil) |
| `tail` | str\|null | cevabın koddan gelen sabit kuyruğu (prosedür alıntısı, devir taslağı, sınır cümlesi); `answer` içinde zaten var |
| `data` | obje | niyete özel küçük veri (ör. `iz_anlat`: `level, plus, minus, chain`; `devir`: `draft` satırları) |
| `ttft_ms` | sayı | ilk kelime süresi |
| `llm_error` | str\|null | SLM'e ulaşılamadıysa: cevap yine deterministik olarak üretildi; "SLM kapalı, yorum yok" rozeti göster |
| `version` | str | "assistant-0.1" |

`trace` artık niyet araçlarını da içerir: `situation_report, explain_track, track_history, explain_alarm, system_health, lookup_procedure, add_note, shift_handover`
(+ altta okunan eski araçlar: `get_track_details, get_system_status, count_tracks, query_tracks, propose_alert_rule, cannot_answer`).
`propose_alert_rule` için `trace[i].result.rule_id` eskisi gibi doldurulur (kural yine yalnız ÖNERİ; onay `/rules/{id}/approve`).

## YENİ `POST /api/chat/stream` (SSE) — gövde `/api/chat` ile aynı
Olaylar (`data: {json}\n\n`):
1. `{"type":"meta", intent, guard, focus_track, assumptions, suggestions, headline}` → hemen gelir. **0.2:** niyet baştan bilinmez; `intent` yalnız bekçi devredeyse `"red"`, aksi halde `null`; öneriler `done`'da gelir.
2. **0.2:** `{"type":"tool", "name": "explain_track"}` → model bir araç çağırıyor ("bakıyorum…" göstergesi için; isteğe bağlı).
3. `{"type":"token", "text": "..."}` → sırayla ekle. 0.2'de metnin tamamını model yazar; her cümle akıtılmadan önce doğrulanır.
4. **0.2 YENİ:** `{"type":"replace", "answer": "..."}` → doğrulayıcı akmış bir cevapta sonradan sorun bulursa (olmayan iz, olgu dışı sayı vb.)
   düzeltilmiş cevabın TAMAMI gelir: ekrandaki metni bununla **değiştir** (ekleme değil). Seyrek olur; gelmezse token birleşimi nihai metindir.
5. `{"type":"done", ...}` → `/api/chat` yanıtının aynısı (tüm alanlar). `answer` == (son `replace` varsa o, yoksa token'ların birleşimi).
4. Hata: `{"type":"error","message":...}`. Koşu yok/bitmedi → akış açılmadan 404/409 (eskisi gibi).
Eski ajan modunda yalnız `done` gelir.

## YENİ `GET /api/run/{id}/notices?now=...&since=...` — proaktif bildirimler (deterministik, SLM yok)
`{"now", "since", "notices": [{ts, kind, level, track_id, text, suggestions}]}`; `kind`: `new_track | approaching | long_track | system`, `level`: `bilgi | dikkat`.
Sanal saat ilerledikçe `since=<önceki now>` ile yokla; aralık `(since, now]`. Nedenseldir (now sonrası bilinmez). `since` yoksa en baştan + sistem uyarıları.
Koşu bitmeden 409 (sohbetle aynı kural).

## YENİ `GET /api/run/{id}/notes` → `{"notes": [{id, track_id, label, text, sim_ts, created_at, by}]}`
Operatör "bu izi şüpheli olarak işaretle / not al: …" dediğinde asistan onay beklemeden not düşer (koşu klasöründe `notes.json`). Devir taslağında görünür.

## YENİ `GET /api/run/{id}/dialog?session=` ve `DELETE /api/run/{id}/dialog?session=`
Diyalog durumunu göster / sıfırla ("yeni konu" düğmesi için). `state = {focus_track, last_now, last_intent}`.

## `/api/dashboard` — yeni alanlar
`agent_mode`, `intents`, `schemas.assistant`; `tools[i].kind = "low_level" | "intent"` (niyet araçları da listede, çağrı sayılarıyla);
`chat_log[i].intent`, `chat_log[i].ttft_ms`.

## `llm_config.json` — yeni isteğe bağlı anahtarlar
`"agent": "assistant" | "legacy"`. **0.2:** `"narrate"` kalktı; yeni `"tool_mode": "prompt" | "api"` (varsayılan prompt: araçlar prompt'ta tanımlanır,
çağrılar metinden ayrıştırılır — ölçümde daha doğrudan cevap verdi) ve `"preamble": true|false` (her turdaki "ŞU AN" olgu özeti; kapatmak kaliteyi düşürdü).

# GPU koruması (ekleyici)
- `GET /api/llm` → `status.gpu = {loaded, gpu_pct, vram_mb, size_mb, expires_at, ok}` (yalnız Ollama; başka sunucuda alan yok) ve gerekirse
  `status.warning` (ör. "LLM'in yalnızca %70'i GPU'da…" ya da "henüz VRAM'e yüklü değil"). `gpu.ok == false` → kırmızı "LLM CPU'ya taştı" rozeti göster.
- YENİ `POST /api/llm/warmup` → modeli VRAM'e yükler ve orada tutar; `{ok, status}`. Sunucu açılışında ve `POST /api/llm` sonrası bu zaten otomatik yapılır.
- Dedektör `provider: cuda` artık **katıdır**: CUDA yoksa `/api/run` **400** döner ("provider=cuda istendi ama CUDA kullanılamıyor …"); sessiz CPU düşmesi yok.
  `provider: auto` eskisi gibi düşer ve `detector.fallback=true` + uyarı verir. `ornek.yaml` artık `cuda` kullanıyor.

---

# assistant-0.2 (model konuşur, kod olguyu verir ve korur) — ekleyici değişiklikler

0.1'deki "deterministik ana mesaj + modelden 2 cümle + sabit kuyruk" kalktı: **cevabın tamamını model yazar.** Alan adları korunur; anlamı değişenler:

| alan | 0.2 anlamı |
|---|---|
| `answer` | modelin cevabı. Yalnız prosedür sorularında insan onaylı metin kod tarafından AYNEN eklenir (`Prosedür: “…”` bloğu). |
| `fallback` (YENİ, bool) | `true` ise SLM'e ulaşılamadı ya da doğrulama iki kez başarısız oldu; `answer` **"SLM yanıt veremedi — ham veri:"** ile başlar (sade olgu satırları). Rozetle göster. |
| `guard` (YENİ) | bekçi türü: `intervene` (müdahale) · `identity` (sahip/pilot) · `no_data` (hava/mesafe/irtifa) · `classify` (kuş/dron) · `rule_activate` · `null` |
| `validation` (YENİ) | `{issues: [...], retried: bool, drafts: [...]}`: doğrulayıcının bulduğu sorunlar ve düzeltme turu (şeffaflık / hata ayıklama). |
| `assumptions` | araçların yaptığı varsayımlar (ör. "iz belirtilmedi: aktif olan #1 kullanıldı"). Artık cevabın sonuna parantezle eklenmez; model doğal cümleyle söyler. |
| `facts` | modele verilen olgular (ŞU AN özeti + araç sonuçları). |
| `intent` | ikincil; ilk çağrılan araçtan türetilir (`durum, iz_anlat, gecmis, alarm_nedeni, guvenilirlik, ne_yapmali, not, devir, liste_sayim, kural, red, sohbet`). |
| `intent_source` | `koruma` · `araç` · `model` (araçsız cevap) |
| `data` | 0.2'de `null` (niyete özel veri `trace[i].result.data` içinde). |

Diyalog durumunda (`GET /api/run/{id}/dialog`) yeni alan: `limit_said` — kuş/dron sınır cümlesi bu oturumda söylendi mi (bir kez söylenir).
`/api/dashboard` `tools` listesindeki niyet araçları: `situation_report, explain_track, track_history, explain_alarm, system_health, lookup_procedure,
add_note, shift_handover, list_tracks, propose_alert_rule` (`kind: "intent"`). `schemas.assistant = "assistant-0.2"`.

---

# assistant-0.3: iz sınıflandırıcısı (classify_track) — ekleyici değişiklikler

Sınıflandırıcı bir izin görüntü kırpmalarından **"dron / kuş benzeri olabilir mi" ÖNERİSİ** üretir (yalnız görünür kamera, gündüz). Kesin hüküm değildir;
karar operatöre aittir; otomatik veto/onay için kullanılmaz. Model: `aa/All_Trained_Classification_Models_and_Reports/onnx/classifier.onnx` (+ `classifier.json` kartı).

- YENİ `GET /api/run/{id}/classify/{track_id}?now=` → (arayüzde "türünü tahmin et" düğmesi için) sınıflandırıcı sonucu, nedensel (now sonrası kare kullanılmaz):
  `{durum: "yuksek"|"orta"|"dusuk"|"degerlendirilemedi", dron_olasiligi, kus_benzeri_olasiligi, ipucu: "dron_olabilir"|"kus_benzeri_olabilir"|null,
  kare_sayisi, karar_verilen_kare, neden: "gece"|"dusuk_kontrast"|"yetersiz_kare"|"sensor_kapsam_disi"|"kirpma_yok"|null, uyari, track_id, sensor, clip, nokta_sayisi, provider}`.
  Olmayan iz → 404. Model/video sorunu → `{hata: "..."}`.
  **Gösterim kuralı (ENTEGRASYON.md):** `durum`'u göster; `dron_olasiligi` kalibre DEĞİLDİR, kesinlik gibi gösterme. `dusuk` ≠ "dron değil".
  Her gösterimde `uyari` metnini (öneri niteliğindedir, karar operatöre aittir) yanında göster.
- `/api/chat` yanıtı: YENİ `classifier` alanı (bu turda sınıflandırıcı çalıştıysa son sonucu, yoksa `null`). `intent` yeni değeri: `siniflandirma`.
  Kuş/dron soruları artık reddedilmez: asistan `classify_track`'i çağırır ve sonucu öneri olarak anlatır (`guard: "classify"` yine dolar).
  `trace` yeni araç adı: `classify_track` (sonuç `trace[i].result.data.classifier`). `explain_track` sonucu da `data.classifier` taşır.
- `/api/models` → YENİ `classifier: {model, exists, card, loaded, provider}` (provider `cuda`|`cpu`; sunucu açılışta oturumu arka planda GPU'ya yükler).
- `/api/dashboard`: `planned` listesi artık boş; `classify_track` niyet aracı olarak listelenir. `schemas.assistant = "assistant-0.3"`.
- `events.db` meta YENİ anahtar `videos` (JSON: `{"<sensor>/<klip>": "<video yolu>"}`): sınıflandırıcı kareleri buradan okur. Eski koşularda yoksa
  `aa/drone detect/{test,val,train}/<klip>/<sensor>.mp4` aranır (ek klasör: `AIRWATCH_DATASET_ROOTS`).

---

# Videoda ize tıklama + canlı etkinlik satırı (arayüz uygulandı: `app/static/index.html`)

Arayüz değişikliği yapıldı (önceki sürümün yedeği: `app/index.html.yedek-2026-12-08`). Arka uç eklemeleri yine ekleyicidir.

- YENİ `POST /api/run/{id}/focus` gövde `{track_id: int|null, session, now}` → seçilen izi diyalog odağına alır ("bu iz" artık o) ve döner:
  `{focus_track, card: {track_id, found, sensor, sensor_tr, status, duration_s, first_seen, last_seen, entry_sector, exit_sector, direction, approach,
  max_conf, level, weak, motion_tr, chain, can_classify, classify_note}, suggestions: [{label, message}]}`. `track_id: null` odağı temizler.
  Öneriler bağlama duyarlıdır: sınıflandırıcının çalışamayacağı izde (kızılötesi) tür önerisi yoktur. O anda onaylanmamış iz → 404 (nedensel). Koşu sürerken 409.
- `/api/chat/stream` YENİ olay: `{"type":"status", "stage", "label", "tool", "ms"}`. stage: `loading` (model belleğe yükleniyor; yalnız soğuk modelde,
  ilk olay) · `thinking` · `tool` (`label` izi adlandırır: "Sınıflandırıcı #2 karelerini inceliyor…") · `answering` · `correcting` (doğrulayıcı düzeltiyor).
  `label` doğrudan gösterilebilir Türkçe metindir. `ms` isteğin başından geçen süre.
- Arayüzde: videoda kutuya tıklama (üzerine gelince el imleci, seçili iz parlar, diğerleri soluklaşır), video köşesinde iz kartı + öneri çipleri,
  yazı kutusunun üstünde "#N hakkında soruyorsun" bağlamı, Esc/boş alana tıklama/× ile seçimi kaldırma, olay listesinde satıra tıklayınca seçim.
  Sohbet artık akışlı: her cevapta canlı etkinlik satırı (aşama etiketi + süre sayacı), metin canlı akar, bitince "✓ N adım · X sn" özetine dönüşür
  (tıklayınca adımlar, ilk kelime süresi ve araç ayrıntıları). Cevap altı öneri çipleri, "SLM yanıt veremedi · ham veri" rozeti, `replace` gelince
  düzeltme vurgusu. Başlıkta SLM durumu: bağlı · ısınıyor… · CPU'ya taştı · bağlı değil.
- Düzeltilen eski hata: Ayarlar'daki dedektör listesinde kaldırılmış `oracle` modu vardı ve varsayılandı (sunucu 400 dönerdi): artık `onnx | cache | noisy`.

---

# Dashboard yeniden yapıldı (`app/static/dashboard.html`)

Tam genişlik; üstte canlı **sistem haritası** (Kamera → Dedektör → İzleyici → Olay deposu → Sınıflandırıcı / Asistan → Operatör; `eval.db` kesik
çizgiyle "ajana kapalı"). Düğümler akışkan ızgarada, oklar düğümlerin gerçek konumundan ölçülüp her boyut değişiminde yeniden çizilir; düğüme
tıklayınca ayrıntı altta açılır. Altında Modeller (dosya, boyut; yalnızca sorun varsa etiket) · GPU (VRAM dağılımı) · İnsan onayı (gerçek
Onayla/Reddet) · Son sorular · Asistan sayaçları + SLM bağlantı ayarı · Araçlar. Kural: bir bilgi tek yerde; sağlayıcı yalnızca CPU'ya düşünce görünür.

`/api/dashboard` YENİ alanlar (ekleyici): `assistant_stats {n, ttft_median_ms, total_median_ms, total_p90_ms, retried, fallback, guard, errors}`,
`rules_pending [{run, id, rule, state, ...}]`, `notes [{run, track_id, text, ...}]` (son 5), `vram {total_mb, used_mb, slm_mb, airwatch_mb, other_mb}`
(`airwatch_mb`: bu sunucu sürecinin VRAM'i = dedektörler + sınıflandırıcı; sürücü vermezse null), `classifier {...status, size_mb, calls, avg_ms}`.
`runs[i]` YENİ: `det_ms` (koşunun dedektör ortalaması), `fps`. `chat_log[i]` YENİ: `guard`, `fallback`, `retried`. `gpu` YENİ: `self_mb`, `procs`.
