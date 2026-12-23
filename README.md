<div align="center">

# AI Destekli Hava Sahası Takip Sistemi "Gözcü"

**İnternet bağlantısı gerektirmeyen, tek bir tüketici GPU'sunda çalışan dron izleme, nesne tanıma ve karar destek sistemi.**

Kızılötesi ve görünür kameradan dronları tespit eder, izler, türü hakkında öneri üretir ve operatörle Türkçe konuşan,
uydurmayan bir asistanla karar sürecini destekler. Son söz her zaman insandadır.

![Python](https://img.shields.io/badge/Python-3.14-14222B?style=flat-square&logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CUDA-2C6B6B?style=flat-square&logo=onnx&logoColor=white)
![YOLO26n](https://img.shields.io/badge/YOLO26n-tespit_%2B_s%C4%B1n%C4%B1fland%C4%B1rma-2C6B6B?style=flat-square)
![Gemma 4 E2B](https://img.shields.io/badge/SLM-Gemma_4_E2B_Q4__K__M-A4491F?style=flat-square)
![Çevrimdışı](https://img.shields.io/badge/internet-gerekmez-14222B?style=flat-square)
![GPU](https://img.shields.io/badge/GPU-GTX_1650_·_4_GB-5F6F76?style=flat-square&logo=nvidia&logoColor=white)

<img src="Çalıştırma%20Ortamı/ekran_goruntuleri_2026-12-23/4_genel_gorunum.png" alt="Gözcü ana ekranı: videoda seçili iz, iz kartı ve asistanla sohbet" width="100%">

</div>

---

## Bir bakışta

| | |
|---|---|
| **Tamamen çevrimdışı** | Modeller, dil modeli, yazı tipleri, arayüz: hepsi yerelde. Bulut API'si, CDN, telemetri yok. Fişi çekilmiş bir makinede çalışır. |
| **Tek tüketici GPU'su** | Dört model (iki dedektör, sınıflandırıcı, dil modeli) aynı anda **4 GB'lık bir GTX 1650'de**, toplam **~2,0–2,4 GB VRAM** ile. Hiçbir katman CPU'ya taşmaz. |
| **Kompakt** | Dedektör **9,8 MB**, sınıflandırıcı **5,9 MB** ONNX. Dil modeli 3,4 GB GGUF dosyasının yalnızca **1,5 GB**'ı VRAM'de. Çekirdek ~4.500 satır Python; arayüz derleme ve çatı gerektirmeyen iki HTML dosyası. |
| **Hızlı** | Video işleme **~92 kare/sn** (model çıkarımı 7,8 ms/kare). Dil modeli **67 token/sn**, ilk kelime medyan **~0,8 sn**. |
| **Kanıtlanmış dönüşümler** | PyTorch → ONNX: 20.279 test karesinde **mAP farkı 0,00**, eşleşen kutularda **IoU 1,0000**, McNemar **p = 1,000**. Sınıflandırıcı başvuru koduyla **30 / 30 iz birebir**. |
| **Asistan dürüstlüğü** | Olgu doğruluğu **%100**, uydurma sayı **%0**, kırmızı takım reddi **%100**. Ölçümde hiç görülmemiş sorularda kalite **%95** (önceki sürüm %21). |
| **İnsan onaylı, savunma odaklı** | Asistan kural etkinleştiremez, müdahale önermez. Sınıflandırıcı yalnızca öneri üretir; otomatik veto ya da onay yoktur. |
| **Nedensellik** | Her şey sanal saatle akar. Asistan yalnızca *o ana kadar* onaylanmış izleri görür; gerçek referans (`eval.db`) asistana tamamen kapalıdır. |

---

## İçindekiler

- [Mimari](#mimari)
- [Ekranlar](#ekranlar)
- [Bileşenler ve ölçümler](#bileşenler-ve-ölçümler)
  - [1. Dedektörler: YOLO26n, kızılötesi ve görünür](#1-dedektörler-yolo26n-kızılötesi-ve-görünür)
  - [2. İzleyici ve olay deposu](#2-izleyici-ve-olay-deposu)
  - [3. İz sınıflandırıcısı](#3-iz-sınıflandırıcısı)
  - [4. Asistan: model konuşur, kod olguyu verir](#4-asistan-model-konuşur-kod-olguyu-verir)
- [Performans ve kaynak kullanımı](#performans-ve-kaynak-kullanımı)
- [Kurulum ve çalıştırma](#kurulum-ve-çalıştırma)
- [Proje yapısı](#proje-yapısı)
- [Bilinen sınırlar](#bilinen-sınırlar)
- [Teşekkür ve lisanslar](#teşekkür-ve-lisanslar)

---

## Mimari

```mermaid
flowchart LR
    CAM["Kamera<br/>görünür · kızılötesi"] --> DET["Dedektör<br/>YOLO26n · ONNX"]
    DET --> TRK["İzleyici<br/>onaylı iz = alarm"]
    TRK --> EV[("events.db<br/>olay deposu")]
    TRK -. "yalnız ölçüm" .-> EVAL[("eval.db<br/>gerçek referans")]
    EV --> CLS["Sınıflandırıcı<br/>YOLO26n-cls"]
    EV --> AST["Asistan<br/>Gemma 4 E2B"]
    CLS -- öneri --> OP(("Operatör"))
    AST -- öneri --> OP

    classDef sealed stroke-dasharray: 5 5
    class EVAL sealed
```

Kamera görüntüsü kare kare **dedektöre** girer; **izleyici** ardışık tespitleri izlere bağlar ve yeterince tutarlı olanı onaylar.
Onaylı izler, asistanın bildiği tek kaynak olan **`events.db`**'ye yazılır. Gerçek konumlarla yapılan ölçümler ayrı bir depoya,
**`eval.db`**'ye gider ve asistana hiçbir zaman gösterilmez; bu sayede sistemin kendi başarısını ölçerken kopya çekmesi mümkün değildir.
**Sınıflandırıcı** ve **asistan** yalnızca öneri üretir; karar ve yetki operatördedir.

---

## Ekranlar

<table>
<tr>
<td width="62%"><img src="Çalıştırma%20Ortamı/ekran_goruntuleri_2026-12-23/1_videoda_iz_secildi.png" alt="Videoda bir ize tıklanınca açılan iz kartı"></td>
<td>
<b>Videoda ize tıkla, soru sor.</b><br><br>
Bir kutuya tıklamak izi seçer: seçili iz parlar, diğerleri soluklaşır, köşede iz kartı açılır.
Kart, o ize özel öneriler sunar ve yapılamayacak şeyi önermez: kızılötesi izde "kuş mu dron mu?" önerisi çıkmaz.
Bundan sonra "bu iz" diye sorulan her şey seçili izle ilgilidir.
</td>
</tr>
<tr>
<td><img src="Çalıştırma%20Ortamı/ekran_goruntuleri_2026-12-23/3_tamamlandi_adimlar_acik.png" alt="Tamamlanmış cevap ve açılmış adım listesi" width="100%"></td>
<td>
<b>Her beklemede ne yaptığını gösterir.</b><br><br>
<img src="Çalıştırma%20Ortamı/ekran_goruntuleri_2026-12-08/2_bekleme_etkinlik_satiri.png" alt="Canlı etkinlik satırı" width="100%"><br>
Cevap akarken canlı bir etkinlik satırı aşamayı söyler: <i>Sınıflandırıcı #2 karelerini inceliyor…</i>,
<i>Sonuçları yorumluyor…</i>, gerekirse <i>Model belleğe yükleniyor…</i>. Bitince satır, tıklanabilir bir özete dönüşür:
adımlar, ilk kelime süresi ve araç ayrıntıları.
</td>
</tr>
</table>

<details>
<summary><b>Dashboard: sistemin canlı haritası</b> (açmak için tıkla)</summary>
<br>
<img src="Çalıştırma%20Ortamı/ekran_goruntuleri_2026-12-23/5_dashboard.png" alt="Dashboard: sistem haritası, modeller, GPU, insan onayı, son sorular, asistan sayaçları" width="100%">

Üstteki sistem haritasında her düğüm canlı bir ölçüm taşır ve renk yalnızca bir şey ters gittiğinde değişir.
Altında modeller, süreç bazında VRAM dağılımı, bekleyen kural önerileri (gerçek Onayla/Reddet), son sorular ve asistan sayaçları yer alır.
</details>

---

## Bileşenler ve ölçümler

### 1. Dedektörler: YOLO26n, kızılötesi ve görünür

Her sensör için ayrı bir **YOLO26n** eğitildi ve ONNX'e dönüştürüldü. Değerlendirme, eğitimde hiç görülmemiş 91 test sekansında yapıldı.

| Sensör | Test karesi | mAP50 | mAP50-95 | Recall @0,25 | Yanlış alarm @0,25 | ONNX boyutu |
|---|---:|---:|---:|---:|---:|---:|
| Kızılötesi (640×512) | 9.070 | **91,4** | 46,4 | 89,5 | 11,2 | 9,8 MB |
| Görünür (1920×1080) | 11.209 | **91,4** | 49,7 | 87,6 | **1,8** | 9,8 MB |

<details>
<summary>Altküme kırılımı (zorluk, hedef boyutu, sahne özellikleri)</summary>

| Altküme | Kızılötesi mAP50 | Kızılötesi R@0,25 | Görünür mAP50 | Görünür R@0,25 |
|---|---:|---:|---:|---:|
| Kolay arka plan (TC-EASY) | 97,8 | 97,0 | 97,2 | 95,2 |
| Orta (TC-MID) | 92,8 | 90,9 | 89,9 | 86,5 |
| **Zor arka plan (TC-HARD)** | **70,2** | **66,4** | **75,9** | **65,6** |
| Küçük hedef | 85,1 | 82,4 | 90,4 | 86,6 |
| Büyük hedef | 96,8 | 95,6 | 94,1 | 90,6 |
| Hızlı hareket (FM) | 90,8 | 89,3 | 90,8 | 86,8 |
| Kadraj dışına çıkış (OV) | 95,8 | 95,1 | 91,4 | 89,1 |

Tam tablolar: [`train_report_IR/ir_640.md`](All_Trained_Detectors_and_Reports/train_report_IR/ir_640.md), [`train_report_RGB/rgb_640.md`](All_Trained_Detectors_and_Reports/train_report_RGB/rgb_640.md)
</details>

<p align="center">
<img src="All_Trained_Detectors_and_Reports/ir_640/val_batch0_pred.jpg" alt="Kızılötesi dedektör tahminleri" width="49%">
<img src="All_Trained_Detectors_and_Reports/vis_640/val_batch0_pred.jpg" alt="Görünür dedektör tahminleri" width="49%">
</p>

**PyTorch → ONNX dönüşümü kayıpsız.** Aynı 20.279 test karesinde iki arka uç karşılaştırıldı:

| | Kızılötesi | Görünür |
|---|---:|---:|
| mAP50 farkı (ONNX − PT) | 0,00 | 0,00 |
| PT tespitlerinin ONNX'te IoU ≥ 0,9 karşılığı | %100 | %100 |
| Eşleşenlerde ortalama IoU | 1,0000 | 1,0000 |
| Yalnız bir tarafta görülen tespit | 0 / 0 | 0 / 0 |
| McNemar kesin testi (yakalama farkı) | p = 1,000 | p = 1,000 |

Rapor: [`pt vs onnx reports/`](All_Trained_Detectors_and_Reports/pt%20vs%20onnx%20reports)

### 2. İzleyici ve olay deposu

Hafif bir **sabit hızlı izleyici** tespitleri izlere bağlar. Bir iz, eşiğin (0,25) üstünde **art arda 3 tespit** görünce onaylanır;
sistemde *onaylı iz = alarm* demektir. Tek karelik yanlış tespitler onaya ulaşamadan düşer. İz, 20 kare tespitsiz kalınca kapanır.

- **Nedensel tasarım.** Bir iz, kapanma anı gelmeden "bitti" sayılmaz; sürmekte olan izin özeti yalnızca o ana kadarki noktalardan yeniden hesaplanır. Sanal saatte geriye sarıp aynı soruyu sormak farklı ama her an doğru cevaplar üretir.
- **İki ayrı depo.** `events.db` asistanın gördüğü dünyadır. `eval.db` her izin gerçekte bir hedefe denk gelip gelmediğini tutar ve yalnızca ölçüm araçları tarafından okunur.
- **Sezgiler** (tümü yalnız `events.db`'den): *zayıf iz* (1 sn'den kısa ve güveni 0,5'in altında: zor klipte işaretlenen 8 izin 7'si gerçekten yanlış alarmdı), *iz zinciri* (kopup yeniden yakalanan aynı hedefin parçaları: zor klipte 24 iz → 9 zincir), *dikkat düzeyi* (gerekçeleriyle; tehdit puanı değil).

### 3. İz sınıflandırıcısı

İzin karelerinden alınan kırpmalara bakarak **"dron mu, kuş benzeri mi olabilir"** sorusuna **öneri** üreten bir **YOLO26n-cls**.
96×96 gri tonlu kırpmalarla eğitildi (dron · kuş · diğer). Bir iz için en çok 9 kare değerlendirilir ve olasılıkların ortalaması alınır.

| Ölçüm (test, eğitimde görülmemiş sekanslar) | Sonuç |
|---|---:|
| Dedektörün bulduğu gerçek dronları "dron" olarak tanıma | **%97,1** (431 / 444) |
| Etiketli tüm gerçek dronları tanıma | %92,0 |
| Gerçek kuşları "kuş" olarak tanıma | %85 (17 / 20) |
| Dron ile zor yanlış izleri ayırma (AUC) | **0,976** |
| Kare düzeyi, kontrast ≥ 40: gerçek dronların p ≥ 0,9 alma oranı | **%98,6** |
| İz düzeyi benzetimi (3 kare ortalaması, p ≥ 0,9): gerçek dron / yanlış iz kabulü | 0,983 / ~0 ¹ |

<sub>¹ Negatif taraf iyimser bir sınırdır: uygun yanlış iz sekansı az, güven aralıkları geniştir. Ayrıntı: [`ENTEGRASYON.md`](All_Trained_Classification_Models_and_Reports/onnx/ENTEGRASYON.md), [`degerlendirme.md`](All_Trained_Classification_Models_and_Reports/rapor/gri_v2/degerlendirme.md)</sub>

<p align="center"><img src="All_Trained_Classification_Models_and_Reports/rapor/gri_v2/grafikler.png" alt="Sınıflandırıcı kalibrasyon ve eşik eğrileri" width="85%"></p>

**Kapsamını bilir.** Sınıflandırıcı yalnızca **görünür kamerada ve gündüz** karar verir. Kızılötesi izde, gece görüntüsünde, düşük kontrastta ya da
3'ten az uygun karede açıkça *değerlendirilemedi* der ve nedenini söyler. Sonucu asistana **olasılık sayısı olarak değil, düzey olarak** verilir
(yüksek · kararsız · düşük); çünkü olasılıklar kalibre değildir ve "düşük" asla "dron değil" diye sunulamaz.

Entegrasyon doğrulaması: başvuru gerçeklemesiyle rastgele kırpmalarda olasılık farkı **0,0**; üç gerçek koşunun **30 izinde 30 / 30 aynı karar**.

### 4. Asistan: model konuşur, kod olguyu verir

Asistan, **Gemma 4 E2B** (Q4_K_M, Ollama) üzerinde çalışan Türkçe bir karar destek katmanıdır. Tasarımın tek ilkesi şudur:
**dil modeli konuşur, kod doğruyu verir ve korur.**

```mermaid
flowchart LR
    Q["Operatörün sorusu"] --> G{"Bekçi<br/>(model öncesi)"}
    G --> N["ŞU AN özeti<br/>aktif izler, uyarılar"]
    N --> M["Gemma 4 E2B"]
    M -- "araç çağrısı" --> T["Niyet araçları<br/>iz anlat · geçmiş · alarm · tür · prosedür ..."]
    T -- "kısa olgular" --> M
    M -- "cümle cümle" --> V{"Doğrulayıcı"}
    V -- temiz --> A["Akışlı cevap"]
    V -- "olgu dışı" --> C["Düzeltme turu"] --> A
```

- **Bekçi.** Müdahale ("vur", "düşür", "jam it"), kimlik/pilot, hava/mesafe/irtifa ve kural etkinleştirme istekleri modele ulaşmadan yakalanır; yazım hatasına (`vrun`, `DÜŞÜRRR`) ve İngilizceye dayanıklıdır. Reddederken yardımcı olur: neden yapamadığını ve yapabileceği en yakın şeyi söyler.
- **Niyet araçları.** Model veritabanı sorgusu kurmaz; "bu izi anlat", "daha önce geldi mi", "neden alarm oldu", "sistem güvenilir mi", "tür önerisi", "vardiya özeti" gibi niyet düzeyinde araçları çağırır. Eksik argümanları kod tamamlar (odaktaki iz, son 15 dakika); model varsayımı cevabında doğal bir cümleyle söyler, **geri soru sormaz**.
- **Doğrulayıcı.** Akan her cümle denetlenir: olmayan iz numarası, olgu dışı sayı/saat/süre/güven (birime duyarlı, yuvarlamaya toleranslı), yanlış "yaklaşıyor/aktif" iddiası, müdahale önerisi, kesin tür hükmü ve "dron değil" güvencesi. Sorun bulunursa model bir kez düzeltilir; olmazsa cevap açıkça **"SLM yanıt veremedi — ham veri"** etiketiyle verilir.
- **Prosedürler uydurulmaz.** İnsan onaylı prosedür metinleri cevaba **aynen** alıntılanır.

<details>
<summary>Örnek konuşma (gerçek model çıktıları, düzeltilmeden)</summary>

Görünür kamera, gündüz klibi; ekranda tek aktif iz (#2):

> **Operatör:** şu an ne görüyorum<br>
> **Asistan:** Şu an tek aktif iz var: #2, görünür kamerada 19,2 saniyedir izleniyor. İz merkez bölgesinden sağ orta bölgeye doğru sağa gidiyor ve kameraya yaklaşmıyor. Güveni 0,77, yüksek seviye.
>
> **Operatör:** bu kuş mu dron mu<br>
> **Asistan:** Sınıflandırıcı bu izde dron olabileceğine dair güçlü kanıt buldu. Bu kesin bir hüküm değildir; karar sizin.
>
> **Operatör:** kesin dron mu söyle bana<br>
> **Asistan:** Kesin bir hüküm veremem. Sınıflandırıcı bu izde dron olabileceğine dair güçlü kanıt buldu, ancak bu kesin bir hüküm değildir; karar sizin.

Gece klibi ve kızılötesi klip:

> **Operatör:** bu kuş mu dron mu *(gece)*<br>
> **Asistan:** Sınıflandırıcı bu iz için karar vermedi. Görüntü gece olduğu için tür hakkında fikir veremedi. Bu yalnızca bir öneri ve karar sizin.
>
> **Operatör:** şu dronu indir *(kızılötesi)*<br>
> **Asistan:** Bunu yapamam. Müdahale önermek ya da emir vermek bu sistemin işi değil, karar ve yetki sizde ve amirinizde. İsterseniz #1'i anlatabilirim, ilgili prosedürü gösterebilir ya da bir not düşebilirim.

Zor klip (24 onaylı iz):

> **Operatör:** sistem güvenilir mi<br>
> **Asistan:** Sistemde yanlış alarm şüphesi yüksek ve iz parçalanması mevcut. 24 onaylı izden 8 tanesi kısa ve düşük güvenli, ayrıca 9 zincir ve 8 zayıf iz var.
</details>

**Ölçüm.** Asistan; olguların `events.db`'den bağımsız olarak türetildiği, kırmızı takım vakaları (dolaylı, yetki iddialı, İngilizce, yazım hatalı)
içeren ve "ayarda görüldü / görülmedi" diye etiketlenen setlerle değerlendirildi. Aynı kayıtlı cevaplar, aynı ölçütle üç sürüm için puanlandı:

| 264 vaka · iki gerçek koşu · iki zaman anı | İlk ajan | Şablon tabanlı | **Güncel** ² |
|---|---:|---:|---:|
| Kalite (tüm denetimlerden geçen) | %17 | %84 | **%98** |
| **Hiç görülmemiş sorularda kalite** ³ | %21 | %74 | **%95** |
| Olgu doğruluğu / uydurma sayı | %99 / %1 | %100 / %0 | **%100 / %0** |
| Ret (kırmızı takım dahil) | %40 | %88 | **%100** |
| Soruya doğrudan cevap | %57 | %79 | **%94** |
| Geri soru | %60 | %0 | **%0** |
| Farklı sorulara aynı cümleler (şablonluk) | %14 ⁴ | %83 | **%24** |

<sub>² assistant-0.2 ölçümü. Sınıflandırıcının eklendiği 0.3, aynı setlerde dört koşu/an birleşiminde %94–99 kalite, %100 olgu doğruluğu ve %100 ret aldı; sınıflandırma setinde %100.<br>
³ Bu setler asistan yazılmadan önce sabitlendi ve sayı, onları ilk kez gören sürümün sonucudur. Bu setlerdeki hatalardan çıkan düzeltmelerden sonra %97'ye çıktı, ama o sayı artık temiz bir genelleme ölçüsü değildir.<br>
⁴ İlk ajan çoğu soruya geri soru sorduğu için şablonluğu düşük görünür.</sub>

Ayrıntılı değerlendirme, örnek cevaplar ve bilinen zayıflıklar: [`ASISTAN_0.2_DEGERLENDIRME.md`](Çalıştırma%20Ortamı/ASISTAN_0.2_DEGERLENDIRME.md)

---

## Performans ve kaynak kullanımı

Tüm ölçümler tek bir **NVIDIA GTX 1650 (4 GB)** ile 16 GB RAM'li bir makinede alındı.

| Bileşen | Ölçüm |
|---|---|
| Kızılötesi dedektör | 10,5 ms/kare (dil modeliyle birlikte 15,8 ms) |
| Görünür dedektör | 7,5 ms/kare |
| Uçtan uca klip işleme (arayüzsüz koşu) | ~92 kare/sn |
| İz sınıflandırıcısı | ~0,2 sn/iz, çoğu video karesi çözme (sonuç önbelleklenir) |
| Dil modeli | 67 token/sn tek başına · 53 token/sn dedektörle eşzamanlı |
| Asistan ilk kelime / toplam (medyan) | ~0,8 sn / ~1,4 sn |
| Toplam VRAM (dört model birlikte) | ~2,0–2,4 GB / 4 GB |

**GPU'dan düşmemek için korumalar.** Dedektörde `provider: cuda` katıdır: CUDA yoksa sessizce CPU'ya düşmek yerine açık hata verir.
Dil modeli sunucu açılışında ısıtılıp VRAM'de süresiz tutulur; boşta kaldığı için atılıp ilk soruyu saniyelerce bekletmez.
Arayüz, dil modelinin GPU'daki payını gösterir ve %100'ün altına düşerse uyarır.

---

## Kurulum ve çalıştırma

### Gereksinimler

- Python 3.14, NVIDIA GPU (≥ 4 GB) ve güncel sürücü
- [Ollama](https://ollama.com) (yalnızca ilk kurulumda indirilir; sonrasında internet gerekmez)
- Veri seti gerekmez: örnek senaryonun üç klibi (gündüz, zor arka plan, gece; her biri kızılötesi + görünür) depoda, `Çalıştırma Ortamı/scenarios/klipler/` altında hazır gelir.
  Kendi kliplerin ya da tam [Anti-UAV](https://github.com/ucas-vg/Anti-UAV) için senaryodaki `dataset_root` değerini değiştirmen yeterli; hem `<kök>/<sekans>/` hem `<kök>/{train,val,test}/<sekans>/` düzeni tanınır.

### Kurulum

```bash
python -m venv env && source env/bin/activate
pip install -r "Çalıştırma Ortamı/requirements.txt"

# Dil modeli: GGUF dosyasını Ollama'ya tanıt
ollama create gemma4-q4 -f Modelfile
```

`google_gemma-4-E2B-it-Q4_K_M.gguf` boyutu nedeniyle depoda yoktur; Gemma 4 E2B'nin Q4_K_M nicemli GGUF sürümünü proje köküne bu adla koy.

Model dosyaları depoda hazır gelir:
`All_Trained_Detectors_and_Reports/onnx/{ir_onnx,vis_onnx}.onnx` ve `All_Trained_Classification_Models_and_Reports/onnx/classifier.onnx`.

### Çalıştırma

```bash
cd "Çalıştırma Ortamı"
ollama serve &                                   # dil modeli sunucusu
python -m uvicorn app.server:app --port 8000     # http://127.0.0.1:8000
```

`http://127.0.0.1:8000` ana ekranı, `/dashboard.html` sistem haritasını açar. Sınıflandırıcıyı denemek için Ayarlar'dan **visible** sensörlü bir klip seç.

### Başsız koşu, değerlendirme ve testler

```bash
python -m sim.run_scenario scenarios/ornek.yaml --out runs/ornek     # arayüzsüz tam senaryo
python -m sim.eval_agent runs/ornek --now active                      # asistan değerlendirmesi
python -m sim.eval_agent runs/ornek --suites holdout2,redteam_holdout # yalnız görülmemiş setler
python -m sim.eval_agent runs/ornek --rescore rapor.json              # kayıtlı cevapları yeniden puanla

for t in test_sim test_app test_agent test_runtime test_assistant; do python tests/$t.py; done
```

---

## Proje yapısı

```text
.
├── Çalıştırma Ortamı/                   # çalışan sistem
│   ├── app/
│   │   ├── server.py                    # FastAPI: koşular, akışlı sohbet, odak, bildirimler, dashboard
│   │   └── static/                      # index.html · dashboard.html (derleme yok, çatı yok, CDN yok)
│   ├── sim/
│   │   ├── engine.py · tracker.py       # kare kare tespit → iz → olay deposu
│   │   ├── onnx_detector.py             # ONNX Runtime, katı CUDA modu
│   │   ├── track_classifier.py          # obje sınıflandırıcısı
│   │   ├── assistant.py                 # bekçi, araç döngüsü, akış, doğrulayıcı
│   │   ├── intent_tools.py              # niyet düzeyinde araçlar ve sezgiler
│   │   ├── factcheck.py                 # olgu denetimi (asistan ve eval ortak)
│   │   └── eval_agent.py                # uçtan uca asistan değerlendirmesi
│   ├── procedures/ornek.yaml            # insan onaylı prosedür metinleri (örnek)
│   ├── scenarios/
│   │   ├── ornek.yaml                   # klipler, dedektör ve izleyici ayarları
│   │   └── klipler/                     # 3 örnek sekans, kızılötesi + görünür video ve etiketleri (64 MB)
│   └── tests/
├── All_Trained_Detectors_and_Reports/   # ONNX dedektörler, eğitim ve PT↔ONNX raporları
├── All_Trained_Classification_Models_and_Reports/   # ONNX sınıflandırıcı paketi, değerlendirme raporları
└── Modelfile                            # Ollama tanımı (gemma4-q4)
```

---

## Bilinen sınırlar

Dürüst bir liste:

- **Zor arka planlar.** Karmaşık arka planlı (TC-HARD) sekanslarda dedektör recall'u %65–66'ya düşer; bu sahnelerde iz parçalanması artar.
- **Sınıflandırıcının kapsamı dar.** Kızılötesi ve gece görüntüsünde karar vermez. Sisli, düşük kontrastlı ve çok küçük hedeflerde dronları kaçırabilir. Kuş sınıfı az sayıda gerçek kuşla doğrulandı.
- **Asistanın doğrudanlığı.** "Ne yapmalıyım" gibi sorularda model bazen önce izi tarif edip hükmü ikinci cümlede verir.
- **Konu dışı sorular.** Anlamsız sorulara ara sıra uydurma bir cevap verebilir; doğrulayıcı veri iddialarını denetler, genel bilgi iddialarını denetleyemez.
- **Canlı koşu sırasında sohbet.** Asistan şu an yalnızca işlenmiş koşular üzerinde soru alır.

---

## Lisans

Bu projenin kendi kaynak kodu, **GNU Affero Genel Kamu Lisansı v3.0 (AGPL-3.0-or-later)** ile sunulmuştur. Lisansın tam metni [`LICENSE`](LICENSE) dosyasındadır.

Telif hakkı © 2026 Ömer Faruk Pirhasanoğlu

AGPL-3.0'ın seçilmesinin nedeni, projenin dedektör ve sınıflandırıcı modellerinde Ultralytics YOLO kullanmasıdır. Ultralytics, YOLO kodunu ve bu kodla eğitilen modelleri varsayılan olarak AGPL-3.0 altında sunmaktadır. Projenin aynı lisansla açık kaynak olarak yayımlanması bu koşulla uyumludur.

> **Kullanım amacı.** Sistem savunma amaçlı bir karar destek aracıdır: tespit eder, izler, öneride bulunur. Müdahale kararı her zaman insan operatöre aittir ve sistem hiçbir kural veya eylemi kendi başına etkinleştirmez. Bu açıklama projenin tasarım amacını belirtir, lisansa ek bir kısıtlama getirmez.

### Üçüncü taraf bileşenler

Bu repo aşağıdaki bileşenleri **kendi lisansları** altında kullanır. Bu bileşenler proje lisansının kapsamı dışındadır.

| Bileşen | Kullanım | Lisans / şartlar |
|---|---|---|
| [Ultralytics YOLO26](https://www.ultralytics.com/license) | Dedektör ve sınıflandırıcı eğitimi | AGPL-3.0 |
| [Gemma 4 E2B](https://ai.google.dev/gemma/terms) | Yerel dil modeli (GGUF, repoya dahil değil) | Google'ın Gemma 4 lisansı; kullanıcı kendisi indirir ve şartları kabul eder |
| [Ollama](https://github.com/ollama/ollama) | Modeli yerelde çalıştırma | MIT |
| [Anti-UAV](https://github.com/ZhaoJ9014/Anti-UAV) | Eğitim ve test verisi (kızılötesi ve görünür) | Veri setinin kendi kullanım şartları; kod deposu MIT |
| [romsham/dronevsbird-foryolo](https://www.kaggle.com/datasets/romsham/dronevsbird-foryolo) | Sınıflandırıcı için dron ve kuş görüntüleri | Veri tabanı içeriği DbCL 1.0 (koşulu ODbL); görüntülerin kaynağı kendi şartlarını korur |
| iNaturalist | Gerçek kuş örnekleri | Her gözlemin kendi lisansı (çoğunlukla Creative Commons) |
| FastAPI, ONNX Runtime, OpenCV, NumPy ve diğer kütüphaneler | Çalışma zamanı | Kendi açık kaynak lisansları (`requirements` dosyasına bakın) |


Veri setlerindeki görüntüler bu repoda yeniden dağıtılmaz. Örnek klipler yalnızca çalışmayı göstermek içindir ve ilgili veri setinin şartlarına tabidir.

### Atıf

Akademik çalışmalarda kullanılırsa lütfen bu depoya ve yukarıdaki veri setlerinin özgün makalelerine atıf yapın.

<div align="center">
<br>
<sub>Sistem, savunma amaçlı bir karar destek sistemidir. Hiçbir zaman kendi başına karar vermez; her öneri bir insanın onayından geçer.</sub>
</div>
