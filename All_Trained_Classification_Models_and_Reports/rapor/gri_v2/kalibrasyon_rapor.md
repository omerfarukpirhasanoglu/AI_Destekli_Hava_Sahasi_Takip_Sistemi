# Kalibrasyon ve iz düzeyi analizi: gri_v2

kontrast eşiği 40 · pozitif B,C · negatif D,E · T val'de bulunur, test'te raporlanır

val yok/yetersiz: T=1 (kalibrasyon yok)

## 1. Kalibrasyon (ikili: dron mu?)

Dengeli ölçüler: pozitif ve negatif sınıf eşit ağırlıkta (T de böyle bulundu; yani 'dron' ile 'yanlış iz' önsel olarak eşit olasıymış gibi kalibre).

| bölüm | küme | n | dengeli ECE önce | sonra | dengeli Brier önce | sonra |
|---|---|---|---|---|---|---|
| **test** | runtime benzeri: C+D+E | 724 | 0.093 | 0.093 | 0.077 | 0.077 |
| **test** | hepsi: B+C+D+E | 1891 | 0.098 | 0.098 | 0.094 | 0.094 |

Test güvenilirlik (C+D+E, sınıf-dengeli ağırlık), p(dron) kutuları: önce → sonra (n = ham kırpma sayısı)

| kutu | n önce | p̄ önce | gerçek dron oranı önce | n sonra | p̄ sonra | gerçek oranı sonra |
|---|---|---|---|---|---|---|
| 0.0-0.1 | 194 | 0.01 | 0.03 | 194 | 0.01 | 0.03 |
| 0.1-0.2 | 21 | 0.16 | 0.06 | 21 | 0.16 | 0.06 |
| 0.2-0.3 | 17 | 0.25 | 0.00 | 17 | 0.25 | 0.00 |
| 0.3-0.4 | 7 | 0.35 | 0.00 | 7 | 0.35 | 0.00 |
| 0.4-0.5 | 7 | 0.47 | 0.10 | 7 | 0.47 | 0.10 |
| 0.5-0.6 | 7 | 0.55 | 0.10 | 7 | 0.55 | 0.10 |
| 0.6-0.7 | 6 | 0.65 | 0.11 | 6 | 0.65 | 0.11 |
| 0.7-0.8 | 10 | 0.76 | 0.00 | 10 | 0.76 | 0.00 |
| 0.8-0.9 | 14 | 0.86 | 0.15 | 14 | 0.86 | 0.15 |
| 0.9-1.0 | 441 | 1.00 | 0.95 | 441 | 1.00 | 0.95 |

## 2. Çekimser kural: kontrast < 40 ise 'değerlendirilemedi'

| küme | n | çekimser | kapsama |
|---|---|---|---|
| B | 1167 | 134 | 0.885 |
| C | 444 | 20 | 0.955 |
| D | 260 | 119 | 0.542 |
| E | 20 | 15 | 0.250 |

Test, kalibre p(dron) ile. 'karar verilenlerde' yalnızca kontrastı yeterli kırpmalar; 'tüm C' çekimserleri kaçırılmış dron sayar (en kötü durum).

| p ≥ | C: karar verilenlerde kabul | C: tüm kırpmalarda kabul | D+E: karar verilenlerde kabul | D+E: çekimsersiz kabul (karşılaştırma) | B: karar verilenlerde kabul |
|---|---|---|---|---|---|
| 0.5 | 0.993 (n=424) | 0.948 | 0.233 (n=146) | 0.168 (n=280) | 0.963 (n=1033) |
| 0.7 | 0.991 (n=424) | 0.946 | 0.164 (n=146) | 0.129 (n=280) | 0.951 (n=1033) |
| 0.9 | 0.986 (n=424) | 0.941 | 0.075 (n=146) | 0.054 (n=280) | 0.923 (n=1033) |
| 0.95 | 0.986 (n=424) | 0.941 | 0.048 (n=146) | 0.036 (n=280) | 0.898 (n=1033) |
| 0.99 | 0.967 (n=424) | 0.923 | 0.021 (n=146) | 0.018 (n=280) | 0.829 (n=1033) |

## 3. İz düzeyi oylama benzetimi (aynı sekanstan k kırpmanın kalibre p(dron) ortalaması)

Sekans başına kabul oranı → sekans-makro ortalama; GA = oturum-kümeli bootstrap. Negatif taraf iyimser sınırdır (yukarıdaki not). Yalnızca kontrastı yeterli kırpmalar kullanılır.

| k | taraf | uygun sekans | p≥0.5 | p≥0.7 | p≥0.9 | p≥0.95 | p≥0.99 |
|---|---|---|---|---|---|---|---|
| 1 | gerçek dron (C) | 66 seq / 8 oturum | 0.981 (0.95-1.00) | 0.973 (0.94-0.99) | 0.967 (0.94-0.99) | 0.967 (0.94-0.99) | 0.928 (0.87-0.97) |
| 1 | yanlış iz (D+E) | 26 seq / 6 oturum | 0.304 (0.15-0.44) | 0.265 (0.12-0.40) | 0.171 (0.05-0.30) | 0.108 (0.02-0.22) | 0.089 (0.00-0.20) |
| 3 | gerçek dron (C) | 44 seq / 8 oturum | 1.000 (1.00-1.00) | 0.983 (0.94-1.00) | 0.983 (0.94-1.00) | 0.983 (0.93-1.00) | 0.946 (0.88-0.98) |
| 3 | yanlış iz (D+E) | 15 seq / 6 oturum | 0.257 (0.09-0.39) | 0.031 (0.00-0.07) | 0.001 (0.00-0.00) | 0.000 (0.00-0.00) | 0.000 (0.00-0.00) |
| 5 | gerçek dron (C) | 21 seq / 7 oturum | 1.000 (1.00-1.00) | 1.000 (1.00-1.00) | 1.000 (1.00-1.00) | 1.000 (1.00-1.00) | 0.970 (0.91-1.00) |
| 5 | yanlış iz (D+E) | 13 seq / 6 oturum | 0.142 (0.01-0.31) | 0.010 (0.00-0.03) | 0.000 (0.00-0.00) | 0.000 (0.00-0.00) | 0.000 (0.00-0.00) |

Okuma: k=1 satırı tek kare kararıdır (sekans-makro); k büyüdükçe gerçek dron kabulü korunup yanlış iz kabulü düşüyorsa oylama işe yarıyor demektir.
Önerilen çıktı (asistan/operatör için): `dron_olasiligi` (kalibre), `kare_sayisi`, `karar_verilen_kare_sayisi`, `durum` ∈ {yuksek, orta, dusuk, degerlendirilemedi}; 'kuş' ASLA kesin etiket olarak gösterilmez.