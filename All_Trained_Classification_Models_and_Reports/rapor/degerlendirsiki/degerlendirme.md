# Değerlendirme: degerlendirsiki

ağırlık `gri_v2/weights/best.pt` · veri `sv_tam_gri` · zor `zor_neg` · gri=False · gece eşiği 40

## val

**A: ana küme** (satır gerçek, sütun tahmin)

| gerçek \ tahmin | dron | kus | diger | recall |
|---|---|---|---|---|
| dron | 279 | 17 | 4 | 0.930 |
| kus | 7 | 287 | 6 | 0.957 |
| diger | 2 | 4 | 347 | 0.983 |

doğruluk 0.958; diger kırılımı: arka: n=300 recall=1.000, zor: n=53 recall=0.887

| küme | n | gece atılan | dron | kus | diger | ana oran (%95 GA) |
|---|---|---|---|---|---|---|
| B doğal GT dron (recall = dron diyen) | 670 | 1 | 648 | 10 | 12 | 0.967 (0.951-0.978) |
| C doğal DEDEKTÖR dron (recall) | 191 | 409 | 188 | 1 | 2 | 0.984 (0.955-0.995) |
| D zor negatifler (dron diyen = süzülemeyen) | 53 | 125 | 3 | 5 | 45 | 0.057 (0.019-0.154) |
| E gerçek kuş (kus diyen) | 1 | 0 | 0 | 0 | 1 | 0.000 (0.000-0.793) |

**Eşik analizi** (pozitif: C; negatif: D+E) · AUC 0.992

| p(dron) ≥ | gerçek dron kabul | yanlış iz kabul |
|---|---|---|
| 0.5 | 0.984 | 0.037 |
| 0.7 | 0.979 | 0.037 |
| 0.8 | 0.969 | 0.019 |
| 0.9 | 0.948 | 0.019 |
| 0.95 | 0.942 | 0.000 |
| 0.99 | 0.880 | 0.000 |

kalibrasyon (doğal kümeler): ECE 0.025

**Sekans bazlı (kümeli) güven aralığı**: aynı sekansın kareleri bağımsız değil; etkin örnek sayısı ≈ sekans sayısı. Wilson dar. Oturum (aynı kayıt = aynı sahne/ışık) bazlı aralık en temkinlisidir; 'sekans-makro' = sekans başına oranların ortalaması (uzun, kolay sekansların baskınlığını giderir).

| küme | sekans | oran | sekans-makro | Wilson | sekans-kümeli GA | oturum | oturum-kümeli GA | hata | en çok hata veren 3 sekans (hata) | ilk 3'ün payı |
|---|---|---|---|---|---|---|---|---|---|---|
| B | 43 | 0.967 | 0.963 | 0.951-0.978 | 0.949-0.982 | 17 | 0.941-0.985 | 22 | 20190925_183946_1_1 (4), 20190925_133630_1_9 (3), 20190925_140917_1_3 (2) | 41% |
| C | 41 | 0.984 | 0.976 | 0.955-0.995 | 0.957-1.000 | 16 | 0.953-1.000 | 3 | 20190925_133630_1_9 (2), 20190925_183946_1_3 (1), 20190925_101846_1_4 (0) | 100% |
| D | 10 | 0.057 | 0.081 | 0.019-0.154 | 0.000-0.136 | 8 | 0.012-0.132 | 3 | 20190925_130434_1_2 (1), 20190925_141417_1_1 (1), 20190926_130341_1_5 (1) | 100% |

(B/C: hata = dron denmeyen; D: hata = dron denen yanlış iz)

**B: kontrasta göre dron recall** (kontrast = nesne bölgesi p95-p5, 0-255)

| kontrast | n | sekans | recall |
|---|---|---|---|
| 0-10 | 1 | 1 | 0.000 |
| 10-20 | 5 | 3 | 0.800 |
| 20-40 | 39 | 15 | 0.795 |
| 40-80 | 344 | 39 | 0.965 |
| 80-256 | 281 | 31 | 1.000 |

**C: kontrasta göre dron recall** (kontrast = nesne bölgesi p95-p5, 0-255)

| kontrast | n | sekans | recall |
|---|---|---|---|
| 20-40 | 10 | 9 | 0.900 |
| 40-80 | 108 | 32 | 0.981 |
| 80-256 | 73 | 25 | 1.000 |

## test

**A: ana küme** (satır gerçek, sütun tahmin)

| gerçek \ tahmin | dron | kus | diger | recall |
|---|---|---|---|---|
| dron | 281 | 18 | 1 | 0.937 |
| kus | 8 | 291 | 1 | 0.970 |
| diger | 61 | 39 | 527 | 0.841 |

doğruluk 0.896; diger kırılımı: arka: n=300 recall=0.993, zor: n=327 recall=0.700

| küme | n | gece atılan | dron | kus | diger | ana oran (%95 GA) |
|---|---|---|---|---|---|---|
| B doğal GT dron (recall = dron diyen) | 1167 | 0 | 1074 | 15 | 78 | 0.920 (0.903-0.935) |
| C doğal DEDEKTÖR dron (recall) | 444 | 156 | 431 | 0 | 13 | 0.971 (0.951-0.983) |
| D zor negatifler (dron diyen = süzülemeyen) | 260 | 173 | 48 | 15 | 197 | 0.185 (0.142-0.236) |
| E gerçek kuş (kus diyen) | 20 | 0 | 2 | 17 | 1 | 0.850 (0.640-0.948) |

**Eşik analizi** (pozitif: C; negatif: D+E) · AUC 0.976

| p(dron) ≥ | gerçek dron kabul | yanlış iz kabul |
|---|---|---|
| 0.5 | 0.971 | 0.168 |
| 0.7 | 0.966 | 0.129 |
| 0.8 | 0.966 | 0.093 |
| 0.9 | 0.959 | 0.054 |
| 0.95 | 0.959 | 0.036 |
| 0.99 | 0.935 | 0.018 |

kalibrasyon (doğal kümeler): ECE 0.060

**Sekans bazlı (kümeli) güven aralığı**: aynı sekansın kareleri bağımsız değil; etkin örnek sayısı ≈ sekans sayısı. Wilson dar. Oturum (aynı kayıt = aynı sahne/ışık) bazlı aralık en temkinlisidir; 'sekans-makro' = sekans başına oranların ortalaması (uzun, kolay sekansların baskınlığını giderir).

| küme | sekans | oran | sekans-makro | Wilson | sekans-kümeli GA | oturum | oturum-kümeli GA | hata | en çok hata veren 3 sekans (hata) | ilk 3'ün payı |
|---|---|---|---|---|---|---|---|---|---|---|
| B | 73 | 0.920 | 0.920 | 0.903-0.935 | 0.880-0.955 | 8 | 0.848-0.965 | 93 | 20190925_134301_1_7 (14), 20190925_134301_1_6 (13), 20190925_124612_1_3 (8) | 38% |
| C | 70 | 0.971 | 0.918 | 0.951-0.983 | 0.938-0.989 | 8 | 0.897-0.996 | 13 | 20190926_102042_1_2 (3), 20190925_134301_1_5 (2), 20190925_124612_1_8 (1) | 46% |
| D | 41 | 0.185 | 0.231 | 0.142-0.236 | 0.102-0.286 | 8 | 0.086-0.312 | 48 | 20190925_111757_1_2 (9), 20190925_124612_1_2 (5), 20190925_124612_1_3 (5) | 40% |

(B/C: hata = dron denmeyen; D: hata = dron denen yanlış iz)

**B: kontrasta göre dron recall** (kontrast = nesne bölgesi p95-p5, 0-255)

| kontrast | n | sekans | recall |
|---|---|---|---|
| 0-10 | 5 | 4 | 0.000 |
| 10-20 | 27 | 9 | 0.074 |
| 20-40 | 102 | 28 | 0.755 |
| 40-80 | 707 | 69 | 0.970 |
| 80-256 | 326 | 52 | 0.948 |

**C: kontrasta göre dron recall** (kontrast = nesne bölgesi p95-p5, 0-255)

| kontrast | n | sekans | recall |
|---|---|---|---|
| 10-20 | 5 | 3 | 0.000 |
| 20-40 | 15 | 14 | 0.667 |
| 40-80 | 321 | 58 | 0.997 |
| 80-256 | 103 | 33 | 0.981 |

![grafikler](grafikler.png)