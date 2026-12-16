# Değerlendirme: gri_v2

ağırlık `egitim_calisma/gri_v2/weights/best.pt` · veri `sv_tam_gri` · zor `zor_neg` · gri=True · gece eşiği 40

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
| C doğal DEDEKTÖR dron (recall) | 191 | 409 | 187 | 1 | 3 | 0.979 (0.947-0.992) |
| D zor negatifler (dron diyen = süzülemeyen) | 53 | 125 | 2 | 4 | 47 | 0.038 (0.010-0.128) |
| E gerçek kuş (kus diyen) | 1 | 0 | 0 | 0 | 1 | 0.000 (0.000-0.793) |

**Eşik analizi** (pozitif: C; negatif: D+E) · AUC 0.994

| p(dron) ≥ | gerçek dron kabul | yanlış iz kabul |
|---|---|---|
| 0.5 | 0.974 | 0.037 |
| 0.7 | 0.969 | 0.000 |
| 0.8 | 0.963 | 0.000 |
| 0.9 | 0.948 | 0.000 |
| 0.95 | 0.927 | 0.000 |
| 0.99 | 0.885 | 0.000 |

kalibrasyon (doğal kümeler): ECE 0.035

**Sekans bazlı (kümeli) güven aralığı**: aynı sekansın kareleri bağımsız değil; etkin örnek sayısı ≈ sekans sayısı. Wilson dar. Oturum (aynı kayıt = aynı sahne/ışık) bazlı aralık en temkinlisidir; 'sekans-makro' = sekans başına oranların ortalaması (uzun, kolay sekansların baskınlığını giderir).

| küme | sekans | oran | sekans-makro | Wilson | sekans-kümeli GA | oturum | oturum-kümeli GA | hata | en çok hata veren 3 sekans (hata) | ilk 3'ün payı |
|---|---|---|---|---|---|---|---|---|---|---|
| B | 43 | 0.967 | 0.963 | 0.951-0.978 | 0.949-0.982 | 17 | 0.941-0.985 | 22 | 20190925_183946_1_1 (4), 20190925_133630_1_9 (3), 20190925_140917_1_3 (2) | 41% |
| C | 41 | 0.979 | 0.976 | 0.947-0.992 | 0.952-1.000 | 16 | 0.947-1.000 | 4 | 20190925_133630_1_9 (2), 20190925_130434_1_8 (1), 20190926_183400_1_1 (1) | 100% |
| D | 10 | 0.038 | 0.067 | 0.010-0.128 | 0.000-0.109 | 8 | 0.000-0.103 | 2 | 20190925_130434_1_2 (1), 20190925_141417_1_1 (1), 20190925_131530_1_3 (0) | 100% |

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
| 20-40 | 10 | 9 | 0.800 |
| 40-80 | 108 | 32 | 0.991 |
| 80-256 | 73 | 25 | 0.986 |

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
| D zor negatifler (dron diyen = süzülemeyen) | 260 | 173 | 38 | 8 | 214 | 0.146 (0.108-0.194) |
| E gerçek kuş (kus diyen) | 20 | 0 | 2 | 17 | 1 | 0.850 (0.640-0.948) |

**Eşik analizi** (pozitif: C; negatif: D+E) · AUC 0.976

| p(dron) ≥ | gerçek dron kabul | yanlış iz kabul |
|---|---|---|
| 0.5 | 0.971 | 0.132 |
| 0.7 | 0.964 | 0.107 |
| 0.8 | 0.964 | 0.093 |
| 0.9 | 0.964 | 0.068 |
| 0.95 | 0.957 | 0.054 |
| 0.99 | 0.941 | 0.032 |

kalibrasyon (doğal kümeler): ECE 0.059

**Sekans bazlı (kümeli) güven aralığı**: aynı sekansın kareleri bağımsız değil; etkin örnek sayısı ≈ sekans sayısı. Wilson dar. Oturum (aynı kayıt = aynı sahne/ışık) bazlı aralık en temkinlisidir; 'sekans-makro' = sekans başına oranların ortalaması (uzun, kolay sekansların baskınlığını giderir).

| küme | sekans | oran | sekans-makro | Wilson | sekans-kümeli GA | oturum | oturum-kümeli GA | hata | en çok hata veren 3 sekans (hata) | ilk 3'ün payı |
|---|---|---|---|---|---|---|---|---|---|---|
| B | 73 | 0.920 | 0.920 | 0.903-0.935 | 0.880-0.955 | 8 | 0.848-0.965 | 93 | 20190925_134301_1_7 (14), 20190925_134301_1_6 (13), 20190925_124612_1_3 (8) | 38% |
| C | 70 | 0.971 | 0.922 | 0.951-0.983 | 0.938-0.989 | 8 | 0.896-0.998 | 13 | 20190926_102042_1_2 (3), 20190925_134301_1_5 (2), 20190925_134301_1_3 (1) | 46% |
| D | 41 | 0.146 | 0.211 | 0.108-0.194 | 0.077-0.240 | 8 | 0.058-0.256 | 38 | 20190925_124612_1_2 (6), 20190925_124612_1_3 (5), 20190926_095902_1_3 (5) | 42% |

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
| 20-40 | 15 | 14 | 0.600 |
| 40-80 | 321 | 58 | 0.997 |
| 80-256 | 103 | 33 | 0.990 |

![grafikler](grafikler.png)