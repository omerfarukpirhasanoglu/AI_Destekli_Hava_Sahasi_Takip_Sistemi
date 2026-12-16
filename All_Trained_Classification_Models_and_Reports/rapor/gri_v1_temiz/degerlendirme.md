# Değerlendirme: gri_v1_temiz

ağırlık `egitim_calisma/gri_v1/weights/best.pt` · veri `sv_tam_gri` · zor `zor_neg` · gri=True · gece eşiği 40

## val

**A: ana küme** (satır gerçek, sütun tahmin)

| gerçek \ tahmin | dron | kus | diger | recall |
|---|---|---|---|---|
| dron | 280 | 15 | 5 | 0.933 |
| kus | 8 | 288 | 4 | 0.960 |
| diger | 3 | 2 | 348 | 0.986 |

doğruluk 0.961; diger kırılımı: arka: n=300 recall=1.000, zor: n=53 recall=0.906

| küme | n | gece atılan | dron | kus | diger | ana oran (%95 GA) |
|---|---|---|---|---|---|---|
| B doğal GT dron (recall = dron diyen) | 670 | 1 | 640 | 2 | 28 | 0.955 (0.937-0.968) |
| C doğal DEDEKTÖR dron (recall) | 191 | 409 | 181 | 0 | 10 | 0.948 (0.906-0.971) |
| D zor negatifler (dron diyen = süzülemeyen) | 53 | 125 | 3 | 2 | 48 | 0.057 (0.019-0.154) |

**Eşik analizi** (pozitif: C; negatif: D+E) · AUC 0.984

| p(dron) ≥ | gerçek dron kabul | yanlış iz kabul |
|---|---|---|
| 0.5 | 0.948 | 0.057 |
| 0.7 | 0.932 | 0.038 |
| 0.8 | 0.916 | 0.038 |
| 0.9 | 0.885 | 0.038 |
| 0.95 | 0.864 | 0.038 |
| 0.99 | 0.796 | 0.019 |

kalibrasyon (doğal kümeler): ECE 0.036

**Sekans bazlı (kümeli) güven aralığı**: aynı sekansın kareleri bağımsız değil; etkin örnek sayısı ≈ sekans sayısı. Wilson dar, kümeli aralık gerçekçidir.

| küme | sekans | oran | Wilson | kümeli GA | hata sayısı | en çok hata veren 3 sekans (hata) | ilk 3'ün payı |
|---|---|---|---|---|---|---|---|
| B | 43 | 0.955 | 0.937-0.968 | 0.931-0.976 | 30 | 20190925_133630_1_9 (5), 20190925_101846_1_5 (4), 20190925_130434_1_2 (3) | 40% |
| C | 41 | 0.948 | 0.906-0.971 | 0.886-0.990 | 10 | 20190925_101846_1_5 (5), 20190925_133630_1_9 (2), 20190925_130434_1_8 (1) | 80% |
| D | 10 | 0.057 | 0.019-0.154 | 0.000-0.140 | 3 | 20190925_141417_1_1 (2), 20190925_140917_1_3 (1), 20190925_130434_1_2 (0) | 100% |

(B/C: hata = dron denmeyen; D: hata = dron denen yanlış iz)

**B: kontrasta göre dron recall** (kontrast = nesne bölgesi p95-p5, 0-255)

| kontrast | n | sekans | recall |
|---|---|---|---|
| 0-10 | 1 | 1 | 0.000 |
| 10-20 | 5 | 3 | 0.800 |
| 20-40 | 39 | 15 | 0.795 |
| 40-80 | 344 | 39 | 0.956 |
| 80-256 | 281 | 31 | 0.982 |

**C: kontrasta göre dron recall** (kontrast = nesne bölgesi p95-p5, 0-255)

| kontrast | n | sekans | recall |
|---|---|---|---|
| 20-40 | 10 | 9 | 0.800 |
| 40-80 | 108 | 32 | 0.935 |
| 80-256 | 73 | 25 | 0.986 |

## test

**A: ana küme** (satır gerçek, sütun tahmin)

| gerçek \ tahmin | dron | kus | diger | recall |
|---|---|---|---|---|
| dron | 285 | 12 | 3 | 0.950 |
| kus | 14 | 283 | 3 | 0.943 |
| diger | 50 | 19 | 558 | 0.890 |

doğruluk 0.918; diger kırılımı: arka: n=300 recall=0.997, zor: n=327 recall=0.792

| küme | n | gece atılan | dron | kus | diger | ana oran (%95 GA) |
|---|---|---|---|---|---|---|
| B doğal GT dron (recall = dron diyen) | 1167 | 0 | 1079 | 5 | 83 | 0.925 (0.908-0.938) |
| C doğal DEDEKTÖR dron (recall) | 444 | 156 | 428 | 0 | 16 | 0.964 (0.942-0.978) |
| D zor negatifler (dron diyen = süzülemeyen) | 260 | 173 | 38 | 8 | 214 | 0.146 (0.108-0.194) |
| E gerçek kuş (kus diyen) | 21 | 0 | 1 | 3 | 17 | 0.143 (0.050-0.346) |

**Eşik analizi** (pozitif: C; negatif: D+E) · AUC 0.987

| p(dron) ≥ | gerçek dron kabul | yanlış iz kabul |
|---|---|---|
| 0.5 | 0.964 | 0.135 |
| 0.7 | 0.964 | 0.121 |
| 0.8 | 0.964 | 0.096 |
| 0.9 | 0.962 | 0.085 |
| 0.95 | 0.957 | 0.064 |
| 0.99 | 0.953 | 0.021 |

kalibrasyon (doğal kümeler): ECE 0.089

**Sekans bazlı (kümeli) güven aralığı**: aynı sekansın kareleri bağımsız değil; etkin örnek sayısı ≈ sekans sayısı. Wilson dar, kümeli aralık gerçekçidir.

| küme | sekans | oran | Wilson | kümeli GA | hata sayısı | en çok hata veren 3 sekans (hata) | ilk 3'ün payı |
|---|---|---|---|---|---|---|---|
| B | 73 | 0.925 | 0.908-0.938 | 0.887-0.957 | 88 | 20190925_134301_1_7 (14), 20190925_134301_1_6 (11), 20190925_124612_1_3 (9) | 39% |
| C | 70 | 0.964 | 0.942-0.978 | 0.929-0.984 | 16 | 20190926_102042_1_2 (3), 20190925_134301_1_5 (2), 20190925_124612_1_8 (1) | 38% |
| D | 41 | 0.146 | 0.108-0.194 | 0.082-0.238 | 38 | 20190925_124612_1_3 (7), 20190926_095902_1_3 (4), 20190925_111757_1_9 (3) | 37% |

(B/C: hata = dron denmeyen; D: hata = dron denen yanlış iz)

**B: kontrasta göre dron recall** (kontrast = nesne bölgesi p95-p5, 0-255)

| kontrast | n | sekans | recall |
|---|---|---|---|
| 0-10 | 5 | 4 | 0.000 |
| 10-20 | 27 | 9 | 0.296 |
| 20-40 | 102 | 28 | 0.725 |
| 40-80 | 707 | 69 | 0.967 |
| 80-256 | 326 | 52 | 0.960 |

**C: kontrasta göre dron recall** (kontrast = nesne bölgesi p95-p5, 0-255)

| kontrast | n | sekans | recall |
|---|---|---|---|
| 10-20 | 5 | 3 | 0.000 |
| 20-40 | 15 | 14 | 0.533 |
| 40-80 | 321 | 58 | 0.994 |
| 80-256 | 103 | 33 | 0.981 |

![grafikler](grafikler.png)