# Değerlendirme: renk_v1

ağırlık `egitim_calisma/renk_v1/weights/best.pt` · veri `sv_tam_renk` · zor `zor_neg` · gri=False · gece eşiği 40

## val

**A: ana küme** (satır gerçek, sütun tahmin)

| gerçek \ tahmin | dron | kus | diger | recall |
|---|---|---|---|---|
| dron | 285 | 13 | 2 | 0.950 |
| kus | 9 | 288 | 3 | 0.960 |
| diger | 2 | 0 | 351 | 0.994 |

doğruluk 0.970; diger kırılımı: arka: n=300 recall=1.000, zor: n=53 recall=0.962

| küme | n | gece atılan | dron | kus | diger | ana oran (%95 GA) |
|---|---|---|---|---|---|---|
| B doğal GT dron (recall = dron diyen) | 670 | 1 | 634 | 5 | 31 | 0.946 (0.927-0.961) |
| C doğal DEDEKTÖR dron (recall) | 191 | 409 | 186 | 0 | 5 | 0.974 (0.940-0.989) |
| D zor negatifler (dron diyen = süzülemeyen) | 53 | 125 | 2 | 0 | 51 | 0.038 (0.010-0.128) |

**Eşik analizi** (pozitif: C; negatif: D+E) · AUC 0.991

| p(dron) ≥ | gerçek dron kabul | yanlış iz kabul |
|---|---|---|
| 0.5 | 0.969 | 0.038 |
| 0.7 | 0.948 | 0.019 |
| 0.8 | 0.948 | 0.000 |
| 0.9 | 0.932 | 0.000 |
| 0.95 | 0.895 | 0.000 |
| 0.99 | 0.843 | 0.000 |

kalibrasyon (doğal kümeler): ECE 0.021

## test

**A: ana küme** (satır gerçek, sütun tahmin)

| gerçek \ tahmin | dron | kus | diger | recall |
|---|---|---|---|---|
| dron | 284 | 15 | 1 | 0.947 |
| kus | 6 | 292 | 2 | 0.973 |
| diger | 44 | 18 | 565 | 0.901 |

doğruluk 0.930; diger kırılımı: arka: n=300 recall=0.997, zor: n=327 recall=0.813

| küme | n | gece atılan | dron | kus | diger | ana oran (%95 GA) |
|---|---|---|---|---|---|---|
| B doğal GT dron (recall = dron diyen) | 1167 | 0 | 1054 | 19 | 94 | 0.903 (0.885-0.919) |
| C doğal DEDEKTÖR dron (recall) | 444 | 156 | 430 | 0 | 14 | 0.968 (0.948-0.981) |
| D zor negatifler (dron diyen = süzülemeyen) | 327 | 173 | 43 | 18 | 266 | 0.131 (0.099-0.172) |
| E gerçek kuş (kus diyen) | 1 | 0 | 0 | 0 | 1 | 0.000 (0.000-0.793) |

**Eşik analizi** (pozitif: C; negatif: D+E) · AUC 0.982

| p(dron) ≥ | gerçek dron kabul | yanlış iz kabul |
|---|---|---|
| 0.5 | 0.968 | 0.128 |
| 0.7 | 0.966 | 0.095 |
| 0.8 | 0.964 | 0.085 |
| 0.9 | 0.955 | 0.076 |
| 0.95 | 0.941 | 0.058 |
| 0.99 | 0.919 | 0.027 |

kalibrasyon (doğal kümeler): ECE 0.068

![grafikler](grafikler.png)