## ir_compare: PT ↔ ONNX  (9070 kare, 8419 hedefli)

| metrik | PT | ONNX | Δ (ONNX−PT) |
|---|---|---|---|
| mAP50 (%) | 91.72 | 91.72 | -0.00 |
| mAP50-95 (%) | 47.48 | 47.48 | -0.00 |
| Recall @0.25 (%) | 89.52 | 89.52 | +0.00 |
| Precision @0.25 (%) | 93.20 | 93.20 | +0.00 |
| Yanlış alarm @0.25 (%) | 11.21 | 11.21 | +0.00 |
| Recall @0.5 (%) | 88.21 | 88.21 | +0.00 |
| Precision @0.5 (%) | 96.91 | 96.91 | +0.00 |
| Yanlış alarm @0.5 (%) | 7.53 | 7.53 | +0.00 |

### Tespit uyuşması (güven ≥ 0.25)

| ölçü | değer |
|---|---|
| PT tespitlerinin ONNX'te IoU≥0.5 karşılığı (%) | 100.00 |
| IoU≥0.9 karşılığı (%) | 100.00 |
| eşleşenlerde ortalama IoU | 1.0000 |
| ortalama / en büyük |Δgüven| | 0.0000 / 0.0000 |
| aynı tespit sayısı olan kareler (%) | 100.00 |
| yalnız PT'de / yalnız ONNX'te tespit | 0 / 0 |

### Eşleştirilmiş fark (güven ≥ 0.25, McNemar kesin test)

| kareler | PT iyi, ONNX kötü | ONNX iyi, PT kötü | p |
|---|---|---|---|
| hedefli (yakalama) | 0 | 0 | 1.000 |
| hedefsiz (alarm yok) | 0 | 0 | 1.000 |

### Altkümelerde recall @0.25 (%)

| altküme | img | seq | PT | ONNX | Δ |
|---|---|---|---|---|---|
| ALL | 9070 | 91 | 89.52 | 89.52 | +0.00 |
| attr:FM | 3224 | 31 | 89.31 | 89.31 | +0.00 |
| attr:LI | 1792 | 18 | 96.40 | 96.40 | +0.00 |
| attr:LR | 1526 | 15 | 91.63 | 91.63 | +0.00 |
| attr:OC | 305 | 2 | 99.43 | 99.43 | +0.00 |
| attr:OV | 2125 | 18 | 95.14 | 95.14 | +0.00 |
| attr:SV | 2003 | 18 | 83.18 | 83.18 | +0.00 |
| attr:TC | 6241 | 63 | 85.36 | 85.36 | +0.00 |
| attr:TC-EASY | 1326 | 14 | 96.96 | 96.96 | +0.00 |
| attr:TC-HARD | 1921 | 18 | 66.47 | 66.47 | +0.00 |
| attr:TC-MID | 2994 | 31 | 90.91 | 90.91 | +0.00 |
| attr:NO_TAG | 1238 | 13 | 99.51 | 99.51 | +0.00 |
| size:small(<34px) | 2787 | 64 | 82.42 | 82.42 | +0.00 |
| size:medium(34-40px) | 2822 | 66 | 90.57 | 90.57 | +0.00 |
| size:large(>=40px) | 2810 | 70 | 95.52 | 95.52 | +0.00 |

### Hız (ms/kare, tek kare)

| arka uç | ort. toplam | medyan | p95 | yalnız çıkarım |
|---|---|---|---|---|
| PT (otomatik) | 6.74 | 6.74 | 7.86 | 5.48 |
| ONNX (CPU) | 18.25 | 18.11 | 19.08 | 16.51 |

Dosya boyutu: PT 5.44 MB, ONNX 9.82 MB.
Ortam: {"ultralytics": "8.4.193", "onnxruntime": "1.32.0", "onnx_providers": ["CPUExecutionProvider"], "onnx_input_hw": [512, 640]}