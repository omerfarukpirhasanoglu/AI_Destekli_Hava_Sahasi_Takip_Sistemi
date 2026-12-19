## vis_compare: PT ↔ ONNX  (11209 kare, 7966 hedefli)

| metrik | PT | ONNX | Δ (ONNX−PT) |
|---|---|---|---|
| mAP50 (%) | 93.18 | 93.18 | +0.00 |
| mAP50-95 (%) | 53.14 | 53.14 | -0.00 |
| Recall @0.25 (%) | 87.60 | 87.60 | +0.00 |
| Precision @0.25 (%) | 96.92 | 96.92 | +0.00 |
| Yanlış alarm @0.25 (%) | 1.82 | 1.82 | +0.00 |
| Recall @0.5 (%) | 85.12 | 85.12 | +0.00 |
| Precision @0.5 (%) | 98.60 | 98.60 | +0.00 |
| Yanlış alarm @0.5 (%) | 0.74 | 0.74 | +0.00 |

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
| ALL | 11209 | 91 | 87.60 | 87.60 | +0.00 |
| attr:FM | 3734 | 31 | 86.78 | 86.78 | +0.00 |
| attr:LI | 1937 | 18 | 94.06 | 94.06 | +0.00 |
| attr:LR | 2196 | 15 | 86.50 | 86.50 | +0.00 |
| attr:OC | 384 | 2 | 88.89 | 88.89 | +0.00 |
| attr:OV | 2847 | 18 | 89.13 | 89.13 | +0.00 |
| attr:SV | 2679 | 18 | 82.39 | 82.39 | +0.00 |
| attr:TC | 7788 | 63 | 82.87 | 82.87 | +0.00 |
| attr:TC-EASY | 1351 | 14 | 95.19 | 95.19 | +0.00 |
| attr:TC-HARD | 2673 | 18 | 65.58 | 65.58 | +0.00 |
| attr:TC-MID | 3764 | 31 | 86.50 | 86.50 | +0.00 |
| attr:NO_TAG | 1706 | 13 | 99.03 | 99.03 | +0.00 |
| size:small(<28px) | 2655 | 59 | 86.63 | 86.63 | +0.00 |
| size:medium(28-33px) | 2654 | 56 | 85.61 | 85.61 | +0.00 |
| size:large(>=33px) | 2657 | 59 | 90.55 | 90.55 | +0.00 |

### Hız (ms/kare, tek kare)

| arka uç | ort. toplam | medyan | p95 | yalnız çıkarım |
|---|---|---|---|---|
| PT (otomatik) | 6.26 | 6.23 | 7.36 | 4.72 |
| ONNX (CPU) | 13.96 | 13.66 | 16.09 | 12.19 |

Dosya boyutu: PT 5.43 MB, ONNX 9.79 MB.
Ortam: {"ultralytics": "8.4.193", "onnxruntime": "1.32.0", "onnx_providers": ["CPUExecutionProvider"], "onnx_input_hw": [384, 640]}