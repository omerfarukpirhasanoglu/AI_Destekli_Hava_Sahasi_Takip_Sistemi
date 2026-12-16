"""Airwatch iz sınıflandırıcısı: `classify_track` için başvuru gerçeklemesi. Tek dosya, eğitim kodundan bağımsız (yalnız numpy + opencv + ultralytics ya da onnxruntime).
ÖNEMLİ: Bu çıktı bir ÖNERİDİR. Kesin bir "bu dron / bu kuş" hükmü değildir; karar her zaman operatöre aittir. Model hata yapabilir.

Kullanım:
    from siniflandirici import IzSiniflandirici, kirp
    clf = IzSiniflandirici("model/airwatch_cls_v1.onnx")                     # .onnx ise yanındaki .json (model kartı) okunur; .pt ise ultralytics gerekir
    crops = [kirp(frame_bgr, d.cx, d.cy, d.w, d.h) for frame_bgr, d in izin_noktalari]  # NORMALİZE (0-1) merkez-xywh kutu -> 96x96 kırpma
    sonuc = clf.sinifla_iz(crops)                                             # dict (aşağıda)

Çıktı alanları:
    durum                 "yuksek" | "orta" | "dusuk" | "degerlendirilemedi"       (dron olasılığı düzeyi; kesin hüküm değil)
    dron_olasiligi        kalibre ortalama p(dron) (0-1) ya da None; ham güven DEĞİL, yaklaşık düzey olarak yorumlanmalı
    kus_benzeri_olasiligi ortalama p(kuş) (0-1) ya da None; yalnızca zayıf ipucu
    ipucu                 "dron_olabilir" | "kus_benzeri_olabilir" | None
    kare_sayisi / karar_verilen_kare   verilen kırpma sayısı / kapsam içi (gündüz + yeterli kontrast) kırpma sayısı
    neden                 durum 'degerlendirilemedi' ise: "gece" | "dusuk_kontrast" | "kirpma_yok"
    uyari                 sabit metin: öneri niteliğindedir, karar operatöre aittir
Kapsam: yalnızca görünür sensör, gündüz. Gece/IR izleri ve düşük kontrastlı kırpmalar için karar verilmez."""
import json
from pathlib import Path
import cv2, numpy as np

UYARI = "Öneri niteliğindedir; sınıflandırıcı hata yapabilir, karar operatöre aittir."
SINIFLAR = ["dron", "kus", "diger"]

def kirp(frame_bgr, cx, cy, w, h, S=96, k=1.6):
    """Normalize (0-1) merkez-xywh kutudan eğitimdeki kadrajla (1.6x bağlam, 96 px, kenarda yansıtma) kırpma."""
    H, W = frame_bgr.shape[:2]; x, y, bw, bh = (cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H
    s = max(bw, bh) * k + 8; mx, my = x + bw / 2, y + bh / 2
    x0, y0 = int(round(mx - s / 2)), int(round(my - s / 2)); x1, y1 = int(x0 + s), int(y0 + s); pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad: frame_bgr = cv2.copyMakeBorder(frame_bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT); x0 += pad; y0 += pad; x1 += pad; y1 += pad
    return cv2.resize(frame_bgr[y0:y1, x0:x1], (S, S), interpolation=cv2.INTER_AREA)

def halka_gri(img):
    h, w = img.shape[:2]; rw = max(2, int(0.08 * min(h, w))); r = np.zeros((h, w), bool); r[:rw, :] = r[-rw:, :] = True; r[:, :rw] = r[:, -rw:] = True
    return float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[r]))

def kontrast(img):
    S = img.shape[0]; g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); c0, c1 = int(.19 * S), int(.81 * S); gc = g[c0:c1, c0:c1]
    return float(np.percentile(gc, 95) - np.percentile(gc, 5))

def _temp(P, T):
    L = np.log(np.clip(P, 1e-9, 1)) / T; L -= L.max(1, keepdims=True); E = np.exp(L); return E / E.sum(1, keepdims=True)

class IzSiniflandirici:
    def __init__(self, agirlik, gri=None, T=None, kontrast_esik=None, gece_esik=None, yuksek=None, orta=None, max_kare=None, imgsz=None, siniflar=None, saglayici=None):
        p = Path(agirlik); kart = {}
        if p.suffix == ".onnx" and p.with_suffix(".json").exists(): kart = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        g = lambda v, n, d: v if v is not None else kart.get(n, d)
        self.gri, self.T, self.kontrast_esik, self.gece_esik = g(gri, "gri", True), g(T, "T", 1.0), g(kontrast_esik, "kontrast_esik", 40.0), g(gece_esik, "gece_esik", 40.0)
        self.yuksek, self.orta, self.max_kare, self.imgsz = g(yuksek, "yuksek", 0.9), g(orta, "orta", 0.5), g(max_kare, "max_kare", 9), g(imgsz, "imgsz", 96)
        self.siniflar = g(siniflar, "siniflar", SINIFLAR); self._pt = self._ort = None
        if p.suffix == ".onnx":
            import onnxruntime as ort
            prov = saglayici or [x for x in ("CUDAExecutionProvider", "CPUExecutionProvider") if x in ort.get_available_providers()]
            self._ort = ort.InferenceSession(str(p), providers=prov); self._in = self._ort.get_inputs()[0].name
            self._idx = kart.get("sinif_indeks_pt")                                   # ONNX çıktısı eğitimdeki sınıf sırasındadır (alfabetik: diger, dron, kus); [dron, kus, diger] sırasına çevrilir
            if self._idx is None: raise ValueError(f"{p.with_suffix('.json')} (model kartı) yok ya da 'sinif_indeks_pt' içermiyor: sınıf sırası bilinemez")
        else:
            from ultralytics import YOLO
            self._pt = YOLO(str(p)); names = {v: k for k, v in self._pt.names.items()}
            self.siniflar = [c for c in SINIFLAR if c in names]; self._idx = [names[c] for c in self.siniflar]
        self.i_dron, self.i_kus = self.siniflar.index("dron"), self.siniflar.index("kus")

    def _prob(self, crops):
        ims = [cv2.cvtColor(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) if self.gri else c for c in crops]
        ims = [c if c.shape[:2] == (self.imgsz, self.imgsz) else cv2.resize(c, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA) for c in ims]
        if self._pt is not None:
            P = [r.probs.data.cpu().numpy()[self._idx] for r in self._pt.predict(ims, imgsz=self.imgsz, verbose=False)]; return np.array(P)
        x = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in ims]).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        o = np.concatenate([self._ort.run(None, {self._in: x[i:i + 1]})[0] for i in range(len(x))]).astype(np.float64)       # ONNX statik batch=1: kırpma başına bir çağrı (en çok max_kare)
        if not np.allclose(o.sum(1), 1.0, atol=1e-3): o = np.exp(o - o.max(1, keepdims=True)); o /= o.sum(1, keepdims=True)
        return o[:, self._idx]

    def kapsam(self, crop):
        """None = kapsam içi; aksi halde neden."""
        if halka_gri(crop) < self.gece_esik: return "gece"
        if kontrast(crop) < self.kontrast_esik: return "dusuk_kontrast"
        return None

    def sinifla_iz(self, crops):
        n = len(crops); base = {"durum": "degerlendirilemedi", "dron_olasiligi": None, "kus_benzeri_olasiligi": None, "ipucu": None, "kare_sayisi": n, "karar_verilen_kare": 0, "neden": None, "uyari": UYARI}
        if n == 0: base["neden"] = "kirpma_yok"; return base
        if n > self.max_kare: crops = [crops[i] for i in np.linspace(0, n - 1, self.max_kare).round().astype(int)]      # iz boyunca eşit aralıklı
        nedenler = [self.kapsam(c) for c in crops]; ok = [c for c, nd in zip(crops, nedenler) if nd is None]
        if not ok:
            base["neden"] = "gece" if sum(nd == "gece" for nd in nedenler) >= len(nedenler) / 2 else "dusuk_kontrast"; return base
        P = _temp(self._prob(ok), self.T); pd, pk = float(P[:, self.i_dron].mean()), float(P[:, self.i_kus].mean())
        durum = "yuksek" if pd >= self.yuksek else "orta" if pd >= self.orta else "dusuk"
        ipucu = "dron_olabilir" if durum in ("yuksek", "orta") else "kus_benzeri_olabilir" if pk >= 0.5 else None
        base.update(durum=durum, dron_olasiligi=round(pd, 3), kus_benzeri_olasiligi=round(pk, 3), ipucu=ipucu, karar_verilen_kare=len(ok)); return base
