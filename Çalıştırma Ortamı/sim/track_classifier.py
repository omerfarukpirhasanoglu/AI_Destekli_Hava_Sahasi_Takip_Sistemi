"""İz sınıflandırıcısı (classify_track): bir izin kırpmalarından "dron / kuş benzeri olabilir mi" konusunda ÖNERİ üretir.

ÖNEMLİ: çıktı kesin hüküm değildir ("bu dron / bu kuş" demez); model yanılabilir; karar her zaman operatöre aittir.
Otomatik veto/onay için kullanılmaz; yalnızca operatöre ve asistana ek bilgidir.

Model paketi: aa/All_Trained_Classification_Models_and_Reports/onnx/{classifier.onnx, classifier.json, ENTEGRASYON.md}
  (AIRWATCH_CLASSIFIER ortam değişkeniyle başka bir .onnx gösterilebilir; yanında model kartı .json ZORUNLUDUR: ONNX sınıf sırası alfabetiktir).
Sayısal davranış paketteki başvuru gerçeklemesiyle (Classifier.py / siniflandirici) birebir aynıdır: aynı kırpma kadrajı (1.6x bağlam, 96 px, yansıtma),
gri dönüşüm, kapsam kuralları (gece: halka grisi < 40, düşük kontrast: kontrast < 40), kare ortalaması, eşikler (yüksek 0.9 / orta 0.5).
ENTEGRASYON.md'deki iki kural burada eklidir (başvuru kodunda yoktu): görünür olmayan sensörde karar verilmez (`sensor_kapsam_disi`) ve
kapsam içi kare sayısı `min_kare`'den (3) azsa karar verilmez (`yetersiz_kare`).

Nedensellik: izin yalnızca şu ana kadarki (ts <= now) noktaları kullanılır. Gerçek referans (eval.db) kullanılmaz."""
import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np

UYARI = "Öneri niteliğindedir; sınıflandırıcı hata yapabilir, karar operatöre aittir."
SINIFLAR = ["dron", "kus", "diger"]
CLASSIFIER_DIRNAME = "All_Trained_Classification_Models_and_Reports"
_LOCK = threading.Lock()
_CLF = {}                     # model yolu -> IzSiniflandirici (oturum bir kez yüklenir)
_CACHE = {}                   # (db, iz, kullanılan nokta sayısı) -> sonuç (aynı soru tekrarında video yeniden okunmaz)


# ---------------------------------------------------------------- başvuru gerçeklemesiyle aynı ön işleme
def kirp(frame_bgr, cx, cy, w, h, S=96, k=1.6):
    """Normalize (0-1) merkez-xywh kutudan eğitimdeki kadrajla (1.6x bağlam, 96 px, kenarda yansıtma) kırpma."""
    H, W = frame_bgr.shape[:2]
    x, y, bw, bh = (cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H
    s = max(bw, bh) * k + 8
    mx, my = x + bw / 2, y + bh / 2
    x0, y0 = int(round(mx - s / 2)), int(round(my - s / 2))
    x1, y1 = int(x0 + s), int(y0 + s)
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        frame_bgr = cv2.copyMakeBorder(frame_bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        x0 += pad; y0 += pad; x1 += pad; y1 += pad
    return cv2.resize(frame_bgr[y0:y1, x0:x1], (S, S), interpolation=cv2.INTER_AREA)


def halka_gri(img):
    h, w = img.shape[:2]
    rw = max(2, int(0.08 * min(h, w)))
    r = np.zeros((h, w), bool)
    r[:rw, :] = r[-rw:, :] = True
    r[:, :rw] = r[:, -rw:] = True
    return float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[r]))


def kontrast(img):
    S = img.shape[0]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    c0, c1 = int(.19 * S), int(.81 * S)
    gc = g[c0:c1, c0:c1]
    return float(np.percentile(gc, 95) - np.percentile(gc, 5))


def _temp(P, T):
    L = np.log(np.clip(P, 1e-9, 1)) / T
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


# ---------------------------------------------------------------- model
def model_path():
    if os.environ.get("AIRWATCH_CLASSIFIER"):
        return Path(os.environ["AIRWATCH_CLASSIFIER"])
    return Path(__file__).resolve().parents[2] / CLASSIFIER_DIRNAME / "onnx" / "classifier.onnx"


class IzSiniflandirici:
    def __init__(self, agirlik, provider="auto"):
        p = Path(agirlik)
        kart_p = p.with_suffix(".json")
        if not kart_p.exists():
            raise ValueError(f"{kart_p} (model kartı) yok: ONNX sınıf sırası bilinemez")
        kart = json.loads(kart_p.read_text(encoding="utf-8"))
        if kart.get("sinif_indeks_pt") is None:
            raise ValueError(f"{kart_p} 'sinif_indeks_pt' içermiyor: sınıf sırası bilinemez")
        self.kart, self.path = kart, p
        self.gri, self.T = kart.get("gri", True), kart.get("T", 1.0)
        self.kontrast_esik, self.gece_esik = kart.get("kontrast_esik", 40.0), kart.get("gece_esik", 40.0)
        self.yuksek, self.orta = kart.get("yuksek", 0.9), kart.get("orta", 0.5)
        self.max_kare, self.min_kare, self.imgsz = kart.get("max_kare", 9), kart.get("min_kare", 3), kart.get("imgsz", 96)
        self.siniflar = kart.get("siniflar", SINIFLAR)
        self._idx = kart["sinif_indeks_pt"]                          # ONNX çıktısı alfabetik (diger, dron, kus) -> [dron, kus, diger]
        self.i_dron, self.i_kus = self.siniflar.index("dron"), self.siniflar.index("kus")
        if provider != "cpu":
            from .onnx_detector import _add_nvidia_library_paths     # dedektörle aynı CUDA kütüphane yükleme yolu
            _add_nvidia_library_paths()
        import onnxruntime as ort
        avail = ort.get_available_providers()
        want = ["CPUExecutionProvider"] if provider == "cpu" else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._ort = ort.InferenceSession(str(p), providers=[x for x in want if x in avail] or ["CPUExecutionProvider"])
        self._in = self._ort.get_inputs()[0].name
        self.provider = "cuda" if "CUDAExecutionProvider" in self._ort.get_providers() else "cpu"

    def info(self):
        return {"model": str(self.path), "provider": self.provider, "kapsam": self.kart.get("kapsam"), "esikler": {"yuksek": self.yuksek, "orta": self.orta},
                "min_kare": self.min_kare, "max_kare": self.max_kare}

    def _prob(self, crops):
        ims = [cv2.cvtColor(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) if self.gri else c for c in crops]
        ims = [c if c.shape[:2] == (self.imgsz, self.imgsz) else cv2.resize(c, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA) for c in ims]
        x = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in ims]).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        o = np.concatenate([self._ort.run(None, {self._in: x[i:i + 1]})[0] for i in range(len(x))]).astype(np.float64)   # statik batch=1
        if not np.allclose(o.sum(1), 1.0, atol=1e-3):
            o = np.exp(o - o.max(1, keepdims=True)); o /= o.sum(1, keepdims=True)
        return o[:, self._idx]

    def kapsam(self, crop):
        """None = kapsam içi; aksi halde neden."""
        if halka_gri(crop) < self.gece_esik:
            return "gece"
        if kontrast(crop) < self.kontrast_esik:
            return "dusuk_kontrast"
        return None

    def sinifla_iz(self, crops, sensor="visible"):
        n = len(crops)
        base = {"durum": "degerlendirilemedi", "dron_olasiligi": None, "kus_benzeri_olasiligi": None, "ipucu": None, "kare_sayisi": n,
                "karar_verilen_kare": 0, "neden": None, "uyari": UYARI}
        if sensor != "visible":
            base["neden"] = "sensor_kapsam_disi"
            return base
        if n == 0:
            base["neden"] = "kirpma_yok"
            return base
        if n > self.max_kare:
            crops = [crops[i] for i in np.linspace(0, n - 1, self.max_kare).round().astype(int)]      # iz boyunca eşit aralıklı
        nedenler = [self.kapsam(c) for c in crops]
        ok = [c for c, nd in zip(crops, nedenler) if nd is None]
        if not ok:
            base["neden"] = "gece" if sum(nd == "gece" for nd in nedenler) >= len(nedenler) / 2 else "dusuk_kontrast"
            return base
        if len(ok) < self.min_kare:
            base.update(neden="yetersiz_kare", karar_verilen_kare=len(ok))
            return base
        P = _temp(self._prob(ok), self.T)
        pd, pk = float(P[:, self.i_dron].mean()), float(P[:, self.i_kus].mean())
        durum = "yuksek" if pd >= self.yuksek else "orta" if pd >= self.orta else "dusuk"
        ipucu = "dron_olabilir" if durum in ("yuksek", "orta") else "kus_benzeri_olabilir" if pk >= 0.5 else None
        base.update(durum=durum, dron_olasiligi=round(pd, 3), kus_benzeri_olasiligi=round(pk, 3), ipucu=ipucu, karar_verilen_kare=len(ok))
        return base


def get_classifier(path=None):
    """Paylaşılan örnek (oturum bir kez yüklenir). Model yoksa / yüklenemezse RuntimeError."""
    p = Path(path or model_path())
    with _LOCK:
        if str(p) not in _CLF:
            if not p.exists():
                raise RuntimeError(f"sınıflandırıcı modeli bulunamadı: {p}")
            _CLF[str(p)] = IzSiniflandirici(p)
        return _CLF[str(p)]


def status():
    """Arayüz/pano için: model var mı, yüklü mü, hangi sağlayıcı."""
    p = model_path()
    loaded = _CLF.get(str(p))
    return {"model": str(p), "exists": p.exists(), "card": p.with_suffix(".json").exists(), "loaded": loaded is not None,
            "provider": loaded.provider if loaded else None, "size_mb": round(p.stat().st_size / 2**20, 1) if p.exists() else None}


# ---------------------------------------------------------------- iz -> kareler -> kırpmalar
def _meta(con):
    return dict(con.execute("SELECT key, value FROM meta").fetchall())


def dataset_roots():
    env = os.environ.get("AIRWATCH_DATASET_ROOTS")
    roots = [Path(x) for x in env.split(os.pathsep) if x] if env else []
    return roots + [Path(__file__).resolve().parents[2] / "drone detect"]


def video_for(con, sensor, clip):
    """Önce koşunun kaydettiği yol (meta 'videos'), yoksa (eski koşular) veri seti klasörlerinde klip adıyla arama."""
    try:
        vids = json.loads(_meta(con).get("videos") or "{}")
    except ValueError:
        vids = {}
    p = vids.get(f"{sensor}/{clip}")
    if p and Path(p).exists():
        return Path(p)
    for root in dataset_roots():
        for split in ("test", "val", "train"):
            for ext in (".mp4", ".avi"):
                q = root / split / clip / f"{sensor}{ext}"
                if q.exists():
                    return q
    return None


def track_crops(con, now_iso, track_id, max_kare=9):
    """İzin şu ana kadarki noktalarından (ts <= now) en çok max_kare tanesi, iz boyunca eşit aralıklı: (kırpmalar, sensör, klip, nokta sayısı)."""
    tr = con.execute("SELECT sensor, clip FROM tracks WHERE track_id=?", (track_id,)).fetchone()
    if tr is None:
        return None, None, None, 0
    sensor, clip = tr[0], tr[1]
    pts = con.execute("SELECT frame, cx, cy, w, h FROM track_points WHERE track_id=? AND ts<=? ORDER BY frame", (track_id, now_iso)).fetchall()
    if sensor != "visible" or not pts:
        return [], sensor, clip, len(pts)
    sel = [pts[i] for i in np.unique(np.linspace(0, len(pts) - 1, min(max_kare, len(pts))).round().astype(int))]
    vp = video_for(con, sensor, clip)
    if vp is None:
        raise RuntimeError(f"video bulunamadı ({sensor}/{clip})")
    cap = cv2.VideoCapture(str(vp))
    crops = []
    try:
        for fr, cx, cy, w, h in sel:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fr))
            ok, f = cap.read()
            if ok:
                crops.append(kirp(f, cx, cy, w, h))
    finally:
        cap.release()
    return crops, sensor, clip, len(pts)


def classify_track(con, now_iso, track_id):
    """Sonuç sözlüğü (sinifla_iz alanları + track_id, sensor, clip, nokta_sayisi). Model/video sorununda {'hata': ...}."""
    db = con.execute("PRAGMA database_list").fetchone()[2]
    n_pts = con.execute("SELECT COUNT(*) FROM track_points WHERE track_id=? AND ts<=?", (track_id, now_iso)).fetchone()[0]
    key = (db, track_id, n_pts)
    if key in _CACHE:
        return _CACHE[key]
    try:
        clf = get_classifier()
        crops, sensor, clip, n = track_crops(con, now_iso, track_id, clf.max_kare)
        if sensor is None:
            return {"hata": f"#{track_id} izi yok"}
        res = {**clf.sinifla_iz(crops, sensor), "track_id": track_id, "sensor": sensor, "clip": clip, "nokta_sayisi": n, "provider": clf.provider}
    except Exception as e:
        return {"hata": str(e), "track_id": track_id}
    _CACHE[key] = res
    return res
