"""ONNX dedektörü: (onnxruntime + numpy + opencv). Dışa aktarma doğrulamasında, PT-ONNX karşılaştırmasında
ve ileride simülasyonda canlı çıkarımda aynı kod kullanılır.

Desteklenen çıktı biçimleri (tek sınıflı model varsayımı):
  e2e : (1, N, 6)   [x1, y1, x2, y2, conf, cls]  girdi pikselinde  -> NMS gerekmez (YOLO26 varsayılanı)
  raw : (1, 5, A)   [cx, cy, w, h, conf]         girdi pikselinde  -> NMS burada yapılır
Biçim farklı çıkarsa PT ile uyuşma düşük çıkar; compare_pt_onnx.py bunu raporda gösterir."""
import ctypes
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .core import Det

_CUDA_READY = False
_LOCK = threading.Lock()
_SESSIONS = {}          # (yol, mtime, sağlayıcılar, thread) -> InferenceSession; aynı model her koşuda yeniden yüklenmez


def _nvidia_roots():
    """pip ile kurulan NVIDIA kütüphanelerinin olası kökleri (sanal ortamın python sürümünden bağımsız)."""
    import sysconfig
    roots = []
    for key in ("purelib", "platlib"):
        p = Path(sysconfig.get_paths()[key]) / "nvidia"
        if p.is_dir():
            roots.append(p)
    for extra in os.environ.get("AIRWATCH_NVIDIA_DIR", "").split(os.pathsep):
        if extra and Path(extra).is_dir():
            roots.append(Path(extra))
    return roots


def _add_nvidia_library_paths():
    """CUDA/cuDNN paylaşımlı kütüphanelerini ONNX Runtime'a görünür yapar (bir kez). Önce ORT'nin kendi
    preload_dlls'i, olmazsa pip 'nvidia' paketlerini elle yükler. Başarısızlık sessizdir; sonuç `OnnxDetector.fallback` ile görünür."""
    global _CUDA_READY
    if _CUDA_READY:
        return
    _CUDA_READY = True
    try:
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
            return
    except Exception:
        pass
    if sys.platform != "linux":
        return
    for root in _nvidia_roots():
        dirs = [str(p) for p in root.rglob("lib") if p.is_dir()]
        if dirs:
            old = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(dirs + ([old] if old else [])))
        for p in sorted(root.rglob("*.so*")):
            if p.is_file():
                try:
                    ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def available_providers():
    import onnxruntime as ort
    return ort.get_available_providers()


def rect_shape(h0, w0, imgsz=640, stride=32):

    r = min(imgsz / h0, imgsz / w0)
    nh, nw = round(h0 * r), round(w0 * r)
    return nh + (imgsz - nh) % stride, nw + (imgsz - nw) % stride


def letterbox(img, H, W):
    h0, w0 = img.shape[:2]
    r = min(H / h0, W / w0)
    nh, nw = round(h0 * r), round(w0 * r)
    if (nh, nw) != (h0, w0):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dh, dw = (H - nh) / 2, (W - nw) / 2
    top, bottom, left, right = round(dh - 0.1), round(dh + 0.1), round(dw - 0.1), round(dw + 0.1)
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, r, left, top


def nms(boxes, scores, iou_thr):
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        iw = np.clip(np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0]), 0, None)
        ih = np.clip(np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1]), 0, None)
        inter = iw * ih
        a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        b = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        order = rest[inter / np.maximum(a + b - inter, 1e-9) <= iou_thr]
    return keep


class OnnxDetector:
    """conf = tespit KABUL TABANI: bunun altı hiç üretilmez. İzleyicinin det_thr'si bu tabandan düşük olamaz
    (düşükse `scenario.threshold_warnings` uyarı üretir). Varsayılan 0.001 mAP içindir; canlı kullanımda 0.05 önerilir."""

    def __init__(self, path, provider="cpu", conf=0.001, iou=0.7, max_det=300, imgsz=640, threads=None):
        if provider not in ("cpu", "cuda", "auto"):
            raise ValueError(f"provider cpu|cuda|auto olmalı: {provider!r}")
        if provider != "cpu":
            _add_nvidia_library_paths()
        import onnxruntime as ort
        avail = ort.get_available_providers()
        want = {"cpu": ["CPUExecutionProvider"], "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "auto": ["CUDAExecutionProvider", "CPUExecutionProvider"]}[provider]
        use = [p for p in want if p in avail] or ["CPUExecutionProvider"]
        path = Path(path)
        key = (str(path.resolve()), path.stat().st_mtime_ns, tuple(use), threads)
        with _LOCK:
            sess = _SESSIONS.get(key)
            if sess is None:
                so = ort.SessionOptions()
                if threads:
                    so.intra_op_num_threads = threads
                sess = _SESSIONS[key] = ort.InferenceSession(str(path), so, providers=use)
        self.sess, self.path, self.requested = sess, path, provider
        self.providers = self.sess.get_providers()
        self.cuda_active = "CUDAExecutionProvider" in self.providers
        # auto istendi ama CUDA devrede değil -> CPU'ya düşme görünür olsun (uyarı); cuda istendiyse aşağıda hata
        self.fallback = provider in ("cuda", "auto") and not self.cuda_active
        self.fallback_reason = None
        if self.fallback:
            self.fallback_reason = ("onnxruntime-gpu kurulu değil" if "CUDAExecutionProvider" not in avail
                                    else "CUDA/cuDNN kütüphaneleri yüklenemedi")
            if provider == "cuda":                       # katı mod: GPU istendiyse CPU'ya sessizce düşme, açıkça hata ver
                raise RuntimeError(f"provider=cuda istendi ama CUDA kullanılamıyor ({self.fallback_reason}). "
                                   "CPU'ya düşmeye izin vermek için provider: auto kullan.")
        inp = self.sess.get_inputs()[0]
        self.name, self.half = inp.name, "float16" in inp.type
        self.meta = dict(self.sess.get_modelmeta().custom_metadata_map)
        s = inp.shape
        self.static = isinstance(s[2], int) and isinstance(s[3], int)
        self.H, self.W = (s[2], s[3]) if self.static else (None, None)
        self.conf, self.iou, self.max_det, self.imgsz = conf, iou, max_det, imgsz
        self.fmt, self.last_ms = None, {}

    def info(self):
        return {"model": self.path.name, "requested_provider": self.requested, "provider": "cuda" if self.cuda_active else "cpu",
                "fallback": self.fallback, "fallback_reason": self.fallback_reason,
                "conf_floor": self.conf, "iou": self.iou, "imgsz": self.imgsz}

    def detect(self, img):
        t0 = time.perf_counter()
        h0, w0 = img.shape[:2]
        H, W = (self.H, self.W) if self.static else rect_shape(h0, w0, self.imgsz)
        lb, r, left, top = letterbox(img, H, W)
        x = (np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0)
        x = x.astype(np.float16) if self.half else x
        t1 = time.perf_counter()
        out = self.sess.run(None, {self.name: x})[0]
        t2 = time.perf_counter()
        dets = self._post(out, r, left, top, h0, w0)
        self.last_ms = {"pre": (t1 - t0) * 1e3, "run": (t2 - t1) * 1e3, "post": (time.perf_counter() - t2) * 1e3}
        return dets

    def _post(self, out, r, left, top, h0, w0):
        o = np.asarray(out, dtype=np.float32)
        o = o[0] if o.ndim == 3 else o
        if o.shape[1] == 6:                                          # e2e: (N, 6) xyxy
            self.fmt = "e2e"
            o = o[o[:, 4] >= self.conf]
            x1, y1, x2, y2, conf = o[:, 0], o[:, 1], o[:, 2], o[:, 3], o[:, 4]
        else:                                                        # raw: (C, A) -> (A, C), cxcywh
            self.fmt = "raw"
            o = o.T if o.shape[0] < o.shape[1] else o
            sc = o[:, 4:].max(1)
            m = sc >= self.conf
            o, conf = o[m], sc[m]
            x1, y1, x2, y2 = o[:, 0] - o[:, 2] / 2, o[:, 1] - o[:, 3] / 2, o[:, 0] + o[:, 2] / 2, o[:, 1] + o[:, 3] / 2
            if len(conf):
                k = nms(np.stack([x1, y1, x2, y2], 1), conf, self.iou)
                x1, y1, x2, y2, conf = x1[k], y1[k], x2[k], y2[k], conf[k]
        x1, x2 = np.clip((x1 - left) / r, 0, w0), np.clip((x2 - left) / r, 0, w0)
        y1, y2 = np.clip((y1 - top) / r, 0, h0), np.clip((y2 - top) / r, 0, h0)
        res = [Det(float(c), float((a + b) / 2 / w0), float((d + e) / 2 / h0), float((b - a) / w0), float((e - d) / h0))
               for c, a, d, b, e in zip(conf, x1, y1, x2, y2) if b > a and e > d]
        res.sort(key=lambda d: -d.conf)
        return res[:self.max_det]


class OnnxSequenceDetector:
    """SequenceSource karelerini ONNX dedektörüne verir; kaynak etiketi bu sınıfa dahil değildir."""
    name = "onnx"

    def __init__(self, source, path, **kwargs):
        self.source = source
        self.detector = OnnxDetector(path, **kwargs)
        self.last_ms = {}

    def info(self):
        return self.detector.info()

    def detect(self, i):
        t0 = time.perf_counter()
        frame = self.source.frame(i)
        dec = (time.perf_counter() - t0) * 1e3
        if frame is None:
            self.last_ms = {"decode": dec}
            return []
        dets = self.detector.detect(frame)
        self.last_ms = {"decode": dec, **self.detector.last_ms}
        return dets
