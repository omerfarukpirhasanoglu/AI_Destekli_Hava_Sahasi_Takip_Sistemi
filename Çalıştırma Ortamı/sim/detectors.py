"""Dedektör arayüzü: detect(frame_idx) -> [Det]

Çalışma zamanında yalnızca GERÇEK model çıktıları kullanılır: onnx (canlı), cache (onnx çıktısının kaydı), noisy (ikisinin üstüne hata).
Gerçek referansı (GT) dedektör diye veren 'oracle' yalnızca testlerde kayıtlıdır (tests/helpers.py)."""
import math
import random

from .cachefmt import read_cache
from .core import Det


class CacheDetector:
    """make_det_cache.py çıktısını okur: gerçek modelin tespitleri, deterministik tekrar oynatma."""
    name = "cache"

    def __init__(self, path, expect_n=None):
        self.meta, self.dets = read_cache(path)
        if expect_n is not None and len(self.dets) != expect_n:
            raise ValueError(f"{path}: önbellekte {len(self.dets)} kare var, etiketlerde {expect_n}")

    def info(self):
        m = self.meta or {}
        return {"model": m.get("model"), "requested_provider": m.get("provider"), "provider": m.get("provider"),
                "fallback": bool(m.get("fallback")), "fallback_reason": None, "conf_floor": m.get("conf"),
                "iou": m.get("iou"), "imgsz": m.get("imgsz"), "cache_created": m.get("created")}

    def detect(self, i):
        return [Det(*d) for d in self.dets[i]] if 0 <= i < len(self.dets) else []


def _burst_mask(rng, n, rate, mean_burst):
    """Markov zinciriyle ardışık (patlamalı) kaçırma maskesi. İ.i.d. kaçırma gerçek dedektörleri olduğundan iyi gösterir."""
    if rate <= 0:
        return [False] * n
    if rate >= 1:
        return [True] * n
    p_end = 1.0 / max(1.0, mean_burst)
    p_start = p_end * rate / (1 - rate)
    out, state = [], rng.random() < rate
    for _ in range(n):
        out.append(state)
        state = (rng.random() >= p_end) if state else (rng.random() < p_start)
    return out


class NoisyDetector:
    """Bir taban dedektörün (onnx/cache) üstüne kontrollü hata ekler. Seed ile tamamen deterministik."""
    name = "noisy"

    def __init__(self, base, n_frames, fps, miss_rate=0.0, mean_burst=8.0, jitter=0.0,
                 fa_per_hour=0.0, fa_len=(2, 8), fa_conf=(0.3, 0.8), seed=0):
        rng = random.Random(f"noisy:{seed}")
        self.base, self.jitter, self.seed = base, jitter, seed
        self.miss = _burst_mask(rng, n_frames, miss_rate, mean_burst)
        self.fa = {}
        p = fa_per_hour / (3600.0 * fps) if fa_per_hour > 0 else 0.0
        i = 0
        while i < n_frames:
            if p > 0 and rng.random() < p:
                length = rng.randint(*fa_len)
                cx, cy = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)
                vx, vy = rng.uniform(-0.004, 0.004), rng.uniform(-0.004, 0.004)
                s = rng.uniform(0.02, 0.05)
                for k in range(length):
                    if i + k < n_frames:
                        self.fa[i + k] = Det(rng.uniform(*fa_conf), min(0.98, max(0.02, cx + vx * k)),
                                             min(0.98, max(0.02, cy + vy * k)), s, s)
                i += length
            else:
                i += 1

    def info(self):
        inner = self.base.info() if hasattr(self.base, "info") else {}
        return {**inner, "noisy": True, "seed": self.seed}

    def detect(self, i):
        out = []
        if not (0 <= i < len(self.miss)) or not self.miss[i]:
            for k, d in enumerate(self.base.detect(i)):
                if self.jitter > 0:
                    r = random.Random(f"jit:{self.seed}:{i}:{k}")
                    d = Det(d.conf, d.cx + r.gauss(0, self.jitter * d.w), d.cy + r.gauss(0, self.jitter * d.h),
                            max(1e-4, d.w * (1 + r.gauss(0, self.jitter * 0.5))),
                            max(1e-4, d.h * (1 + r.gauss(0, self.jitter * 0.5))))
                out.append(d)
        if i in self.fa:
            out.append(self.fa[i])
        return out
