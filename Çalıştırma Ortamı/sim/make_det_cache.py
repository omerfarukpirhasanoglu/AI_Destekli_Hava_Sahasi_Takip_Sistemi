"""Gerçek dedektörün (ONNX) tespitlerini diske yazar: kare başına [conf,cx,cy,w,h].
Neden: aynı koşuyu GPU'suz, saniyeler içinde ve BİREBİR tekrarlanabilir biçimde oynatmak (izleyici ayarı, ajan değerlendirmesi, regresyon).
Önbellek 'oracle' DEĞİLDİR: etiketten değil modelden gelir; düşük conf ile üretilir ki izleyici eşiği sonradan ayarlanabilsin.

  python -m sim.make_det_cache scenarios/ornek.yaml --out caches/v1 [--conf 0.05] [--provider auto]
Senaryoda  detector: {mode: cache, cache_dir: caches/v1}  ile kullanılır (cache_dir, senaryo dosyasına göre çözülür)."""
import argparse
import hashlib
import time
from datetime import datetime
from pathlib import Path

from .cachefmt import write_cache
from .core import iso
from .scenario import ONNX_LIVE_CONF, _onnx_model_path, load_scenario
from .sources import SequenceSource, find_seq_dir
from .onnx_detector import OnnxSequenceDetector


def build_cache(sc, out_dir, conf=ONNX_LIVE_CONF, provider=None, log=print):
    base = Path(sc.get("_base", "."))
    root = Path(sc["dataset_root"])
    root = root if root.is_absolute() else base / root
    oc = {**sc.get("detector", {}).get("onnx", {}), "conf": conf}
    if provider:
        oc["provider"] = provider
    cfg = {**sc.get("detector", {}), "mode": "onnx", "onnx": oc}
    written = []
    for c in sc["clips"]:
        c = c if isinstance(c, dict) else {"seq": str(c)}
        d = find_seq_dir(root, c["seq"], c.get("split"))
        for sensor in sc.get("sensors", ["infrared"]):
            src = SequenceSource(d, sensor)
            model = _onnx_model_path(cfg, sensor, base)
            kwargs = {k: oc[k] for k in ("provider", "conf", "iou", "max_det", "imgsz", "threads") if k in oc}
            det = OnnxSequenceDetector(src, model, **kwargs)
            t0, dets = time.perf_counter(), []
            for i in range(src.n):
                dets.append([[round(x.conf, 4), round(x.cx, 5), round(x.cy, 5), round(x.w, 5), round(x.h, 5)] for x in det.detect(i)])
            src.close()
            info = det.info()
            meta = {"seq": src.seq, "sensor": sensor, "n": src.n, "model": model.name, "model_sha1": hashlib.sha1(model.read_bytes()).hexdigest()[:12],
                    "provider": info["provider"], "fallback": info["fallback"], "conf": info["conf_floor"], "iou": info["iou"], "imgsz": info["imgsz"],
                    "created": iso(datetime.now()), "seconds": round(time.perf_counter() - t0, 2)}
            path = Path(out_dir) / sensor / f"{src.seq}.json.gz"
            write_cache(path, meta, dets)
            written.append(path)
            log(f"{sensor:9s} {src.seq}: {src.n} kare, {meta['seconds']} sn, {info['provider']} -> {path}")
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenario")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=ONNX_LIVE_CONF, help="tespit kabul tabanı (varsayılan %(default)s)")
    ap.add_argument("--provider", choices=["cpu", "cuda", "auto"])
    a = ap.parse_args()
    build_cache(load_scenario(a.scenario), a.out, a.conf, a.provider)


if __name__ == "__main__":
    main()
