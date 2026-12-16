#!/usr/bin/env python3
"""PT -> ONNX dışa aktarma + doğrulama.

  python export_onnx.py --weights runs/ir_640/weights/best.pt --mod infrared --label ir_n_640
  python export_onnx.py --weights runs/vis_640/weights/best.pt --mod visible  --label vis_n_640

ONNX, PT'nin kullandığı letterbox şekliyle (IR 512x640, RGB 384x640) dışa aktarılır: böylece PT-ONNX farkı dönüşümden gelir,
dolgu farkından değil. Çıktı: <out>/<label>.onnx ve <label>.onnx.json (izlenebilirlik: ağırlık özeti, sürümler, şekil, opset).
Gerekli: pip install ultralytics onnx onnxruntime onnxslim"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

FRAME_HW = {"infrared": (512, 640), "visible": (540, 960)}     # kayıtlı kare boyutu (yükseklik, genişlik)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--mod", choices=list(FRAME_HW), required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default="onnx")
    ap.add_argument("--imgsz", type=int, default=640, help="PT'nin çıkarımda kullandığı uzun kenar")
    ap.add_argument("--shape", type=int, nargs=2, metavar=("H", "W"), help="girdi şeklini elle ver (varsayılan: PT letterbox şekli)")
    ap.add_argument("--opset", type=int)
    ap.add_argument("--half", action="store_true", help="FP16 (yalnız GPU çıkarımı için; CPU'da kullanma)")
    ap.add_argument("--dynamic", action="store_true", help="dinamik eksenler (varsayılan: statik, TensorRT dostu)")
    ap.add_argument("--no-simplify", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    from pathlib import Path as _P
    _h = _P(__file__).resolve().parent
    for _p in (_h, _h / "Çalıştırma Ortamı", _h.parent / "Çalıştırma Ortamı"):
        if (_p / "sim").is_dir():
            sys.path.insert(0, str(_p))
    from sim.onnx_detector import OnnxDetector, rect_shape
    import numpy as np
    H, W = a.shape or rect_shape(*FRAME_HW[a.mod], a.imgsz)
    print(f"girdi şekli (H, W) = ({H}, {W})  [kayıtlı kare {FRAME_HW[a.mod][1]}x{FRAME_HW[a.mod][0]}]")
    from ultralytics import YOLO
    import ultralytics, onnx, onnxruntime
    kw = dict(format="onnx", imgsz=(H, W), simplify=not a.no_simplify, dynamic=a.dynamic, half=a.half, device=a.device)
    if a.opset:
        kw["opset"] = a.opset
    src = Path(a.weights)
    exported = Path(YOLO(str(src)).export(**kw))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{a.label}.onnx"
    shutil.copyfile(exported, dst)
    onnx.checker.check_model(onnx.load(str(dst)))
    det = OnnxDetector(dst, provider="cpu")
    inp, outs = det.sess.get_inputs()[0], det.sess.get_outputs()
    det.detect(np.full((FRAME_HW[a.mod][0], FRAME_HW[a.mod][1], 3), 114, np.uint8))      # uçtan uca deneme (gri kare)
    try:
        import torch; tv = torch.__version__
    except Exception:
        tv = None
    info = {"label": a.label, "source_weights": str(src), "source_sha256_12": hashlib.sha256(src.read_bytes()).hexdigest()[:12],
            "mod": a.mod, "input_hw": [H, W], "dynamic": a.dynamic, "half": a.half, "opset": a.opset or "varsayılan",
            "output_format": det.fmt, "input": [inp.name, inp.shape, inp.type], "outputs": [[o.name, o.shape, o.type] for o in outs],
            "onnx_mb": round(dst.stat().st_size / 1e6, 3), "pt_mb": round(src.stat().st_size / 1e6, 3),
            "versions": {"ultralytics": ultralytics.__version__, "torch": tv, "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__},
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path(str(dst) + ".json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(json.dumps({k: info[k] for k in ("input", "outputs", "output_format", "pt_mb", "onnx_mb")}, ensure_ascii=False))
    print(f"-> {dst}  (+ .json)")


if __name__ == "__main__":
    main()
