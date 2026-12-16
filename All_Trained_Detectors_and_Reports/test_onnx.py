"""ONNX çalışma zamanı ve karşılaştırma mantığı testleri (torch/ultralytics gerekmez): python All_Trained_Detectors_and_Reports/test_onnx.py"""
import json, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent                          # aa/All_Trained_Detectors_and_Reports
sys.path.insert(0, str(HERE.parent / "Çalıştırma Ortamı"))       # sim paketi
sys.path.insert(0, str(HERE))                                   # compare_pt_onnx, eval_detector
import numpy as np, onnx
from onnx import TensorProto, helper, numpy_helper
import compare_pt_onnx as C
from sim.onnx_detector import OnnxDetector, letterbox, nms, rect_shape

def make_onnx(path, out, H, W):
    X = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, H, W]); Y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(out.shape))
    g = helper.make_graph([helper.make_node("Constant", [], ["output0"], value=numpy_helper.from_array(out.astype(np.float32)))], "g", [X], [Y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
    p = m.metadata_props.add(); p.key, p.value = "imgsz", f"[{H}, {W}]"; onnx.save(m, str(path))

# 1) PT'nin letterbox şekli ve letterbox matematiği
assert rect_shape(512, 640) == (512, 640) and rect_shape(540, 960) == (384, 640) and rect_shape(1080, 1920) == (384, 640)
img, r, left, top = letterbox(np.zeros((512, 640, 3), np.uint8), 512, 640); assert img.shape[:2] == (512, 640) and (r, left, top) == (1.0, 0, 0)
img, r, left, top = letterbox(np.zeros((540, 960, 3), np.uint8), 384, 640); assert img.shape[:2] == (384, 640) and abs(r - 2 / 3) < 1e-9 and (left, top) == (0, 12)
assert nms(np.array([[0, 0, 10, 10], [.5, .5, 10.5, 10.5], [50, 50, 60, 60]], float), np.array([.9, .8, .7]), .7) == [0, 2]   # IoU 0.82 > 0.7: bastırılır
assert nms(np.array([[0, 0, 10, 10], [1, 1, 11, 11]], float), np.array([.9, .8]), .7) == [0, 1]                                  # IoU 0.68 < 0.7: ikisi de kalır

with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    # 2) e2e çıktı (1,300,6), IR karesi 512x640: koordinatlar değişmez
    o = np.zeros((1, 300, 6)); o[0, 0] = [100, 200, 140, 230, .9, 0]; o[0, 1] = [300, 100, 340, 130, .4, 0]; o[0, 2] = [10, 10, 20, 20, .1, 0]
    make_onnx(d / "e2e.onnx", o, 512, 640); det = OnnxDetector(d / "e2e.onnx", conf=.3)
    res = det.detect(np.zeros((512, 640, 3), np.uint8))
    assert det.fmt == "e2e" and det.static and (det.H, det.W) == (512, 640) and len(res) == 2 and det.providers == ["CPUExecutionProvider"], (det.fmt, res)
    e = res[0]; assert max(abs(e.cx - 120 / 640), abs(e.cy - 215 / 512), abs(e.w - 40 / 640), abs(e.h - 30 / 512)) < 1e-6 and abs(e.conf - .9) < 1e-6
    assert set(det.last_ms) == {"pre", "run", "post"}
    # 3) RGB karesi 540x960 -> (384,640): ölçek 2/3, üstte 12 piksel dolgu geri çevrilmeli
    o = np.zeros((1, 300, 6)); o[0, 0] = [64, 120, 128, 180, .9, 0]
    make_onnx(d / "rgb.onnx", o, 384, 640); e = OnnxDetector(d / "rgb.onnx", conf=.3).detect(np.zeros((540, 960, 3), np.uint8))[0]
    assert max(abs(e.cx - 144 / 960), abs(e.cy - 207 / 540), abs(e.w - 96 / 960), abs(e.h - 90 / 540)) < 1e-6, e
    # 4) ham çıktı (1,5,A): NMS yinelenen kutuyu bastırır
    o = np.zeros((1, 5, 50)); o[0, :, 0] = [320, 256, 40, 30, .8]; o[0, :, 1] = [321, 256, 40, 30, .6]; o[0, :, 2] = [100, 100, 20, 20, .5]
    make_onnx(d / "raw.onnx", o, 512, 640); det = OnnxDetector(d / "raw.onnx", conf=.3, iou=.7); res = det.detect(np.zeros((512, 640, 3), np.uint8))
    assert det.fmt == "raw" and [round(x.conf, 2) for x in res] == [.8, .5], res
    # 5) AP: kusursuz ~0.995 (Ultralytics ile aynı yamuk kuralı), hiç tespit yok 0
    gt = (.5, .5, .1, .1); fs = ["a", "b"]; G = {"a": gt, "b": gt}
    assert 0.99 < C.ap_at(fs, {"a": [(.9, gt)], "b": [(.8, gt)]}, G, .5) <= 1.0 and C.ap_at(fs, {"a": [], "b": []}, G, .5) == 0.0
    assert C.ap_at(fs, {"a": [(.9, gt)], "b": [(.8, (.1, .1, .1, .1))]}, G, .5) < C.ap_at(fs, {"a": [(.9, gt)], "b": [(.8, gt)]}, G, .5)
    assert C.mcnemar_p(0, 0) == 1.0 and abs(C.mcnemar_p(10, 0) - 2 / 1024) < 1e-12 and C.mcnemar_p(5, 5) == 1.0
    # 6) analyze(): özdeş arka uçlarda fark yok; ONNX bazı hedefleri kaçırınca recall düşer, uyuşmazlık sayıları tutar
    rows, pt, ox = [], {}, {}
    (d / "infrared/labels/test").mkdir(parents=True)
    for i in range(40):
        f = f"test/s{i // 10}__infrared__{i:05d}.jpg"; pos = i < 30
        (d / "infrared/labels" / f.replace(".jpg", ".txt")).write_text("0 0.5 0.5 0.1 0.1\n" if pos else "")
        rows.append({"file": f, "seq": f"s{i // 10}", "tags": ["LI"] if i % 2 else [], "split": "test"})
        pt[f] = [(.9, gt)] if pos else []; ox[f] = list(pt[f])
    same = C.analyze(rows, d, "infrared", pt, ox, [.25, .5], 640, min_images=5)
    assert same["metrics"]["pt"]["map50"] == same["metrics"]["onnx"]["map50"] and same["agreement"]["0.25"]["pt_matched_iou90"] == 1.0
    assert same["agreement"]["0.25"]["conf_absdiff_max"] == 0 and same["discordant"]["0.25"]["pos"]["mcnemar_p"] == 1.0
    for f in [r["file"] for r in rows[:3]]: ox[f] = []                      # 3 hedef kaçırıldı
    ox[rows[35]["file"]] = [(.8, (.2, .2, .1, .1))]                         # 1 hedefsiz karede sahte alarm
    diff = C.analyze(rows, d, "infrared", pt, ox, [.25], 640, min_images=5)
    P, O = (diff["metrics"][k]["op"]["0.25"] for k in ("pt", "onnx"))
    assert abs(P["recall"] - 1) < 1e-9 and abs(O["recall"] - 27 / 30) < 1e-9 and abs(O["false_alarm_frame_rate"] - 1 / 10) < 1e-9
    dd = diff["discordant"]["0.25"]; assert dd["pos"]["pt_ok_onnx_bad"] == 3 and dd["pos"]["onnx_ok_pt_bad"] == 0 and dd["neg"]["pt_ok_onnx_bad"] == 1
    assert diff["agreement"]["0.25"]["pt_only"] == 3 and diff["agreement"]["0.25"]["onnx_only"] == 1 and "attr:LI" in diff["subsets"]
    md = C.render({**diff, "label": "t", "speed": {"x": {"total_mean": 1, "total_median": 1, "total_p95": 2, "run_mean": 1}}}); assert "McNemar" in md and "mAP50" in md
print("onnx testleri: tümü geçti")
