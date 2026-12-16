"""Tespit önbelleği dosya biçimi: gzip'li JSON {"meta": {...}, "dets": [[[conf,cx,cy,w,h], ...] her kare için]}."""
import gzip
import json
from pathlib import Path


def write_cache(path, meta, dets):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump({"meta": meta, "dets": dets}, f, separators=(",", ":"))
    tmp.replace(path)


def read_cache(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    return d["meta"], d["dets"]
