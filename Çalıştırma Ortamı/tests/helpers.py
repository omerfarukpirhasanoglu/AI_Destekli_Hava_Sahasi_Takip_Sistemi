"""Yalnızca testlerde: sentetik video + 'oracle' (etiketten mükemmel tespit). Çalışma zamanında oracle YOKTUR;
bu dosya içe aktarılınca testin süreci içinde kaydedilir."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.cachefmt import write_cache  # noqa: E402
from sim.scenario import register_detector  # noqa: E402


class OracleDetector:
    name = "oracle"

    def __init__(self, source):
        self.src = source

    def detect(self, i):
        g = self.src.gt(i)
        return [g] if g else []

    def info(self):
        return {"model": "oracle(test)", "requested_provider": "cpu", "provider": "cpu", "fallback": False, "fallback_reason": None, "conf_floor": 0.0}


register_detector("oracle", lambda cfg, sensor, src, base: OracleDetector(src))


def write_gt_cache(ds_root, cache_dir, seqs, mods, sizes, conf_floor=0.05, extra=None):
    """GT kutularından 'model gibi' bir tespit önbelleği yazar (cache modunu GPU'suz sınamak için). extra: {(mod,seq,frame): [dets]}."""
    for seq in seqs:
        for mod in mods:
            lab = json.load(open(Path(ds_root) / "test" / seq / f"{mod}.json"))
            W, H = sizes[mod]
            dets = [([[0.9, (x + w / 2) / W, (y + h / 2) / H, w / W, h / H]] if e else []) for e, (x, y, w, h) in
                    zip(lab["exist"], [r or [0, 0, 0, 0] for r in lab["gt_rect"]])]
            for (m, s, f), v in (extra or {}).items():
                if m == mod and s == seq:
                    dets[f] = v
            write_cache(Path(cache_dir) / mod / f"{seq}.json.gz", {"seq": seq, "model": "gt-as-model", "provider": "cpu", "conf": conf_floor}, dets)
