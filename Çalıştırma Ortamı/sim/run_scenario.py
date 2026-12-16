"""Başsız koşucu:  python -m sim.run_scenario scenarios/ornek.yaml --out runs/ornek"""
import argparse
import time
from pathlib import Path

from .scenario import load_scenario, run_scenario


def fmt(v, pct=False, nd=2):
    return "—" if v is None else (f"{100 * v:.1f}%" if pct else f"{v:.{nd}f}")


def print_summary(summary):
    for sensor, s in summary.items():
        print(f"\n[{sensor}] {s['clips']} klip, {s['frames']} kare, {s['hours']:.3f} saat")
        print(f"  tespit (kare düzeyi)  precision {fmt(s['det_precision'], True)} | recall {fmt(s['det_recall'], True)} | "
              f"hedefsiz karelerde yanlış alarm {fmt(s['fa_frame_rate'], True)} ({s['neg_frames']} kare)")
        print(f"  iz (alarm düzeyi)     onaylı {s['tracks_confirmed']} (doğru {s['tracks_true']}, yanlış {s['tracks_false']}) | "
              f"saatte yanlış iz {fmt(s['false_tracks_per_hour'], nd=1)} | iz recall {fmt(s['track_recall'], True)}")
        print(f"  ilk alarm gecikmesi   medyan {fmt(s['latency_median_s'])} sn | parçalanma {fmt(s['fragmentation_mean'])} iz/hedef | "
              f"hiç alarm verilmeyen klip {s['clips_never_alarmed']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scenario")
    ap.add_argument("--out", help="çıktı klasörü (varsayılan: runs/<senaryo adı>)")
    a = ap.parse_args()
    sc = load_scenario(a.scenario)
    out = Path(a.out or Path("runs") / sc.get("name", "kosu"))
    t0 = time.perf_counter()
    summary, results = run_scenario(sc, out)
    print_summary(summary)
    n = sum(r["n_frames"] for r in results)
    print(f"\n{len(results)} klip, {n} kare, {time.perf_counter() - t0:.1f} sn ({n / max(1e-9, time.perf_counter() - t0):.0f} kare/sn) -> {out}/")


if __name__ == "__main__":
    main()
