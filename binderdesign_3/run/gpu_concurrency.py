#!/usr/bin/env python3
"""gpu_concurrency.py - reconstruct how many GPUs a BoltzGen array run actually held.

Slurm's own accounting is gone once the jobs age out, but the output tree still carries it. For
each chunk:
    start = mtime of <chunk>/config          (written at the end of the configure phase)
    end   = mtime of <chunk>/final_ranked_designs/all_designs_metrics.csv
One chunk = one GPU for that interval, so sweeping the interval endpoints gives the concurrency
over time. This needs mtimes to have survived the copy off the cluster (scp -p / rsync -t); if
every chunk looks like it started at the same instant, they did not.

  python run/gpu_concurrency.py out/t6prod out/t7prod
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path


def chunks(root):
    out = []
    for cfg in Path(root).glob("*/c*/config"):
        csv = cfg.parent / "final_ranked_designs" / "all_designs_metrics.csv"
        if csv.exists():
            out.append((cfg.stat().st_mtime, csv.stat().st_mtime,
                        f"{cfg.parent.parent.name}/{cfg.parent.name}"))
    return sorted(out)


def report(root):
    cs = chunks(root)
    if not cs:
        print(f"{root}: no chunk with both a config dir and a metrics csv\n")
        return
    durs = sorted((e - s) / 3600 for s, e, _ in cs)
    span = (max(e for _, e, _ in cs) - min(s for s, _, _ in cs)) / 3600
    gpuh = sum(e - s for s, e, _ in cs) / 3600

    # Sweep: +1 at each start, -1 at each end. The peak is the most GPUs held at once.
    events = sorted([(s, 1) for s, _, _ in cs] + [(e, -1) for _, e, _ in cs])
    cur = peak = 0
    peak_at = None
    area = 0.0
    prev = events[0][0]
    hist = {}
    for t, d in events:
        if t > prev:
            area += cur * (t - prev)
            hist[cur] = hist.get(cur, 0.0) + (t - prev) / 3600
            prev = t
        cur += d
        if cur > peak:
            peak, peak_at = cur, t

    print(f"=== {root}")
    print(f"  chunks completed        {len(cs)}")
    print(f"  wall span               {span:.1f} h  "
          f"({datetime.fromtimestamp(cs[0][0]):%b %d %H:%M} -> "
          f"{datetime.fromtimestamp(max(e for _, e, _ in cs)):%b %d %H:%M})")
    print(f"  GPU-hours consumed      {gpuh:.1f}")
    print(f"  chunk duration          median {durs[len(durs)//2]:.2f} h  "
          f"min {durs[0]:.2f}  max {durs[-1]:.2f}")
    print(f"  PEAK concurrent GPUs    {peak}   (first reached "
          f"{datetime.fromtimestamp(peak_at):%b %d %H:%M})")
    print(f"  MEAN concurrent GPUs    {area/3600/span:.1f}   (= GPU-hours / wall span)")
    print("  time spent at each concurrency level:")
    for k in sorted(hist, reverse=True):
        if hist[k] >= 0.05:
            bar = "#" * max(1, int(hist[k] * 4))
            print(f"    {k:>3d} GPUs  {hist[k]:>5.2f} h  {bar}")
    print(f"\n  throughput              {len(cs)/span:.1f} chunks/h "
          f"= {len(cs)*100/span:.0f} designs/h at 100 per chunk")
    print()
    return dict(peak=peak, mean=area / 3600 / span, dur=durs[len(durs) // 2],
                span=span, n=len(cs))


if __name__ == "__main__":
    for r in (sys.argv[1:] or ["out/t6prod", "out/t7prod"]):
        report(r)
