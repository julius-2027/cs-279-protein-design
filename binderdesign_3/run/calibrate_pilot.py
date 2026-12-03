#!/usr/bin/env python3
"""
calibrate_pilot.py - measured seconds per design, per arm, from the pilot logs.

Production sizing has so far been a cost MODEL: BoltzGen's published A100 seconds-per-design
curve, scaled by a guessed GPU factor. The pilot replaced the guess with 28 real measurements
and they are sitting in the logs - this reads them out.

It does not parse BoltzGen's own output, which changes between versions. It uses two things
pilot_array.sbatch itself writes:

  * `=== num_designs=N budget=B`  - what the arm was asked for (overridable per submission,
                                   which is exactly why that line exists)
  * `[vram HH:MM:SS] ...`         - emitted every 30 s for the lifetime of the job, so the
                                   first and last timestamp bracket the run, and the count
                                   is an independent check on the span

Elapsed comes from the vram timestamps rather than `date`, because they are a fixed format
regardless of locale. Both are reported when the `date` lines parse, and they should agree
within a minute; a large disagreement means the job was requeued after preemption and the
log holds two runs, which the `ran N times` column of check_arms.py would also show.

The number that matters is sec_per_design, which feeds run/make_prod_plan.py. Note it
INCLUDES per-arm startup (model load, data prep), so it overstates the marginal cost of a
larger chunk and understates how much a small chunk wastes - see startup_frac.

usage:
  python run/calibrate_pilot.py "/fastscratch/$USER/boltzgen/logs/bg_pilot_*.out" \
      --out run/calibration.csv
"""
import argparse
import csv
import glob
import re
import sys
from pathlib import Path

VRAM = re.compile(r"\[vram (\d{2}):(\d{2}):(\d{2})\]\s*([\d.]+)")
ARM = re.compile(r"^=== arm=(\S+)\s+track=(\S+)\s+kind=(\S+)\s+protocol=(\S+)\s+"
                 r"target_res=(\S+)\s+tier=(\S+)")
NUMD = re.compile(r"^=== num_designs=(\d+)\s+budget=(\d+)")
# BoltzGen prints this at the end of the analysis step; it is the count that actually
# survived to be scored, which is <= num_designs whenever the analysis step was OOM-killed.
COMPUTED = re.compile(r"Computed metrics successfully for (\d+) out of (\d+)")
STEP = re.compile(r"^\s*(design|inverse_folding|design_folding|folding|analysis|filtering)\b"
                  r".*?(\d+(?:\.\d+)?)\s*s(?:ec)?\b", re.I)


def hms(h, m, s):
    return int(h) * 3600 + int(m) * 60 + int(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="log files or globs")
    ap.add_argument("--out", default="run/calibration.csv")
    ap.add_argument("--startup", type=float, default=300.0,
                    help="assumed fixed per-task startup in seconds, for startup_frac only")
    a = ap.parse_args()

    paths = []
    for pat in a.logs:
        paths.extend(sorted(glob.glob(pat)))
    if not paths:
        raise SystemExit(f"no logs matched {a.logs}")

    rows = []
    for p in paths:
        text = Path(p).read_text(errors="replace")
        m = ARM.search(text)
        if not m:
            continue
        arm, track, kind, protocol, nres, tier = m.groups()
        nd = NUMD.search(text)
        requested = int(nd.group(1)) if nd else None

        ts, vram = [], []
        for h, mi, s, used in VRAM.findall(text):
            ts.append(hms(h, mi, s))
            vram.append(float(used))
        if len(ts) < 2:
            continue
        # one wrap past midnight at most; the pilot jobs are all under 24 h
        span = ts[-1] - ts[0]
        if span < 0:
            span += 86400
        by_count = 30 * (len(ts) - 1)
        elapsed = max(span, by_count)

        comp = COMPUTED.findall(text)
        completed = int(comp[-1][0]) if comp else None
        n = completed or requested
        rows.append(dict(
            arm=arm, track=int(track), kind=kind, protocol=protocol,
            target_res=int(nres), tier=tier,
            requested=requested, completed=completed,
            elapsed_s=elapsed, elapsed_h=round(elapsed / 3600, 2),
            sec_per_design=round(elapsed / n, 1) if n else None,
            designs_per_gpu_hour=round(3600 * n / elapsed, 1) if n and elapsed else None,
            startup_frac=round(min(1.0, a.startup / elapsed), 3) if elapsed else None,
            peak_vram_gib=round(max(vram) / 1024, 1) if vram else None,
            vram_samples=len(ts), log=Path(p).name,
            disagree_s=abs(span - by_count)))

    if not rows:
        raise SystemExit("no log contained both an '=== arm=' header and [vram] lines")

    rows.sort(key=lambda r: (r["track"], r["arm"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'arm':28s} {'res':>5s} {'n':>5s} {'elapsed':>8s} {'s/des':>7s} "
          f"{'des/gpu-h':>10s} {'vram':>6s} {'startup':>8s}")
    print("-" * 86)
    for r in rows:
        print(f"{r['arm']:28s} {r['target_res']:5d} {r['completed'] or 0:5d} "
              f"{r['elapsed_h']:7.2f}h {r['sec_per_design'] or 0:7.1f} "
              f"{r['designs_per_gpu_hour'] or 0:10.1f} "
              f"{r['peak_vram_gib'] or 0:5.1f}G {r['startup_frac'] or 0:8.2f}")

    print()
    for tier in sorted({r["tier"] for r in rows}):
        grp = [r for r in rows if r["tier"] == tier and r["sec_per_design"]]
        if not grp:
            continue
        sp = sorted(r["sec_per_design"] for r in grp)
        print(f"tier {tier:5s}  n={len(grp):2d}  s/design min {sp[0]:6.1f}  "
              f"median {sp[len(sp) // 2]:6.1f}  max {sp[-1]:6.1f}   "
              f"peak vram {max(r['peak_vram_gib'] or 0 for r in grp):.1f} GiB")

    odd = [r for r in rows if r["disagree_s"] > 120]
    if odd:
        print(f"\n{len(odd)} log(s) where the timestamp span and the sample count disagree by")
        print("more than 2 min - probably a requeued task whose log holds two runs, so the")
        print("elapsed time there is an over-estimate:")
        for r in odd:
            print(f"    {r['arm']:28s} span-vs-count {r['disagree_s']:.0f}s   {r['log']}")

    print(f"\n{len(rows)} arms -> {a.out}")


if __name__ == "__main__":
    main()
