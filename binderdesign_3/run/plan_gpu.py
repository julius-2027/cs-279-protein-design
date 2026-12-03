#!/usr/bin/env python3
"""
plan_gpu.py - size the pilot and production runs against a real GPU budget.

Cost model
----------
BoltzGen's README ships measured A100 seconds-per-design for each pipeline step against
total residues (design + target): assets/fig_seconds_per_design.png. Those points are
tabulated below and interpolated linearly. The shape matters more than any single number:

    REFOLDING IS 70-80% OF THE COST. Diffusion is cheap.

At 500 residues a design costs 13 s of diffusion and 81 s of refolding. So the two levers
that actually change throughput are (a) a faster GPU and (b) a smaller target, because
refolding grows steeply with total residues while diffusion barely does.

Which steps run depends on the protocol (src/boltzgen/cli/boltzgen.py):
  * design, inverse_folding, folding (= refolding), analysis, filtering  - always
  * design_folding   - protein-anything / protein-small_molecule ONLY, i.e. minibinders,
                       not nanobodies. A second refold of the binder alone.
  * affinity         - protein-small_molecule only. Never for us.
  * esmfold2_scoring - present in boltzgen 0.3.2; see --esmfold2.

GPU calibration
---------------
The A100 curve is the reference (factor 1.0). The RTX 2080 Ti factor of 4.5 is measured,
not guessed: a t6_tnfr1 run of 50 designs took ~3 h = 216 s/design at 252 total residues,
where the A100 model predicts 49 s/design. 216/49 = 4.4. The 2080 Ti is also sm_75, so
--use_kernels cannot be enabled, and it has only 11 GB.

usage:
  python plan_gpu.py pilot      --gpu 2080ti --gpus 4 --hours 48
  python plan_gpu.py production --gpu a100   --gpus 8 --hours 120 --target-designs 10000
"""
import argparse
import csv
import math
from pathlib import Path

# ---- measured A100 seconds per design, by total residues (design + target) -------------
CURVES = {
    "diffusion":  [(50, 3.0), (100, 5.0), (200, 6.2), (300, 6.5), (400, 9.6), (500, 13.0)],
    "invfold":    [(50, 0.3), (100, 0.5), (200, 1.5), (300, 1.6), (400, 2.0), (500, 4.0)],
    "refold":     [(50, 18.0), (100, 21.0), (200, 36.0), (300, 46.0), (400, 60.5), (500, 81.0)],
}
ANALYZE_CPU = 2.0

# Largest complex MEASURED to run end to end without OOM: the full TfR1 homodimer
# (1278 target residues) plus a nanobody, on Beocat.
MEASURED_OK_TOKENS = 1403

# Measured wall-clock for that run, 2 designs, all five steps (seconds):
#     design 272.0 | inverse_folding 10.8 | folding 219.5 | analysis 25.9 | filtering 13.8
# 542.0 s total, i.e. 271 s/design -- but with n=2 that number is mostly FIXED COST.
# Every step is a separate python process that loads its own checkpoint, so each one pays
# a startup toll once per ARM, not once per design. Dividing by 2 therefore overstates the
# marginal cost of a design, probably by a lot: the pipeline's own figure of 272 s for the
# design step covers two diffusions plus one model load.
#
# Two unknowns are tangled here and n=2 cannot separate them. Run the same probe with
# --num_designs 10 and give both points to `--calibrate`; it fits
#     total_seconds = overhead + n * per_design
# and reports each. 10 designs on this arm is well under an hour and makes every number in
# the production plan trustworthy instead of indicative.
MEASURED_RUNS = [
    # (tokens, n_designs, total_seconds, label)
    (1403, 2, 542.0, "t4_tfr1 full dimer, Beocat"),
]
# ESMFold2 worker, measured on H200 (docs/esmfold2-performance.md), scaled x2 for A100.
ESM_CURVE = [(66, 2.3 * 2), (152, 5.0 * 2), (428, 28.6 * 2)]
ESM_MIN_VRAM_GB = 24      # peak allocated was 14-23 GiB; 24 GB is the practical floor

GPUS = {           # factor relative to A100, VRAM GB, kernels usable (sm >= 80)
    "a100":    (1.0, 40, True),
    "a100-80": (1.0, 80, True),
    "h100":    (0.6, 80, True),
    "l40s":    (1.5, 48, True),
    "v100":    (3.0, 32, False),
    "2080ti":  (4.5, 11, False),
    "3090":    (2.5, 24, True),
    "4090":    (1.6, 24, True),
}
BINDER_LEN = {"VHH": 125, "minibinder": 75}


def interp(curve, x):
    if x <= curve[0][0]:
        return curve[0][1] * x / curve[0][0]
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = curve[-2], curve[-1]          # extrapolate the last segment
    return y1 + (y1 - y0) * (x - x1) / (x1 - x0)


def seconds_per_design(n_target, kind, factor, esmfold2):
    binder = BINDER_LEN[kind]
    total = n_target + binder
    gpu = (interp(CURVES["diffusion"], total)
           + interp(CURVES["invfold"], total)
           + interp(CURVES["refold"], total))
    if kind == "minibinder":                            # design_folding: binder alone
        gpu += interp(CURVES["refold"], binder)
    if esmfold2:
        gpu += interp(ESM_CURVE, total)
    return (gpu + ANALYZE_CPU) * factor


def load_arms(arms_tsv):
    """Read run/arms.tsv - the SAME manifest pilot_array.sbatch indexes.

    This used to be derived from epitopes/summary.csv, with the unconstrained arms found by
    looking for a '<name>_free' directory. Renaming those arms after the target rather than
    the reference structure ('t1_egfr_free', not 't1_egfr_domIII_rim_free') broke the guess
    silently, and the budget came out a third low because seven arms were invisible. Costing
    the run off a different list than the one that actually gets submitted is the bug; use
    one list. Regenerate it with run/make_arms.py.
    """
    rows = list(csv.DictReader(open(arms_tsv, encoding="utf-8-sig"), delimiter="\t"))
    arms = [dict(arm=r["arm"], track=int(r["track"]), kind=r["kind"],
                 n_target=int(r["target_res"])) for r in rows]
    arms.sort(key=lambda a: (a["track"], a["arm"]))
    return arms


def report(arms, a, per_arm):
    factor, vram, kernels = GPUS[a.gpu]
    budget_h = a.gpus * a.hours
    print(f"\nGPU {a.gpu}  (x{factor} vs A100, {vram} GB, kernels={'yes' if kernels else 'NO'})")
    print(f"{a.gpus} GPUs x {a.hours} h = {budget_h:.0f} GPU-hours available"
          f"{'   [+esmfold2_scoring]' if a.esmfold2 else ''}")
    if a.esmfold2 and vram < ESM_MIN_VRAM_GB:
        print(f"  !! ESMFold2 needs ~{ESM_MIN_VRAM_GB} GB and a CUDA 13 driver; {a.gpu} has {vram} GB.")
    # Memory: MEASURED, not extrapolated. The full TfR1 homodimer plus a VHH - 1403
    # tokens, the largest thing this campaign will ever fold - completed all five steps on
    # Beocat without OOM. An earlier version of this warned it would need ~156 GB, from
    # scaling a single 11 GB/372-token datapoint by tokens^2. That was wrong: the run fits.
    # No memory warning is printed for polymer arms below that size, because we have a
    # measurement above it.
    biggest = max(x["n_target"] + BINDER_LEN[x["kind"]] for x in arms)
    if biggest > MEASURED_OK_TOKENS:
        print(f"  !! the largest complex is {biggest} tokens, beyond the "
              f"{MEASURED_OK_TOKENS} that are known to fit. Probe it before the pilot.")

    n_extrap = sum(1 for x in arms if x["n_target"] + BINDER_LEN[x["kind"]] > 500)
    if n_extrap:
        print(f"  !! {n_extrap} arm(s) are past the measured timing curve (which stops at "
              f"500 tokens). Rows marked * are extrapolated; see --calibrate.")

    print(f"\n{'arm':26s} {'tr':>2s} {'kind':11s} {'res':>5s} {'s/des':>7s} {'designs':>9s} {'GPU-h':>7s}")
    print("-" * 78)
    tot_h = tot_d = 0
    by_track = {}
    for x in arms:
        s = seconds_per_design(x["n_target"], x["kind"], factor, a.esmfold2)
        n = per_arm(x, s)
        h = n * s / 3600
        tot_h += h
        tot_d += n
        by_track.setdefault(x["track"], [0, 0.0])
        by_track[x["track"]][0] += n
        by_track[x["track"]][1] += h
        mark = "*" if x["n_target"] + BINDER_LEN[x["kind"]] > 500 else " "
        print(f"{x['arm']:26s} {x['track']:2d} {x['kind']:11s} {x['n_target']:5d} "
              f"{s:7.1f}{mark}{n:8d} {h:7.1f}")
    print("-" * 78)
    print(f"{'TOTAL':26s} {'':2s} {'':11s} {'':5s} {'':7s} {tot_d:9d} {tot_h:7.1f}")
    print(f"\nper track:  " + "   ".join(f"t{t}:{v[0]}" for t, v in sorted(by_track.items())))
    print(f"fits in budget: {'YES' if tot_h <= budget_h else 'NO'} "
          f"({tot_h:.0f} / {budget_h:.0f} GPU-hours)")
    if tot_h > budget_h:
        print(f"  -> scale designs by {budget_h / tot_h:.2f}, or get "
              f"{math.ceil(tot_h / a.hours)} GPUs, or run {tot_h / a.gpus:.0f} h on {a.gpus}.")
    longest = max(arms, key=lambda x: seconds_per_design(x["n_target"], x["kind"], factor, a.esmfold2))
    s = seconds_per_design(longest["n_target"], longest["kind"], factor, a.esmfold2)
    n = per_arm(longest, s)
    print(f"slowest arm: {longest['arm']} at {s:.0f} s/design -> {n * s / 3600:.1f} h for {n} designs"
          f"   (set --time accordingly, or split it across array tasks)")


def calibrate(specs):
    """Separate per-arm fixed cost from per-design cost, from real runs.

        python run/plan_gpu.py calibrate 1403:2:542 1403:10:1600

    Each step of the pipeline is its own process and loads its own checkpoint, so a short
    run is mostly startup. With one measurement you cannot tell a slow design from a slow
    load; with two at different --num_designs you can, and the difference decides whether
    to run many small array tasks or few large ones.
    """
    pts = []
    for s in specs:
        try:
            tok, n, sec = s.split(":")
            pts.append((int(tok), int(n), float(sec)))
        except ValueError:
            raise SystemExit(f"cannot parse {s!r}; want TOKENS:NDESIGNS:SECONDS")

    print(f"{'tokens':>7} {'designs':>8} {'total s':>9} {'s/design':>9}")
    for tok, n, sec in sorted(pts):
        print(f"{tok:7d} {n:8d} {sec:9.1f} {sec / n:9.1f}")

    by_tok = {}
    for tok, n, sec in pts:
        by_tok.setdefault(tok, []).append((n, sec))
    print()
    for tok, obs in sorted(by_tok.items()):
        if len(obs) < 2:
            n, sec = obs[0]
            print(f"{tok} tokens: only one run. s/design <= {sec / n:.0f} "
                  f"(it still contains the one-off model loads). Run a second probe with "
                  f"a different --num_designs to split them.")
            continue
        obs.sort()
        (n0, s0), (n1, s1) = obs[0], obs[-1]
        per = (s1 - s0) / (n1 - n0)
        over = s0 - per * n0
        print(f"{tok} tokens: overhead {over:.0f} s per arm, {per:.0f} s per design")
        for n in (50, 100, 200):
            print(f"    {n:4d} designs -> {(over + per * n) / 3600:5.2f} h "
                  f"({(over + per * n) / n:.0f} s/design effective)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pilot", "production"):
        p = sub.add_parser(name)
        p.add_argument("--arms", default="run/arms.tsv")
        p.add_argument("--gpu", default="2080ti", choices=sorted(GPUS))
        p.add_argument("--gpus", type=int, default=4)
        p.add_argument("--hours", type=float, default=48)
        p.add_argument("--esmfold2", action="store_true",
                       help="include the esmfold2_scoring step (boltzgen >= 0.3.2)")
        if name == "pilot":
            p.add_argument("--designs", type=int, default=100, help="designs per arm")
        else:
            p.add_argument("--target-designs", type=int, default=10000,
                           help="designs per TRACK, split across that track's arms")
            p.add_argument("--shares", default=None,
                           help="pilot_summary.csv; without it the split is equal")
    cal = sub.add_parser("calibrate", help="fit overhead + per-design from real runs")
    cal.add_argument("runs", nargs="+", metavar="TOKENS:NDESIGNS:SECONDS",
                     help="one or more measured runs, e.g. 1403:2:542 1403:10:1600")

    a = ap.parse_args()

    if a.cmd == "calibrate":
        calibrate(a.runs)
        return

    arms = load_arms(a.arms)

    if a.cmd == "pilot":
        report(arms, a, lambda x, s: a.designs)
        return

    shares = {}
    if a.shares:
        for r in csv.DictReader(open(a.shares, encoding="utf-8-sig")):
            shares[r["arm"]] = float(r["share"])
    n_by_track = {}
    for x in arms:
        n_by_track[x["track"]] = n_by_track.get(x["track"], 0) + 1

    def alloc(x, s):
        sh = shares.get(x["arm"], 1.0 / n_by_track[x["track"]])
        return int(round(a.target_designs * sh))
    report(arms, a, alloc)
    if not shares:
        print("\nEqual split across arms. Re-run with --shares run/pilot_summary.csv once the "
              "pilot has ranked them; the point of the pilot is to make this split unequal.")


if __name__ == "__main__":
    main()
