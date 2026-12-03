#!/usr/bin/env python3
"""
make_prod_plan.py - turn a per-track design target into a concrete Slurm array plan.

Production differs from the pilot in one structural way: an arm is SHARDED across many
array tasks instead of being one long job. Three reasons, in order of how much they cost
when ignored:

  1. The analysis step's host memory scales with the number of designs in its output
     directory. The pilot asked for 100 designs in 48 GB and Slurm OOM-killed every small
     and xl arm, losing 1-7 designs each. Asking one job for 10,000 designs would not lose
     a few designs at the end, it would lose the arm.
  2. Wall-clock risk disappears. A chunk that does not finish inside --time is resumed by
     `--reuse` on resubmission, and the chunks that did finish are skipped. Sizing the time
     limit stops being a prediction.
  3. Chunks run concurrently. 60 chunks of 150 designs occupy 60 GPUs; one job of 9,000
     designs occupies one GPU for a month.

Sharding is only safe because BoltzGen does not seed the design pipeline - there is no
--seed and no manual_seed outside the filter step, so two processes on the same spec draw
independent samples rather than the same ones. (The filter step IS seeded, which is why its
selection is reproducible; that runs per chunk and only picks --budget designs out of that
chunk. Final selection across chunks is ours, in run/select_final.py, from the pooled
all_designs_metrics.csv that run/collect_designs.py assembles.)

ALLOCATION. Within a track, designs are split between that track's arms in proportion to
the arm's pilot tail rate - the fraction of its designs above an ipSAE cut, not its mean -
with a floor so a weak pilot does not zero an epitope out. Across tracks, you choose: the
cost per design differs by more than 40x between the cheapest arm and the TfR1 dimer, so a
flat "10,000 per track" spends most of the campaign on the most expensive target.

usage:
  # equal split, no pilot data, model-based costing
  python run/make_prod_plan.py --track-designs 6=10000,7=10000 --out run/prod_plan.tsv

  # weighted by pilot performance, costed from measured throughput
  python run/make_prod_plan.py --arms run/arms.tsv \
      --quality run/designs_by_arm.csv --calibration run/calibration.csv \
      --track-designs 1=4000,2=4000,3=3000,4=1000,5=3000,6=10000,7=10000 \
      --chunk 150 --out run/prod_plan.tsv
"""
import argparse
import csv
import math
from pathlib import Path

# BoltzGen's published A100 seconds-per-design against total residues, as a line fitted to
# the four points used for the earlier sizing (190->58.8, 456->121, 609->160.6, 1278->333.9).
# Only a fallback: --calibration replaces it with what the pilot actually measured.
A100_S_PER_DESIGN = lambda res: 0.253 * res + 10.7  # noqa: E731
TIER_RESOURCES = {
    # tier: (gres, mem, time) - memory is well above the pilot's, which OOM-killed in analysis
    "small": ("gpu:l40s:1", "96G", "06:00:00"),
    "large": ("gpu:l40s:1", "128G", "10:00:00"),
    "xl": ("gpu:rtx_pro_6000:1", "192G", "16:00:00"),
}


def parse_track_designs(s):
    out = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        k, _, v = part.partition("=")
        out[int(k.strip())] = int(v.strip())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="run/arms.tsv")
    ap.add_argument("--track-designs", required=True,
                    help="per-track totals, e.g. 6=10000,7=10000,1=4000")
    ap.add_argument("--quality", help="run/designs_by_arm.csv or run/pilot_summary.csv; "
                                      "allocates within a track by tail_rate")
    ap.add_argument("--calibration", help="run/calibration.csv from calibrate_pilot.py")
    ap.add_argument("--gpu-factor", type=float, default=1.3,
                    help="seconds-per-design multiplier vs A100, used only without "
                         "--calibration (L40S measured ~1.3x in the pilot's size range)")
    ap.add_argument("--chunk", type=int, default=150, help="designs per array task")
    ap.add_argument("--budget", type=int, default=0,
                    help="--budget per chunk; 0 means the whole chunk, keeping every design "
                         "as a selection candidate")
    ap.add_argument("--exclude-free", action="store_true",
                    help="drop the unconstrained *_free arms from production")
    ap.add_argument("--out", default="run/prod_plan.tsv")
    a = ap.parse_args()

    want = parse_track_designs(a.track_designs)
    arms = [{k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
            for r in csv.DictReader(open(a.arms, newline="", encoding="utf-8-sig"),
                                    delimiter="\t")]
    for r in arms:
        r["track"] = int(r["track"])
        r["target_res"] = int(r["target_res"])
    if a.exclude_free:
        arms = [r for r in arms if not r["arm"].endswith("_free")]

    tail = {}
    if a.quality:
        for r in csv.DictReader(open(a.quality, newline="", encoding="utf-8-sig")):
            try:
                tail[r["arm"]] = float(r.get("tail_rate") or 0)
            except ValueError:
                tail[r["arm"]] = 0.0

    measured = {}
    if a.calibration:
        for r in csv.DictReader(open(a.calibration, newline="", encoding="utf-8-sig")):
            try:
                measured[r["arm"]] = float(r["sec_per_design"])
            except (KeyError, ValueError):
                pass

    def sec_per_design(arm):
        if arm["arm"] in measured:
            return measured[arm["arm"]], "measured"
        return A100_S_PER_DESIGN(arm["target_res"]) * a.gpu_factor, "model"

    plan, per_track = [], []
    for track in sorted(want):
        grp = [r for r in arms if r["track"] == track]
        if not grp:
            print(f"  [skip] no arms for track {track}")
            continue
        weights = [max(tail.get(r["arm"], 0.0), 0.0) for r in grp]
        if sum(weights) <= 0:
            weights = [1.0] * len(grp)          # no pilot signal: split evenly
        # floor every arm at a third of an even share, so one strong epitope cannot take
        # the whole track and leave the others untested at production scale
        floor = (1.0 / len(grp)) / 3
        weights = [max(w / sum(weights), floor) for w in weights]
        weights = [w / sum(weights) for w in weights]

        gpu_h = 0.0
        for arm, w in zip(grp, weights):
            n_total = int(round(w * want[track]))
            if n_total <= 0:
                continue
            n_chunks = max(1, math.ceil(n_total / a.chunk))
            per_chunk = math.ceil(n_total / n_chunks)
            sdes, src = sec_per_design(arm)
            gpu_h += n_chunks * per_chunk * sdes / 3600
            for c in range(1, n_chunks + 1):
                plan.append(dict(
                    arm=arm["arm"], track=track, kind=arm["kind"],
                    protocol=arm["protocol"], target_res=arm["target_res"],
                    tier=arm["tier"], chunk=f"c{c}", num_designs=per_chunk,
                    budget=a.budget or per_chunk,
                    est_sec_per_design=round(sdes, 1), cost_src=src))
        per_track.append((track, want[track], gpu_h, len(grp)))

    if not plan:
        raise SystemExit("empty plan - check --track-designs against the tracks in --arms")

    plan.sort(key=lambda r: (r["tier"], r["track"], r["arm"], int(r["chunk"][1:])))
    # task_id is the 1-based index WITHIN A TIER, because a tier is one sbatch submission:
    # Slurm cannot OR two --gres types into one array.
    seen = {}
    for r in plan:
        seen[r["tier"]] = seen.get(r["tier"], 0) + 1
        r["task_id"] = seen[r["tier"]]

    cols = ["tier", "task_id", "arm", "track", "kind", "protocol", "target_res",
            "chunk", "num_designs", "budget", "est_sec_per_design", "cost_src"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(plan)

    print(f"{'track':>5s} {'designs':>8s} {'arms':>5s} {'chunks':>7s} {'GPU-hours':>10s}")
    print("-" * 40)
    total_h = 0.0
    for track, n, gpu_h, narms in per_track:
        nch = sum(1 for r in plan if r["track"] == track)
        total_h += gpu_h
        print(f"{track:5d} {n:8d} {narms:5d} {nch:7d} {gpu_h:10.1f}")
    print("-" * 40)
    print(f"{'total':>5s} {sum(n for _, n, _, _ in per_track):8d} "
          f"{'':5s} {len(plan):7d} {total_h:10.1f}")
    if any(r["cost_src"] == "model" for r in plan):
        n_model = len({r["arm"] for r in plan if r["cost_src"] == "model"})
        print(f"\n{n_model} arm(s) costed from the model, not measurement. Run")
        print("run/calibrate_pilot.py on the pilot logs and pass --calibration to replace them.")
    print(f"\nWALL CLOCK: {total_h:.0f} GPU-hours is {total_h / 10:.0f} h on 10 concurrent "
          f"GPUs, {total_h / 25:.0f} h on 25.")
    print(f"\n{len(plan)} tasks -> {a.out}\n")
    print("submit (one per tier; check the array range against this plan, not from memory):")
    for tier in sorted(seen):
        gres, mem, t = TIER_RESOURCES.get(tier, ("gpu:l40s:1", "128G", "10:00:00"))
        print(f"  sbatch --array=1-{seen[tier]} --gres={gres} --mem={mem} --time={t} "
              f"run/production_array.sbatch {tier}")
    print("\nRun ONE task of a tier and read its log before submitting the rest.")


if __name__ == "__main__":
    main()
