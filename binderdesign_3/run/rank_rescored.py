#!/usr/bin/env python3
"""Rank the MSA-rescored designs on DIRECTION-MIN ipSAE.

WHY NOT `summarize --rank-by min`: that min is over SEEDS (ipsae_min = min(v) where v is the
per-seed list, line ~453). With one seed - which rules 5(2) specifies - it equals the mean and
the max, and every one of them is the max-over-DIRECTIONS value that `ipsae` already holds.
The quantity that matters here is min(ipsae_b2t, ipsae_t2b), which summarize never computes.

WHY DIRECTION-MIN: rules 5(2) does not say which direction, which d0 variant, or what PAE
cutoff. ipSAE is asymmetric, and max >= min by construction, so a design with dmin = 0.80
scores at least 0.80 under EITHER convention while a design with dmax = 0.90 and dmin = 0.55
collapses under one of them. Ranking on dmin is therefore convention-robust with no third case
to hedge - min(max, min) is just min. BoltzGen made the same choice: its selection metric is
esmfold2_ipsae_min.

  python run/rank_rescored.py --scores '~/rescore/scores_shard*.csv' --out ranked.csv --top 20
"""
import argparse, csv, glob, io, os, statistics as st, sys
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="scores_shard*.csv (globs ok)")
    ap.add_argument("--out", default="ranked.csv")
    ap.add_argument("--top", type=int, default=20, help="how many per track to print")
    a = ap.parse_args()

    paths = sorted({p for pat in a.scores for p in glob.glob(os.path.expanduser(pat))})
    if not paths:
        sys.exit(f"no files matched {a.scores}")

    rows = []
    for p in paths:
        with open(p, newline="") as f:
            rows.extend(csv.DictReader(f))
    print(f"read {len(rows)} score rows from {len(paths)} file(s)")

    need = {"track", "design_id", "ipsae", "ipsae_b2t", "ipsae_t2b"}
    if rows and not need.issubset(rows[0]):
        sys.exit(f"missing columns: {sorted(need - set(rows[0]))}")

    # Group over seeds. One seed is the rules default, but several may have been run to see
    # how much a score depends on the seed, and the organizers use one UNKNOWN seed - so rank
    # on the mean of dmin over seeds, not on a single lucky draw.
    g = defaultdict(list)
    for r in rows:
        try:
            b2t, t2b = float(r["ipsae_b2t"]), float(r["ipsae_t2b"])
        except (TypeError, ValueError):
            continue
        g[(int(r["track"]), r["design_id"])].append((min(b2t, t2b), max(b2t, t2b), r))

    out = []
    for (track, did), vals in g.items():
        dmin = [v[0] for v in vals]
        dmax = [v[1] for v in vals]
        r0 = vals[0][2]
        out.append({
            "track": track, "design_id": did, "n_seeds": len(vals),
            "dmin_mean": round(st.mean(dmin), 4),
            "dmin_worst": round(min(dmin), 4),
            "dmax_mean": round(st.mean(dmax), 4),
            "gap": round(st.mean(dmax) - st.mean(dmin), 4),
            "seed_std": round(st.pstdev(dmin), 4) if len(dmin) > 1 else 0.0,
            "iptm": r0.get("iptm", ""), "ptm": r0.get("ptm", ""),
            "plddt_binder": r0.get("plddt_binder", ""), "binder_len": r0.get("binder_len", ""),
            "config": r0.get("config", ""), "sequence": r0.get("sequence", ""),
        })

    out.sort(key=lambda r: (r["track"], -r["dmin_mean"]))
    seen = defaultdict(int)
    for r in out:
        seen[r["track"]] += 1
        r["rank_in_track"] = seen[r["track"]]

    with io.open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0].keys()), lineterminator="\n")
        wr.writeheader()
        wr.writerows(out)
    print(f"wrote {a.out} ({len(out)} designs)\n")

    for t in sorted({r["track"] for r in out}):
        sel = [r for r in out if r["track"] == t]
        print(f"=== track {t}: {len(sel)} designs, "
              f"{sum(1 for r in sel if r['dmin_mean'] >= 0.5)} at dmin >= 0.5")
        print(f"{'rank':>4} {'design_id':44} {'dmin':>7} {'dmax':>7} {'gap':>7} {'iptm':>6}")
        for r in sel[:a.top]:
            print(f"{r['rank_in_track']:>4} {r['design_id'][:44]:44} "
                  f"{r['dmin_mean']:>7.4f} {r['dmax_mean']:>7.4f} {r['gap']:>7.4f} {str(r['iptm'])[:6]:>6}")
        # How much the convention would change the picked set - the reason dmin was chosen.
        by_max = sorted(sel, key=lambda r: -r["dmax_mean"])[:a.top]
        overlap = len({r["design_id"] for r in sel[:a.top]} & {r["design_id"] for r in by_max})
        print(f"     top-{a.top} by dmin vs by dmax overlap: {overlap}/{a.top}\n")


if __name__ == "__main__":
    main()
