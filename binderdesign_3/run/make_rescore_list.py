#!/usr/bin/env python3
"""make_rescore_list.py - build designs.csv for esmfold2_ipsae_score.py from pooled run CSVs.

The BoltzGen screen scored every design with msa_depth=1 and BoltzGen's own loop/step settings.
This selects the shortlist worth re-scoring under rules 5(2) (target MSA, 1 sample, 1 seed) and
writes the three columns esmfold2_ipsae_score.py wants: track,design_id,sequence.

Selection is the UNION of the top --top by each direction convention, because the rules do not
say which one the organizers use (see analyze_t7.py). Taking the union costs a few percent more
folds than picking one and removes the need to have guessed right.

Sequences are deduplicated: identical chains fold to the same structure, so scoring a duplicate
twice buys nothing. The dropped ids are recorded in the companion .dups.csv so a hit can be
traced back to every chunk that produced it.

  python run/make_rescore_list.py --top 500 --out run/rescore_designs.csv \
      6:run/t6_designs.csv 7:run/t7_designs.csv
"""
import argparse
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", metavar="TRACK:CSV",
                    help="e.g. 6:run/t6_designs.csv 7:run/t7_designs.csv")
    ap.add_argument("--top", type=int, default=500, help="per track, per convention")
    ap.add_argument("--min-score", type=float, default=0.0,
                    help="also require max(d2t,t2d) >= this")
    ap.add_argument("--out", default="run/rescore_designs.csv")
    a = ap.parse_args()

    picked, dups, summary = [], [], []
    for src in a.sources:
        track, path = src.split(":", 1)
        rows = [r for r in csv.DictReader(open(path, newline="", encoding="utf-8-sig"))]
        for r in rows:
            for k in ("mx", "mnd"):
                try:
                    r[k] = float(r[k])
                except (TypeError, ValueError):
                    r[k] = -1.0
        rows = [r for r in rows if r["seq"] and r["mx"] >= a.min_score]
        top = {r["design_id"]: r for key in ("mx", "mnd")
               for r in sorted(rows, key=lambda x: -x[key])[:a.top]}
        # Deduplicate by sequence, keeping the highest-ranked id for each distinct chain.
        seen = {}
        for r in sorted(top.values(), key=lambda x: -max(x["mx"], x["mnd"])):
            if r["seq"] in seen:
                dups.append(dict(track=track, kept=seen[r["seq"]], dropped=r["design_id"]))
                continue
            seen[r["seq"]] = r["design_id"]
            picked.append(dict(track=track, design_id=r["design_id"], sequence=r["seq"]))
        summary.append((track, len(rows), len(top), len(seen)))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["track", "design_id", "sequence"])
        w.writeheader()
        w.writerows(picked)
    if dups:
        with open(out.with_suffix(".dups.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["track", "kept", "dropped"])
            w.writeheader()
            w.writerows(dups)

    print(f"{'track':>6}{'pooled':>9}{'top union':>11}{'unique seq':>12}")
    for t, n, u, s in summary:
        print(f"{t:>6}{n:>9}{u:>11}{s:>12}")
    print(f"\n{len(picked)} designs -> {out}")
    if dups:
        print(f"{len(dups)} duplicate sequences dropped -> {out.with_suffix('.dups.csv')}")
    lens = [len(r["sequence"]) for r in picked]
    print(f"binder length: min {min(lens)} median {sorted(lens)[len(lens)//2]} max {max(lens)}")


if __name__ == "__main__":
    main()
