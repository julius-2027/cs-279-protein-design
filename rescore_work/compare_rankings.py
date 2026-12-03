#!/usr/bin/env python3
"""compare_rankings.py - how much did the target construct change the ranking?

The designs were generated against the RESOLVED portion of the reference structure (t7: 193 aa
from 3DI3 chain B). The brief defines the target by UniProt accession and residue range (t7:
P16871-1 Glu21-Asp239, 219 aa) and says reference structures are illustrative only. Both
rankings therefore exist:

    ranked.csv           scored against the 193-residue CIF construct
    ranked_official.csv  scored against the 219-residue UniProt construct

They cannot be identical: ipSAE's d0 normalisation is a function of chain length, so lengthening
the target shifts every score. The question is whether it shifts them UNIFORMLY - in which case
the ordering survives and the construct correction is a footnote - or whether it reorders the
top, in which case the submitted set has to be rebuilt from the official ranking.

    python run/compare_rankings.py --a ranked.csv --b ranked_official.csv --top 20

Reports, per track: overlap of the top N, Spearman rho over the designs both files scored, the
median and worst rank movement, and the mean score shift. The overlap number is the one that
goes in METHOD_SUMMARY_track7.md section 3.

ONLY DESIGNS PRESENT IN BOTH FILES ARE COMPARED, and the count is printed. A partial rescore
makes the overlap look artificially low - a design missing from B cannot be in B's top N - so
check that n_common is close to the size of A before quoting the number.
"""
import argparse
import csv
import statistics as st
from collections import defaultdict


def load(path, key):
    """{track: {design_id: score}}, skipping rows with no usable score."""
    out = defaultdict(dict)
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        if key not in (rd.fieldnames or []):
            raise SystemExit("%s has no column %r; it has %s" % (path, key, rd.fieldnames))
        for r in rd:
            try:
                out[int(r["track"])][r["design_id"]] = float(r[key])
            except (ValueError, TypeError, KeyError):
                continue
    return out


def spearman(xs, ys):
    """Rank correlation without scipy. Ties get their average rank."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                rk[order[k]] = avg
            i = j + 1
        return rk
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline ranking (CIF construct)")
    ap.add_argument("--b", required=True, help="comparison ranking (official construct)")
    ap.add_argument("--key", default="dmin_mean", help="score column in both files")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--out", default="", help="write the per-design comparison to this CSV")
    ap.add_argument("--emit-robust", default="", metavar="CSV",
                    help="write a ranking whose score is min(A, B) per design, in the same "
                         "format as the inputs, so it drops straight into select_candidates.py")
    a = ap.parse_args()

    A, B = load(a.a, a.key), load(a.b, a.key)
    rows_out = []

    for track in sorted(set(A) | set(B)):
        ta, tb = A.get(track, {}), B.get(track, {})
        common = sorted(set(ta) & set(tb))
        print("\n=== track %d" % track)
        print("  %-28s %5d designs" % (a.label_a + " (" + a.a + ")", len(ta)))
        print("  %-28s %5d designs" % (a.label_b + " (" + a.b + ")", len(tb)))
        print("  scored in both               %5d" % len(common))
        if len(common) < 2:
            print("  too few shared designs to compare")
            continue
        if len(common) < 0.9 * len(ta):
            print("  [warn] %d of %d designs in %s are missing from %s - the overlap below is a"
                  % (len(ta) - len(common), len(ta), a.label_a, a.label_b))
            print("         LOWER BOUND, because a missing design cannot appear in the top %d"
                  % a.top)

        # Rank within the shared set only, so the two orderings are over identical populations.
        ra = {d: i for i, d in enumerate(sorted(common, key=lambda d: -ta[d]), 1)}
        rb = {d: i for i, d in enumerate(sorted(common, key=lambda d: -tb[d]), 1)}

        topa = {d for d in common if ra[d] <= a.top}
        topb = {d for d in common if rb[d] <= a.top}
        keep = topa & topb
        n = min(a.top, len(common))
        print("  top-%d overlap                %5d / %d  (%.0f%%)"
              % (n, len(keep), n, 100.0 * len(keep) / n))

        moves = [abs(ra[d] - rb[d]) for d in common]
        shifts = [tb[d] - ta[d] for d in common]
        print("  spearman rho                 %7.4f" % spearman([ta[d] for d in common],
                                                                [tb[d] for d in common]))
        print("  rank movement  median %d, p90 %d, max %d"
              % (st.median(moves), sorted(moves)[int(0.9 * (len(moves) - 1))], max(moves)))
        print("  score shift %s-%s  mean %+.4f, sd %.4f"
              % (a.label_b, a.label_a, st.mean(shifts),
                 st.pstdev(shifts) if len(shifts) > 1 else 0.0))

        dropped = sorted(topa - topb, key=lambda d: ra[d])
        gained = sorted(topb - topa, key=lambda d: rb[d])
        if dropped:
            print("  left the top %d:" % n)
            for d in dropped[:10]:
                print("    %-44s %s rank %3d (%.4f) -> %s rank %3d (%.4f)"
                      % (d, a.label_a, ra[d], ta[d], a.label_b, rb[d], tb[d]))
        if gained:
            print("  entered the top %d:" % n)
            for d in gained[:10]:
                print("    %-44s %s rank %3d (%.4f) -> %s rank %3d (%.4f)"
                      % (d, a.label_a, ra[d], ta[d], a.label_b, rb[d], tb[d]))

        for d in common:
            rows_out.append({"track": track, "design_id": d,
                             "score_a": round(ta[d], 5), "score_b": round(tb[d], 5),
                             "rank_a": ra[d], "rank_b": rb[d],
                             "rank_delta": rb[d] - ra[d],
                             "score_delta": round(tb[d] - ta[d], 5),
                             "in_top_a": int(d in topa), "in_top_b": int(d in topb)})

    # CONSTRUCT-ROBUST RANKING. Measured on tracks 6 and 7, moving from the 193-residue CIF
    # construct to the 219-residue UniProt construct shifted scores by mean +0.018 with sd 0.128
    # (t7) - the typical design barely moves but individual designs swing by 0.4, and some go
    # to and from exactly 0.0, meaning no interface survived the PAE cutoff at all. The order is
    # therefore only moderately stable (spearman 0.86, p90 rank movement 34).
    #
    # The organisers score against their own construct with their own MSA, neither of which will
    # be byte-identical to either of these. A design that tops one ranking may be exploiting that
    # particular input; a design that scores well under BOTH is showing a complex that survives
    # perturbation. min(A, B) is the same robustness argument already used to pick the ipSAE
    # direction: it is a lower bound that holds whichever input the organisers actually use, and
    # min(min(A,B), either) is still min(A,B), so there is no residual case.
    #
    # A design missing from either file is DROPPED, not scored on the file that has it - a
    # one-sided score is not evidence of robustness. Check the printed count before using this.
    if a.emit_robust:
        rob = []
        for track in sorted(set(A) | set(B)):
            ta, tb = A.get(track, {}), B.get(track, {})
            for d in sorted(set(ta) & set(tb)):
                rob.append({"track": track, "design_id": d,
                            "dmin_mean": round(min(ta[d], tb[d]), 5),
                            "score_a": round(ta[d], 5), "score_b": round(tb[d], 5)})
        rob.sort(key=lambda r: (r["track"], -r["dmin_mean"]))
        with open(a.emit_robust, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["track", "design_id", "dmin_mean",
                                              "score_a", "score_b"], lineterminator="\n")
            w.writeheader()
            w.writerows(rob)
        print("\nwrote %s (%d designs scored under both constructs)" % (a.emit_robust, len(rob)))
        for track in sorted({r["track"] for r in rob}):
            tt = [r for r in rob if r["track"] == track][:5]
            print("  track %d top 5 by min(%s, %s):" % (track, a.label_a, a.label_b))
            for r in tt:
                print("    %-44s %.4f  (%s %.4f / %s %.4f)"
                      % (r["design_id"], r["dmin_mean"], a.label_a, r["score_a"],
                         a.label_b, r["score_b"]))

    if a.out and rows_out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(sorted(rows_out, key=lambda r: (r["track"], r["rank_b"])))
        print("\nwrote", a.out)


if __name__ == "__main__":
    main()
