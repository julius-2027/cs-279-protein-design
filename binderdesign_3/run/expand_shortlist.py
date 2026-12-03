#!/usr/bin/env python3
"""expand_shortlist.py - did the BoltzGen screen throw away designs that score well under the rules?

THE WORRY. The 1,094-design shortlist was picked by BoltzGen's internal ESMFold2 step, which
hard-disables the MSA for BOTH chains and ran against the 193-residue CIF construct. Rules 5(2)
scoring uses an MSA on the target chain and the 219-residue UniProt construct. Measured on
2026-11-28, changing ONLY the construct and target MSA moved the t7 ranking to spearman 0.86
with a p90 rank movement of 34 and individual swings up to 0.43 ipSAE. The screen differs from
the rules by more than that. If screen rank predicts official rank poorly, then designs the
screen ranked 3,000th could be in the official top 20 - and they were never scored.

WHAT THIS MEASURES. On the designs that have BOTH a screen score and an official score, it
reports the rank correlation and, more usefully, RECALL: of the official top K, how many were
inside the screen's top N? If recall is high the screen is a safe filter and the shortlist is
fine. If recall is low the shortlist is a biased sample and scoring more designs is the single
highest-value use of idle GPU time.

    python run/expand_shortlist.py --designs run/t7_designs.csv --official ranked_official.csv
    python run/expand_shortlist.py --designs run/t7_designs.csv --official ranked_official.csv \
        --emit rescore_expand.csv --n 2500

THE RECALL NUMBER IS MEASURED ON A TRUNCATED SAMPLE and is therefore OPTIMISTIC. Only designs
the screen already liked were ever scored officially, so this cannot see a design the screen
ranked 5,000th that would have scored 0.9. It measures how much reordering happens WITHIN the
shortlist, which is a lower bound on how much happens outside it. Read a poor recall as proof
the screen is unreliable; do not read a good recall as proof that it is reliable.
"""
import argparse
import csv
import sys


def spearman(xs, ys):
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
    num = sum((p - mx) * (q - my) for p, q in zip(rx, ry))
    den = (sum((p - mx) ** 2 for p in rx) * sum((q - my) ** 2 for q in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", required=True, help="t7_designs.csv: every design + screen score")
    ap.add_argument("--official", required=True, help="ranked_official.csv from rank_rescored.py")
    ap.add_argument("--track", type=int, default=7)
    ap.add_argument("--screen-key", default="mn", help="screen column: mn (direction-min) or mx")
    ap.add_argument("--emit", default="", help="write the next --n unscored designs to this CSV")
    ap.add_argument("--n", type=int, default=2500,
                    help="how many extra designs to emit; 0 = every unscored design")
    ap.add_argument("--min-len", type=int, default=40)
    ap.add_argument("--max-len", type=int, default=100)
    a = ap.parse_args()

    screen = {}
    with open(a.designs, newline="") as f:
        for r in csv.DictReader(f):
            try:
                v = float(r[a.screen_key])
            except (ValueError, TypeError, KeyError):
                continue                       # orphans have no score; skip them here
            seq = (r.get("seq") or "").strip()
            if not seq:
                continue
            screen[r["design_id"]] = (v, seq)
    print("screen: %d designs with a %s score and a sequence" % (len(screen), a.screen_key))

    official = {}
    with open(a.official, newline="") as f:
        for r in csv.DictReader(f):
            if int(r["track"]) != a.track:
                continue
            try:
                official[r["design_id"]] = float(r["dmin_mean"])
            except (ValueError, KeyError):
                continue
    print("official: %d designs scored under rules 5(2)" % len(official))

    common = sorted(set(screen) & set(official))
    print("both: %d" % len(common))
    if len(common) < 20:
        sys.exit("too few designs scored both ways to say anything")

    sv = [screen[d][0] for d in common]
    ov = [official[d] for d in common]
    print("\nspearman(screen %s, official dmin) = %.4f" % (a.screen_key, spearman(sv, ov)))

    # Recall: of the official top K, how many sit in the screen's top N *of the shared set*?
    by_screen = sorted(common, key=lambda d: -screen[d][0])
    by_offic = sorted(common, key=lambda d: -official[d])
    srank = {d: i for i, d in enumerate(by_screen, 1)}
    print("\nof the official top K, how many were in the screen's top N (shared set of %d):"
          % len(common))
    print("      %s" % "".join("%8s" % ("N=%d" % n) for n in (20, 50, 100, 200, 400)))
    for K in (10, 20, 50, 100):
        if K > len(common):
            continue
        topK = by_offic[:K]
        row = "".join("%7d%%" % round(100.0 * sum(1 for d in topK if srank[d] <= n) / K)
                      for n in (20, 50, 100, 200, 400))
        print("  K=%-3d %s" % (K, row))

    worst = max(by_offic[:20], key=lambda d: srank[d])
    print("\nworst screen rank among the official top 20: %s at screen rank %d of %d"
          % (worst, srank[worst], len(common)))
    print("  screen %.4f -> official %.4f" % (screen[worst][0], official[worst]))

    if not a.emit:
        print("\n(pass --emit FILE --n N to write the next N unscored designs)")
        return

    # Next N by screen rank that have never been scored officially, length-filtered to the
    # minibinder range so GPU time is not spent on designs that cannot be submitted anyway.
    pool = [d for d in screen if d not in official
            and a.min_len <= len(screen[d][1]) <= a.max_len]
    pool.sort(key=lambda d: -screen[d][0])
    take = pool if a.n <= 0 else pool[:a.n]
    with open(a.emit, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["track", "design_id", "sequence"], lineterminator="\n")
        w.writeheader()
        for d in take:
            w.writerow({"track": a.track, "design_id": d, "sequence": screen[d][1]})
    print("\nwrote %s: %d designs, screen %s from %.4f down to %.4f"
          % (a.emit, len(take), a.screen_key,
             screen[take[0]][0] if take else 0.0, screen[take[-1]][0] if take else 0.0))
    print("%d unscored designs remain below that" % max(0, len(pool) - len(take)))


if __name__ == "__main__":
    main()
