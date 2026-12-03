#!/usr/bin/env python3
"""
summarize_pilot.py - rank pilot arms by TAIL performance and emit a production budget.

You submit 20 sequences per track, so what matters is how many designs an arm puts above a
high bar, not its average. An arm with a mediocre median and a fat right tail beats an arm
with a good median and no tail. This ranks on the count above --ipsae-cut among designs that
would actually be ACCEPTED by the competition, then splits a production budget accordingly.

Compliance gate applied before any scoring (rules section 4(1)):
  * VHH 100-150 aa, minibinder 40-100 aa
  * the 20 standard amino acids only (no X / UNK)
  * no tag, linker or protease-site motifs
Designs failing the gate are counted but never scored - a high-ipSAE sequence that is 97 aa
long is worth nothing on a VHH track.

usage:
  python summarize_pilot.py --pilot-root out/pilot --arms run/arms.tsv \
      --total-per-track 3000 --out run/pilot_summary.csv
"""
import argparse
import csv
import re
import statistics
from pathlib import Path

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
LENGTH_RANGE = {"VHH": (100, 150), "minibinder": (40, 100)}
TAG_MOTIFS = {
    "His-tag": r"H{6,}", "FLAG-tag": r"DYKDDDDK", "Myc-tag": r"EQKLISEEDL",
    "HA-tag": r"YPYDVPDYA", "Strep-tag": r"WSHPQFEK", "TEV site": r"ENLYFQ[GS]",
    "thrombin site": r"LVPRGS", "(GGGGS)n linker": r"(GGGGS){2,}",
}
# Preference order. boltzgen >= 0.3.2 adds an esmfold2_scoring step that computes ipSAE with
# ESMFold2 against the Dunbrack reference implementation - that IS the competition's metric, so
# take it whenever it is present and only fall back to the Boltz-2 columns otherwise.
# Note design_folding runs for protein-anything (minibinders) but NOT for nanobody-anything,
# so the designfolding-* columns exist on tracks 5 and 7 only.
IPSAE_COLS = ["esmfold2_ipsae_min", "esmfold2_design_to_target_ipsae", "esmfold2_score",
              "designfolding-design_to_target_ipsae", "design_to_target_ipsae",
              "designfolding-design_ipsae_min", "design_ipsae_min"]
SEQ_COLS = ["designed_chain_sequence", "designed_sequence", "sequence"]
# Developability proxies, reported per arm so a site that only yields sticky designs is
# visible before the production budget is committed. These do not affect the allocation -
# the budget follows the ipSAE tail - they are here because an arm with a good tail and a
# uniformly huge hydrophobic patch is a warning, and run/select_final.py will have to break
# its ties against that. Rules section 8 scores AC-SINS and BVP in the wet lab; largest
# hydrophobic patch is the usual in-silico stand-in for both.
PATCH_COLS = ["design_largest_hydrophobic_patch_refolded", "design_largest_hydrophobic_patch"]
PHOB_COLS = ["design_chain_hydrophobicity", "design_hydrophobicity"]


def pick(row, names):
    for n in names:
        if n in row and row[n] not in ("", None):
            return n
    return None


def compliant(seq, kind):
    lo, hi = LENGTH_RANGE[kind]
    if not seq or not lo <= len(seq) <= hi:
        return False, f"length {len(seq)}"
    if set(seq) - STANDARD_AA:
        return False, "non-standard aa"
    for name, pat in TAG_MOTIFS.items():
        if re.search(pat, seq):
            return False, name
    return True, ""


def load_arm(path, kind):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8-sig")))
    if not rows:
        return [], [], {}
    scol = pick(rows[0], SEQ_COLS)
    icol = pick(rows[0], IPSAE_COLS)
    pcol, hcol = pick(rows[0], PATCH_COLS), pick(rows[0], PHOB_COLS)
    good, reasons, dev = [], {}, {"patch": [], "phob": []}
    for r in rows:
        seq = re.sub(r"\s+", "", (r.get(scol) or "")).upper()
        ok, why = compliant(seq, kind)
        if not ok:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        try:
            good.append((float(r[icol]), seq, r))
        except (KeyError, TypeError, ValueError):
            reasons["no ipsae"] = reasons.get("no ipsae", 0) + 1
            continue
        for key, col in (("patch", pcol), ("phob", hcol)):
            try:
                dev[key].append(float(r[col]))
            except (KeyError, TypeError, ValueError):
                pass
    return rows, good, reasons, dev


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot-root", default="out/pilot")
    ap.add_argument("--arms", default="run/arms.tsv")
    ap.add_argument("--ipsae-cut", type=float, default=0.50,
                    help="tail threshold; raise it if most arms clear it easily")
    ap.add_argument("--total-per-track", type=int, default=3000)
    ap.add_argument("--min-share", type=float, default=0.10,
                    help="floor on any arm's share, so a weak pilot is not a death sentence")
    ap.add_argument("--out", default="run/pilot_summary.csv")
    a = ap.parse_args()

    arms = list(csv.DictReader(open(a.arms), delimiter="\t"))
    results = []
    for arm in arms:
        p = Path(a.pilot_root) / arm["arm"] / "all_designs_metrics.csv"
        if not p.exists():
            print(f"  [missing] {arm['arm']}")
            continue
        rows, good, reasons, dev = load_arm(p, arm["kind"])
        scores = sorted((g[0] for g in good), reverse=True)
        med = lambda v: round(statistics.median(v), 2) if v else ""  # noqa: E731
        n_tail = sum(1 for s in scores if s >= a.ipsae_cut)
        results.append(dict(
            arm=arm["arm"], track=int(arm["track"]), kind=arm["kind"],
            n_designs=len(rows), n_compliant=len(good),
            compliant_frac=round(len(good) / len(rows), 3) if rows else 0.0,
            n_above_cut=n_tail,
            tail_rate=round(n_tail / len(rows), 3) if rows else 0.0,
            best=round(scores[0], 4) if scores else 0.0,
            p90=round(scores[max(0, len(scores) // 10 - 1)], 4) if scores else 0.0,
            median=round(statistics.median(scores), 4) if scores else 0.0,
            med_hydrophobic_patch=med(dev["patch"]),
            med_hydrophobicity=med(dev["phob"]),
            top_reject=max(reasons, key=reasons.get) if reasons else "",
            n_rejected=len(rows) - len(good)))

    if not results:
        raise SystemExit(f"no pilot metrics found under {a.pilot_root}")

    # allocate production budget within each track, proportional to tail rate
    for t in sorted({r["track"] for r in results}):
        grp = [r for r in results if r["track"] == t]
        tot = sum(r["tail_rate"] for r in grp)
        n = len(grp)
        for r in grp:
            share = (r["tail_rate"] / tot) if tot > 0 else 1.0 / n
            share = max(share, a.min_share)
            r["_raw"] = share
        s = sum(r["_raw"] for r in grp)
        for r in grp:
            r["share"] = round(r["_raw"] / s, 3)
            r["production_designs"] = int(round(r["share"] * a.total_per_track))
            del r["_raw"]

    results.sort(key=lambda r: (r["track"], -r["tail_rate"]))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    hdr = (f"{'arm':28s} {'cmpl':>5} {'tail':>6} {'p90':>6} {'best':>6} {'patch':>7} "
           f"{'share':>6} {'designs':>8}  top_reject")
    print(hdr)
    print("-" * len(hdr))
    cur = None
    for r in results:
        if r["track"] != cur:
            cur = r["track"]
            print(f"--- track {cur} ({r['kind']})")
        print(f"{r['arm']:28s} {r['compliant_frac']:5.2f} {r['tail_rate']:6.3f} "
              f"{r['p90']:6.3f} {r['best']:6.3f} {str(r['med_hydrophobic_patch']):>7} "
              f"{r['share']:6.3f} {r['production_designs']:8d}  {r['top_reject']}")
    print(f"\n-> {a.out}")
    print("Sanity-check compliant_frac before trusting any share: an arm whose designs are "
          "mostly rejected on length is a scaffold problem, not an epitope verdict.")


if __name__ == "__main__":
    main()
