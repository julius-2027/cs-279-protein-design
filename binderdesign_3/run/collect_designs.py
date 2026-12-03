#!/usr/bin/env python3
"""
collect_designs.py - pool every design from every arm (and every chunk) into one table.

This is the join between the two halves of the pipeline. BoltzGen writes one
all_designs_metrics.csv per output directory; production shards an arm across many output
directories (see run/production_array.sbatch), so the designs for one track are spread over
dozens of files with design ids that are only unique within a file. Nothing downstream can
use that directly:

  * novelty_check.py check --designs  wants one CSV of (track, design_id, sequence)
  * select_final.py                   wants one ranked table per track
  * "how are my designs doing"        wants a per-arm quality summary

So this walks <root>/<arm>/all_designs_metrics.csv and <root>/<arm>/c*/all_designs_metrics.csv,
rewrites design ids to <arm>:<chunk>:<id> so they stay unique after pooling, carries every
metric column through unchanged, and prints the summary table.

COLUMN NAMES ARE DISCOVERED, NOT ASSUMED. The ipSAE column in particular differs by
protocol and by BoltzGen version, and the whole point of this campaign is that it may be
either the Boltz-2 proxy or the competition's own ESMFold2 metric. The preference order
below takes ESMFold2 whenever it is present. Which column was actually used is recorded per
row in `ipsae_col` and printed in the summary - check it, because a silent fallback from
ESMFold2 to Boltz-2 would make two halves of a table incomparable.

usage:
  python run/collect_designs.py --root out/pilot --arms run/arms.tsv --out run/designs
  python run/collect_designs.py --root out/production --arms run/arms.tsv --out run/designs_prod
"""
import argparse
import csv
import re
import statistics
import sys
from pathlib import Path

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
LENGTH_RANGE = {"VHH": (100, 150), "minibinder": (40, 100)}
TAG_MOTIFS = {
    "His-tag": r"H{6,}", "FLAG-tag": r"DYKDDDDK", "Myc-tag": r"EQKLISEEDL",
    "HA-tag": r"YPYDVPDYA", "Strep-tag": r"WSHPQFEK", "TEV site": r"ENLYFQ[GS]",
    "thrombin site": r"LVPRGS", "(GGGGS)n linker": r"(GGGGS){2,}",
}
# Preference order for the ranking column.
#
# esmfold2_* first: that is the organisers' metric (rules 5(2)), computed by the
# esmfold2_scoring step against the Dunbrack reference ipSAE implementation.
#
# designfolding-* IS DELIBERATELY ABSENT, and an earlier version of this list had it FIRST,
# on the grounds that a refolded score is closer to what the organisers do. That was wrong.
# `design_folding` refolds the designed chain IN ISOLATION, WITHOUT THE TARGET (analyze.py:
# "Compute refolding metrics when refolding the design only in absence of the target"); it is
# a designability check. get_fold_metrics returns the confidence keys unprefixed and
# analyze.py then prefixes the whole dict, so `designfolding-design_to_target_ipsae` exists -
# as the interface score of a prediction containing no interface. Boltz's confidence head
# takes its no-interface branch there and writes zeros (confidence.py:
# `out_dict["design_to_target_ipsae"] = torch.zeros_like(complex_plddt)`). design_folding
# only runs for protein-anything, so keeping it would have ranked tracks 5 and 7 - the
# minibinder tracks - on a constant. Use designfolding-rmsd / -lddt for what they mean:
# whether the binder holds its shape without the target.
# ipSAE is DIRECTIONAL, and the direction convention decides the ranking.
#
# WHICH CONVENTION THE ORGANIZERS USE IS NOT STATED. Rules 5(2) says only "structures are
# predicted with ESMFold2 and scored with ipSAE, using 1 seed, 1 sample, and no template. MSA
# is used only for the target sequence" - no direction, no d0 variant, no PAE cutoff. The max
# below is an INFERENCE from the reference implementation: esmfold2_ipsae_score.py's
# ipsae_pair says "Both directions plus the 'max' (what ipsae.py reports as the pair's
# ipSAE)", so a committee running Dunbrack's ipsae.py unmodified would get the max. That has
# not been confirmed with the organizers, and their own script's header says to ask them.
#
# Practical consequence, measured on 8,300 t7 designs: the median max-min gap is 0.002, but
# selection happens in the tail, where it is large - the top 20 by max and the top 20 by min
# share only 10 members. So do not bet the submission on either reading: prefer designs that
# clear the bar under BOTH (337 of 8,300 cleared 0.7 either way).
#
# BoltzGen writes three columns per model and ranks on the WRONG one for our purposes:
#   *_design_to_target_ipsae, *_target_to_design_ipsae, *_ipsae_min
# and *_ipsae_min is exactly min(d2t, t2d) - verified on all 2,768 pilot designs, 2768/2768
# exact matches. BoltzGen's own rank_esmfold2_ipsae_min therefore ranks on the minimum.
#
# The choice is not cosmetic. On the pilot, p99 is 0.227 under max and 0.131 under min, and
# 107 designs differ by more than 0.05. Ranking on the min discards the designs whose
# interface is confident in one direction only.
#
# So: prefer max(d2t, t2d), fall back to a single direction, and take *_ipsae_min only when
# nothing better exists - flagging it, because it is not the competition's number.
IPSAE_PAIRS = [
    ("esmfold2_design_to_target_ipsae", "esmfold2_target_to_design_ipsae", "esmfold2_max(d2t,t2d)"),
    ("design_to_target_ipsae", "target_to_design_ipsae", "boltz2_max(d2t,t2d)"),
]
IPSAE_COLS = ["esmfold2_design_to_target_ipsae", "esmfold2_ipsae_min",
              "design_to_target_ipsae", "design_ipsae_min"]


def ipsae_value(row):
    """(value, label) for one design, under the competition's max-of-both-directions rule."""
    for a, b, label in IPSAE_PAIRS:
        va, vb = fnum(row, a if a in row else None), fnum(row, b if b in row else None)
        if va is not None or vb is not None:
            return max(v for v in (va, vb) if v is not None), label
    col = pick(row, IPSAE_COLS)
    return fnum(row, col), (col or "")
SEQ_COLS = ["designed_chain_sequence", "designed_sequence", "sequence", "binder_sequence"]
ID_COLS = ["design_id", "design", "id", "name", "sample_name"]
PATCH_COLS = ["design_largest_hydrophobic_patch_refolded", "design_largest_hydrophobic_patch"]
PHOB_COLS = ["design_chain_hydrophobicity", "design_hydrophobicity"]


def pick(row, names):
    for n in names:
        if n in row and str(row[n]).strip() not in ("", "None", "nan"):
            return n
    return None


def fnum(row, col):
    if not col:
        return None
    try:
        return float(row[col])
    except (KeyError, TypeError, ValueError):
        return None


def compliance(seq, kind):
    """Rules 4(1). Returns '' if submittable, else the first reason it is not."""
    lo, hi = LENGTH_RANGE[kind]
    if not seq:
        return "no sequence"
    if not lo <= len(seq) <= hi:
        return f"length {len(seq)} (need {lo}-{hi})"
    if set(seq) - STANDARD_AA:
        return "non-standard aa"
    for name, pat in TAG_MOTIFS.items():
        if re.search(pat, seq):
            return name
    return ""


def find_metric_files(root, arm):
    """Every all_designs_metrics.csv anywhere under <root>/<arm>, with a chunk label.

    Searched recursively rather than at a fixed depth, because the file is NOT at the
    --output root: the filter step writes it to <output>/final_ranked_designs/ (filter.py
    sets `self.outdir = outdir / "final_ranked_designs"`). So the pilot's copies are at
    <root>/<arm>/final_ranked_designs/ and production's at <root>/<arm>/<chunk>/
    final_ranked_designs/. Hard-coding either layout breaks on the other, and a wrong path
    here is silent - it looks exactly like "the job never ran".

    The chunk label is the path from the arm directory with final_ranked_designs dropped,
    so ids stay unique across chunks and an unchunked arm still gets a stable 'c0'.
    """
    base = Path(root) / arm
    found = []
    for p in sorted(base.rglob("all_designs_metrics.csv")):
        parts = [x for x in p.parent.relative_to(base).parts if x != "final_ranked_designs"]
        found.append(("_".join(parts), p))
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="out/pilot or out/production")
    ap.add_argument("--arms", default="run/arms.tsv")
    ap.add_argument("--out", default="run/designs",
                    help="prefix: writes <out>.csv (all columns) and <out>_novelty_in.csv")
    ap.add_argument("--ipsae-cut", type=float, default=0.50,
                    help="tail threshold used only for the printed summary")
    ap.add_argument("--compliant-only", action="store_true",
                    help="drop non-compliant designs from the output files entirely")
    a = ap.parse_args()

    arms = list(csv.DictReader(open(a.arms, newline="", encoding="utf-8-sig"), delimiter="\t"))
    arms = [{k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()} for r in arms]

    rows, per_arm, all_cols, missing = [], [], [], []
    for arm in arms:
        name, kind = arm["arm"], arm["kind"]
        files = find_metric_files(a.root, name)
        if not files:
            missing.append(name)
            continue
        got, icols = [], set()
        for chunk, path in files:
            recs = list(csv.DictReader(open(path, newline="", encoding="utf-8-sig")))
            if not recs:
                continue
            scol = pick(recs[0], SEQ_COLS)
            idcol = pick(recs[0], ID_COLS)
            pcol, hcol = pick(recs[0], PATCH_COLS), pick(recs[0], PHOB_COLS)
            if scol is None:
                print(f"  [warn] {path}: no sequence column among {SEQ_COLS}", file=sys.stderr)
                continue
            for i, r in enumerate(recs):
                seq = re.sub(r"[^A-Za-z]", "", r.get(scol) or "").upper()
                raw_id = (r.get(idcol) or f"row{i}").strip() if idcol else f"row{i}"
                ival, ilabel = ipsae_value(r)
                if ilabel:
                    icols.add(ilabel)
                out = dict(r)
                out.update(
                    design_id=f"{name}:{chunk or 'c0'}:{raw_id}",
                    arm=name, chunk=chunk or "c0", track=arm["track"], kind=kind,
                    sequence=seq, length=len(seq),
                    ipsae=ival, ipsae_col=ilabel,
                    hydrophobic_patch=fnum(r, pcol), hydrophobicity=fnum(r, hcol),
                    noncompliant=compliance(seq, kind))
                got.append(out)
                for c in out:
                    if c not in all_cols:
                        all_cols.append(c)
        if not got:
            missing.append(name)
            continue
        rows.extend(got)

        ok = [g for g in got if not g["noncompliant"]]
        scored = sorted((g["ipsae"] for g in ok if g["ipsae"] is not None), reverse=True)
        reasons = {}
        for g in got:
            if g["noncompliant"]:
                key = re.sub(r"^length \d+", "length", g["noncompliant"])
                reasons[key] = reasons.get(key, 0) + 1
        per_arm.append(dict(
            arm=name, track=int(arm["track"]), kind=kind, chunks=len(files),
            n=len(got), n_compliant=len(ok), n_scored=len(scored),
            best=round(scored[0], 4) if scored else None,
            p90=round(scored[max(0, len(scored) // 10 - 1)], 4) if scored else None,
            median=round(statistics.median(scored), 4) if scored else None,
            n_above_cut=sum(1 for s in scored if s >= a.ipsae_cut),
            tail_rate=round(sum(1 for s in scored if s >= a.ipsae_cut) / len(got), 3) if got else 0,
            ipsae_col="/".join(sorted(icols)) or "NONE",
            top_reject=max(reasons, key=reasons.get) if reasons else ""))

    if not rows:
        # Say what IS there. The usual causes are a --root that points one level off and an
        # arms.tsv whose arm names do not match the output directories, and both look
        # identical from an empty result.
        base = Path(a.root)
        msg = [f"no metrics found under {base} for any arm in {a.arms}"]
        if not base.exists():
            msg.append(f"  {base} does not exist - check --root")
        else:
            subs = sorted(p.name for p in base.iterdir() if p.is_dir())
            msg.append(f"  {len(subs)} directories in {base}: {', '.join(subs[:8])}"
                       + (" ..." if len(subs) > 8 else ""))
            hits = list(base.rglob("all_designs_metrics.csv"))
            if hits:
                msg.append(f"  but {len(hits)} all_designs_metrics.csv exist, e.g.")
                for h in hits[:3]:
                    msg.append(f"    {h}")
                msg.append("  so the arm names in --arms do not match these directories")
            else:
                msg.append("  and no all_designs_metrics.csv anywhere beneath it - the"
                           " filter step has not run, or --root is the wrong level")
        raise SystemExit("\n".join(msg))

    if a.compliant_only:
        rows = [r for r in rows if not r["noncompliant"]]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    full = out.with_suffix(".csv") if out.suffix != ".csv" else out
    with open(full, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # novelty_check.py reads exactly these three columns and ignores the rest.
    nov = full.with_name(full.stem + "_novelty_in.csv")
    with open(nov, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["track", "design_id", "sequence"])
        for r in rows:
            if not r["noncompliant"] and r["sequence"]:
                w.writerow([r["track"], r["design_id"], r["sequence"]])

    summary = full.with_name(full.stem + "_by_arm.csv")
    with open(summary, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_arm[0]))
        w.writeheader()
        w.writerows(sorted(per_arm, key=lambda r: (r["track"], -(r["tail_rate"] or 0))))

    hdr = f"{'arm':28s} {'n':>6s} {'ok':>6s} {'best':>7s} {'p90':>7s} {'med':>7s} " \
          f"{'>=' + str(a.ipsae_cut):>7s} {'rate':>6s}  ipsae_col"
    print(hdr)
    print("-" * len(hdr))
    for t in sorted({r["track"] for r in per_arm}):
        grp = [r for r in per_arm if r["track"] == t]
        for r in sorted(grp, key=lambda r: -(r["tail_rate"] or 0)):
            fmt = lambda v: f"{v:7.4f}" if isinstance(v, float) else f"{'-':>7s}"  # noqa: E731
            print(f"{r['arm']:28s} {r['n']:6d} {r['n_compliant']:6d} "
                  f"{fmt(r['best'])} {fmt(r['p90'])} {fmt(r['median'])} "
                  f"{r['n_above_cut']:7d} {r['tail_rate']:6.3f}  {r['ipsae_col']}"
                  + (f"   [{r['top_reject']}]" if r["top_reject"] else ""))
        tot = sum(r["n"] for r in grp)
        tok = sum(r["n_compliant"] for r in grp)
        tail = sum(r["n_above_cut"] for r in grp)
        print(f"{'  track ' + str(t) + ' total':28s} {tot:6d} {tok:6d} "
              f"{'':7s} {'':7s} {'':7s} {tail:7d}")
        print()

    cols = {r["ipsae_col"] for r in per_arm}
    if len(cols) > 1:
        print(f"!! MIXED RANKING COLUMNS: {sorted(cols)}")
        print("   Designs scored with different metrics are NOT comparable. Rescore the odd")
        print("   ones out (MODE=rescore run/production_array.sbatch) before selecting.")
    elif not any(c.startswith("esmfold2") for c in cols):
        print("NOTE: ranking on the Boltz-2 proxy, not the competition's ESMFold2 ipSAE.")
    if any("ipsae_min" in c for c in cols):
        print("NOTE: ranked on an *_ipsae_min column - the MINIMUM of the two directions.")
        print("   Dunbrack's ipsae.py, which the competition reproduces, reports the MAXIMUM.")
        print("   This CSV lacks the target_to_design column needed to compute it, so these")
        print("   numbers are pessimistic and ordered differently from the organizers'.")

    if missing:
        print(f"\nno metrics for {len(missing)} arm(s): {', '.join(missing)}")
    print(f"\n{len(rows)} designs -> {full}")
    print(f"novelty input -> {nov}")
    print(f"per-arm summary -> {summary}")


if __name__ == "__main__":
    main()
