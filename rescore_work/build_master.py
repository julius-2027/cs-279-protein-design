#!/usr/bin/env python3
"""build_master.py - one row per design, every metric that bears on picking the final 20.

    cd ~/rescore_work
    python build_master.py --out master_t7.csv --preview 25

Runs fine on a PARTIAL rescore. Shards still in flight simply leave dmin_mean blank; the
coverage report says how many, and --preview ranks what exists so there is always something
submittable. Re-run it when the stragglers land - it is regenerated, never edited.

DESIGNED AS A SUPERSET OF rank_rescored.py's OUTPUT
---------------------------------------------------
track, design_id, dmin_mean, dmax_mean, gap, iptm, sequence keep those exact names, so this
file drops straight into

    python select_candidates.py --ranked master_t7.csv --novelty novelty_report.csv ...

with no change to select_candidates.py. Renaming dmin_mean to something tidier would make
this a second thing that needs its own tooling.

TWO RULES THIS FILE EXISTS TO ENFORCE
-------------------------------------
1. MISSING IS NOT ZERO. ipSAE 0.0 is a real score - it means no residue pair survived the
   PAE cutoff, which is what the negative control in the figure scores. An unscored design
   gets an EMPTY cell and an empty official_source. Zero-filling would silently promote
   1,400 unscored designs to "measured and bad", or worse, hide them among real zeros.

2. EVERY SCORE COLUMN IS NAMESPACED BY ITS SOURCE. Three incompatible ipSAE flavours exist
   in this project: the BoltzGen screen (193-aa construct, MSA disabled on both chains,
   best-of-N samples), an early rescore against the same 193-aa construct, and the rules
   5(2) rescore against the 219-residue UniProt construct with a target MSA and 1 sample.
   A column called "ipsae" would be a live hazard. Hence screen_*, cif_*, and the official
   numbers under rank_rescored.py's own names. The config string is carried as a column
   because it is the ONLY thing in the data that distinguishes msa1 from msa0 - config_tag()
   does not record the target construct, which is how job 13516549 scored four shards
   against the wrong target without anything in the CSV showing it.
"""
import argparse
import csv
import glob
import os
import re
import statistics as st
import sys
from collections import defaultdict

# Columns lifted straight out of BoltzGen's all_designs_metrics.csv. Everything here is
# either a self-consistency measure, an interface descriptor, or needed for the 4(1)
# disclosure. The other ~170 columns stay in the raw tree.
METRIC_COLS = [
    # self-consistency, step 3 (complex refold) and step 4 (monomer refold)
    "bb_target_aligned_rmsd_design",   # binder RMSD with the target held fixed - the pose test
    "bb_rmsd",                         # whole complex, backbone: this IS filter_rmsd
    "bb_rmsd_design",                  # binder alone, complex-aligned
    "bb_rmsd_target",                  # target alone - large means the target relaxed
    "designfolding-bb_rmsd",           # monomer refold, step 4
    # interface descriptors, measured on the refolded complex
    "delta_sasa_refolded",
    "plip_hbonds_refolded",
    "design_largest_hydrophobic_patch_refolded",
    "design_chain_hydrophobicity",
    # Boltz-2's own interface confidence - a second opinion from a different model family
    "min_design_to_target_pae",
    "design_to_target_iptm",
    "design_ptm",
    # secondary structure
    "loop", "helix", "sheet",
]

SCREEN_COLS = {
    "screen_mn": "esmfold2_ipsae_min",
    "screen_d2t": "esmfold2_design_to_target_ipsae",
    "screen_t2d": "esmfold2_target_to_design_ipsae",
}

OUT_COLS = (
    ["track", "design_id", "arm", "chunk", "id", "length"]
    + ["dmin_mean", "dmax_mean", "gap", "ipsae_b2t", "ipsae_t2b",
       "iptm", "ptm", "plddt_binder", "n_seeds", "config", "official_source"]
    + ["cif_dmin", "robust_dmin"]
    + list(SCREEN_COLS)
    + METRIC_COLS
    + ["n_cys", "sequence"]
)


def fnum(row, col):
    try:
        return float(row[col])
    except (KeyError, TypeError, ValueError):
        return None


def rnd(v, n=4):
    return "" if v is None else round(v, n)


def read_scores(patterns, label):
    """{(track, design_id): aggregated official score}, averaged over seeds.

    A shard still being written is fine: cmd_score opens --out in append mode and flushes
    per row, so every complete line is a complete record. Only a torn final line can be
    malformed, and csv skips it. That is what makes this safe to run mid-flight.
    """
    seeds = defaultdict(list)
    src = {}
    nfile = 0
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            nfile += 1
            # the directory name is the provenance we care about: rescore_v2 / _expand / _missing
            where = os.path.basename(os.path.dirname(os.path.abspath(path)))
            try:
                fh = open(path, newline="")
            except OSError as e:
                print(f"[warn] cannot read {path}: {e}", file=sys.stderr)
                continue
            with fh:
                for r in csv.DictReader(fh):
                    b2t, t2b = fnum(r, "ipsae_b2t"), fnum(r, "ipsae_t2b")
                    if b2t is None or t2b is None:
                        continue
                    try:
                        key = (int(r["track"]), r["design_id"])
                    except (KeyError, ValueError):
                        continue
                    seeds[key].append((min(b2t, t2b), max(b2t, t2b), r))
                    src[key] = where
    print(f"=== {label}: {nfile} file(s), {len(seeds)} design(s)")
    return seeds, src


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", default=[
        os.path.expanduser("~/rescore_v2/scores_shard*.csv"),
        os.path.expanduser("~/rescore_expand/scores_shard*.csv"),
        os.path.expanduser("~/rescore_missing/scores_shard*.csv")],
        help="rules-5(2) score CSVs (219-aa construct, msa1)")
    ap.add_argument("--cif-scores", dest="cif_scores", nargs="*", default=[],
                    help="OPTIONAL 193-aa-construct score CSVs, for the robustness column")
    ap.add_argument("--metrics-root", dest="metrics_root", default=None,
                    help="tree holding <arm>/<chunk>/final_ranked_designs/all_designs_metrics.csv "
                         "(default: first of $SCRATCH/boltzgen/out/t7prod, "
                         "/fastscratch/$USER/boltzgen/out/t7prod, ./out/t7prod, ../out/t7prod "
                         "that actually contains chunk files)")
    ap.add_argument("--track", type=int, default=7)
    ap.add_argument("--out", default="master_t7.csv")
    ap.add_argument("--preview", type=int, default=0,
                    help="print the top N by dmin_mean after the RMSD gate")
    ap.add_argument("--rmsd-gate", dest="rmsd_gate", type=float, default=2.5,
                    help="preview only: max bb_target_aligned_rmsd_design (0 disables)")
    a = ap.parse_args()

    # ---------------------------------------------------------------- BoltzGen metrics
    # DO NOT RELY ON $SCRATCH. It is set inside the sbatch scripts but is a shell variable,
    # not an exported one, in the login shell - so `--root $SCRATCH/...` on a command line
    # works (the shell expands it) while os.path.expandvars() inside Python does not.
    def _chunks(root):
        return sorted(glob.glob(os.path.join(
            root, "*", "c*", "final_ranked_designs", "all_designs_metrics.csv")))

    rows = {}
    if a.metrics_root:
        candidates = [a.metrics_root]
    else:
        user = os.environ.get("USER") or os.environ.get("USERNAME") or ""
        candidates = [c for c in (
            os.path.expandvars("$SCRATCH/boltzgen/out/t7prod"),
            f"/fastscratch/{user}/boltzgen/out/t7prod" if user else "",
            os.path.join("out", "t7prod"),
            os.path.join("..", "out", "t7prod"),
            os.path.join("..", "..", "out", "t7prod"),
        ) if c and "$" not in c]

    files, chosen = [], None
    for root in candidates:
        files = _chunks(root)
        if files:
            chosen = root
            break
    if not files:
        sys.exit("no all_designs_metrics.csv found. Looked under:\n  "
                 + "\n  ".join(candidates)
                 + "\nPass the tree explicitly, e.g.\n"
                   "  --metrics-root /fastscratch/$USER/boltzgen/out/t7prod")
    a.metrics_root = chosen
    print(f"=== metrics root {chosen}")
    for p in files:
        parts = os.path.abspath(p).replace("\\", "/").split("/")
        arm, chunk = parts[-4], parts[-3]
        with open(p, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                did = f"{arm}:{chunk}:{(r.get('id') or '').strip()}"
                seq = (r.get("designed_chain_sequence") or "").strip()
                rec = {"track": a.track, "design_id": did, "arm": arm, "chunk": chunk,
                       "id": (r.get("id") or "").strip(), "sequence": seq,
                       "length": len(seq), "n_cys": seq.count("C")}
                for out_name, src_name in SCREEN_COLS.items():
                    rec[out_name] = rnd(fnum(r, src_name), 5)
                for c in METRIC_COLS:
                    v = fnum(r, c)
                    rec[c] = "" if v is None else round(v, 4)
                rows[did] = rec
    print(f"=== metrics: {len(files)} chunk file(s), {len(rows)} design(s)")

    # ---------------------------------------------------------------- official 5(2) scores
    official, src = read_scores(a.scores, "official (219 aa, msa1)")
    cif, _ = read_scores(a.cif_scores, "cif construct (193 aa)") if a.cif_scores else ({}, {})

    configs = set()
    scored = unmatched = 0
    for (track, did), vals in official.items():
        if track != a.track:
            continue
        rec = rows.get(did)
        if rec is None:
            unmatched += 1
            continue
        dmin = [v[0] for v in vals]
        dmax = [v[1] for v in vals]
        r0 = vals[0][2]
        configs.add(r0.get("config", ""))
        rec.update({
            "dmin_mean": round(st.mean(dmin), 4), "dmax_mean": round(st.mean(dmax), 4),
            "gap": round(st.mean(dmax) - st.mean(dmin), 4),
            "ipsae_b2t": r0.get("ipsae_b2t", ""), "ipsae_t2b": r0.get("ipsae_t2b", ""),
            "iptm": r0.get("iptm", ""), "ptm": r0.get("ptm", ""),
            "plddt_binder": r0.get("plddt_binder", ""), "n_seeds": len(vals),
            "config": r0.get("config", ""), "official_source": src[(track, did)],
        })
        scored += 1

    for (track, did), vals in cif.items():
        rec = rows.get(did)
        if rec is None or track != a.track:
            continue
        rec["cif_dmin"] = round(st.mean([v[0] for v in vals]), 4)

    # robust_dmin is min(official, cif) and exists ONLY where both do. A one-sided score is
    # not evidence that a design survives a change of construct.
    for rec in rows.values():
        o, c = rec.get("dmin_mean", ""), rec.get("cif_dmin", "")
        rec["robust_dmin"] = round(min(float(o), float(c)), 4) if o != "" and c != "" else ""

    # ---------------------------------------------------------------- guard rails
    configs.discard("")
    if len(configs) > 1:
        sys.exit("STOP: the official scores mix configurations:\n  "
                 + "\n  ".join(sorted(configs))
                 + "\nconfig_tag() does not record the target construct, so two configs here\n"
                   "means rows scored against different targets are about to be ranked together.\n"
                   "That is exactly what job 13516549 did. Separate the inputs and re-run.")
    if configs:
        print(f"=== config (uniform): {configs.pop()}")
    if unmatched:
        print(f"[warn] {unmatched} scored design(s) had no BoltzGen metrics row and were dropped")

    # ---------------------------------------------------------------- write
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=OUT_COLS, extrasaction="ignore",
                           lineterminator="\n")
        w.writeheader()
        for rec in sorted(rows.values(),
                          key=lambda r: -(float(r["dmin_mean"]) if r.get("dmin_mean", "") != ""
                                          else -1.0)):
            w.writerow({c: rec.get(c, "") for c in OUT_COLS})

    # ---------------------------------------------------------------- coverage
    total = len(rows)
    print(f"\nwrote {a.out}: {total} design(s), {len(OUT_COLS)} columns")
    print(f"  official 5(2) score : {scored:5d} / {total}   ({100.0 * scored / total:.1f}%)")
    missing = total - scored
    if missing:
        by_arm = defaultdict(int)
        for rec in rows.values():
            if rec.get("dmin_mean", "") == "":
                by_arm[rec["arm"]] += 1
        print(f"  STILL UNSCORED      : {missing:5d}   "
              + ", ".join(f"{k.replace('t7_il7r_', '')} {v}" for k, v in sorted(by_arm.items())))
        print("  (blank, not zero - re-run this script when those shards land)")
    for col in ("bb_target_aligned_rmsd_design", "delta_sasa_refolded", "plip_hbonds_refolded",
                "cif_dmin"):
        n = sum(1 for r in rows.values() if r.get(col, "") != "")
        print(f"  {col:34s}: {n:5d} / {total}")
    zeros = sum(1 for r in rows.values()
                if r.get("dmin_mean", "") != "" and float(r["dmin_mean"]) == 0.0)
    print(f"  scored designs at exactly dmin 0.0  : {zeros}  (real scores, not missing data)")

    # ---------------------------------------------------------------- preview
    if a.preview:
        sel = [r for r in rows.values() if r.get("dmin_mean", "") != ""]
        gated = sel
        if a.rmsd_gate > 0:
            gated = [r for r in sel if r.get("bb_target_aligned_rmsd_design", "") != ""
                     and float(r["bb_target_aligned_rmsd_design"]) < a.rmsd_gate]
            print(f"\nRMSD gate bb_target_aligned_rmsd_design < {a.rmsd_gate}: "
                  f"{len(gated)} of {len(sel)} scored designs pass")
        gated.sort(key=lambda r: -float(r["dmin_mean"]))
        print(f"\ntop {min(a.preview, len(gated))} by dmin_mean "
              f"(PRELIMINARY - {missing} design(s) unscored)")
        print(f"{'#':>3} {'design_id':44} {'dmin':>7} {'dmax':>7} {'gap':>7} "
              f"{'taRMSD':>7} {'hb':>4} {'dSASA':>7} {'len':>4}")
        for i, r in enumerate(gated[:a.preview], 1):
            print(f"{i:>3} {r['design_id']:44} {r['dmin_mean']:>7} {r['dmax_mean']:>7} "
                  f"{r['gap']:>7} {str(r['bb_target_aligned_rmsd_design']):>7} "
                  f"{str(r['plip_hbonds_refolded']):>4} "
                  f"{str(r['delta_sasa_refolded']):>7} {r['length']:>4}")
        arms = defaultdict(int)
        for r in gated[:a.preview]:
            arms[r["arm"].replace("t7_il7r_", "")] += 1
        print("  arm spread: " + ", ".join(f"{k} {v}" for k, v in sorted(arms.items())))


if __name__ == "__main__":
    main()
