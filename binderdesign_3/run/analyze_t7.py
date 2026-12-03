#!/usr/bin/env python3
"""
analyze_t7.py - pool a production run and answer the questions that decide the submission.

Works on any track's output tree, not just t7: pass --root out/t6prod. The only track-dependent
reading is binder length. For a minibinder run (protein-anything, t5/t7) the whole chain is
designed, so `designed_chain_sequence` IS the binder. For a nanobody run (nanobody-anything,
t1/t2/t3/t4/t6) the chain is a fixed ~127 aa VHH framework and only the CDR residues are
designed, so `designed_sequence` is the number that varies and the length plot switches to it
automatically when the chain length is constant.

Reads two things per chunk:
  <root>/<arm>/<chunk>/final_ranked_designs/all_designs_metrics.csv
  <root>/<arm>/<chunk>/intermediate_designs_inverse_folded/esmfold2_scores/<id>.json

The JSON is the interesting one. BoltzGen folds `diffusion_samples` (5) ESMFold2 samples per
design, keeps the best by esmfold2_ipsae_min ("sample_selection":
"maximum_esmfold2_ipsae_min"), and reports that maximum in the CSV. The competition scores ONE
sample. The JSON keeps all five, so the inflation is measurable rather than guessed - that is
what --samples reports.

BOTH DIRECTION CONVENTIONS ARE REPORTED, BECAUSE THE RULES DO NOT PICK ONE
ipSAE is directional. Rules 5(2) says only "structures are predicted with ESMFold2 and scored
with ipSAE, using 1 seed, 1 sample, and no template" - nothing about direction, d0 variant or
PAE cutoff. BoltzGen reports and ranks on esmfold2_ipsae_min = min(d2t, t2d); Dunbrack's
ipsae.py is reported to use the max. So every table here carries:
    mx   = max(d2t, t2d)
    mnd  = min(d2t, t2d)        (recomputed, asserted equal to esmfold2_ipsae_min)
    asym = mx - mnd             what the unspecified convention is worth, per design
Since mx >= mnd by construction, ranking by mnd is already the conservative choice - there is
no separate "robust" ranking to compute, and a design clearing a threshold on mnd clears it
under either reading. The median asymmetry is small but selection happens in the tail, where
it is not: on the t7 run the top-20 lists under the two conventions share only half their
members. Prefer the mnd ranking unless the organizers confirm otherwise.

WHY THE PLOTS ARE SURVIVAL CURVES, NOT CDFs
A plain ECDF of this data spends ~95% of its vertical range below 0.02: about 40% of designs
score exactly 0 and most of the rest cluster near 0.012. The curve jumps to ~0.85 immediately
and is flat thereafter, so the region you actually select from - above 0.5 - is a few pixels.
The survival function P(score >= x) on a log y-axis puts each decade of rarity in equal
vertical space, so "how many designs clear 0.6, and from which arm" is read directly off it.

usage:
  python run/analyze_t7.py --root out/t7prod --out run/t7
  python run/analyze_t7.py --root out/t7prod --samples        # the best-of-5 question
  python run/analyze_t7.py --root out/t7prod --top 20 --pymol run/t7_top.pml
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

CSV_GLOB = "*/c*/final_ranked_designs/all_designs_metrics.csv"
THRESHOLDS = (0.3, 0.5, 0.6, 0.7, 0.8)


def fnum(row, col):
    try:
        return float(row[col])
    except (KeyError, TypeError, ValueError):
        return None


AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
       "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
       "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def load_orphans(root, have):
    """Recover designs that were scored but never reached a metrics CSV.

    A chunk that dies in analysis or filtering (steps 5-6) has already paid for ESMFold2
    (step 4), so its scores exist in esmfold2_scores/ with no row in all_designs_metrics.csv.
    On the t7 run that was 300 designs across t7_il7r_free c25-c27, and one of them scored
    0.900/0.856 - a top-5 design that a CSV-only load silently drops.

    Scores come from <id>.json and the binder sequence is rebuilt from the design chain's
    residue_names in <id>.input.json. filter_rmsd does not exist for these (it is produced by
    the analysis step that failed), so the geometry columns stay None.
    """
    rows = []
    for d in sorted(glob.glob(os.path.join(
            root, "*/c*/intermediate_designs_inverse_folded/esmfold2_scores"))):
        chunk_dir = Path(d).parent.parent
        rel = chunk_dir.resolve().relative_to(Path(root).resolve()).parts
        arm, chunk = rel[0], rel[1]
        if (arm, chunk) in have:
            continue
        for p in sorted(Path(d).glob("binder_*.json")):
            if p.name.endswith(".input.json"):
                continue
            try:
                m = json.loads(p.read_text()).get("metrics", {})
            except (json.JSONDecodeError, OSError):
                continue
            d2t = m.get("esmfold2_design_to_target_ipsae")
            t2d = m.get("esmfold2_target_to_design_ipsae")
            if d2t is None and t2d is None:
                continue
            seq = ""
            try:
                inp = json.loads(p.with_suffix(".input.json").read_text())
                des = set(inp.get("design_chains") or [])
                seq = "".join(AA3.get(n, "X") for c in inp.get("chains", [])
                              if c.get("id") in des for n in c.get("residue_names", []))
            except (json.JSONDecodeError, OSError):
                pass
            rows.append(dict(
                arm=arm, chunk=chunk, id=p.stem,
                design_id=f"{arm}:{chunk}:{p.stem}",
                d2t=d2t, t2d=t2d, mn=m.get("esmfold2_ipsae_min"),
                rmsd=None, sel=None,
                seq=seq, length=len(seq), dseq=seq, dlen=len(seq),
                orphan=1, chunk_dir=str(chunk_dir)))
    return rows


def load(root):
    """One record per design, with the arm and chunk recovered from the path."""
    rows = []
    for p in sorted(glob.glob(os.path.join(root, CSV_GLOB))):
        rel = Path(p).resolve().relative_to(Path(root).resolve()).parts
        arm, chunk = rel[0], rel[1]
        for r in csv.DictReader(open(p, newline="", encoding="utf-8-sig")):
            seq = (r.get("designed_chain_sequence") or "").strip()
            # designed_sequence is the DESIGNED part only. On a nanobody run that is the grafted
            # CDR residues (~26) against a constant 127 aa chain; on a minibinder run it is the
            # whole chain. Keeping both is what lets one script read either track.
            dseq = (r.get("designed_sequence") or "").strip()
            rows.append(dict(
                arm=arm, chunk=chunk, id=(r.get("id") or "").strip(),
                design_id=f"{arm}:{chunk}:{r.get('id','').strip()}",
                # mx = max(d2t, t2d), mn = BoltzGen's *_ipsae_min. The rules do not say which
                # the organizers use (5(2) names only "ipSAE, 1 seed, 1 sample, no template"),
                # so both are carried and convention_report() prints the disagreement.
                d2t=fnum(r, "esmfold2_design_to_target_ipsae"),
                t2d=fnum(r, "esmfold2_target_to_design_ipsae"),
                mn=fnum(r, "esmfold2_ipsae_min"),
                rmsd=fnum(r, "filter_rmsd"),
                sel=fnum(r, "esmfold2_selected_sample"),
                seq=seq, length=len(seq), dseq=dseq, dlen=len(dseq),
                orphan=0, chunk_dir=str(Path(p).parent.parent)))
    orphans = load_orphans(root, {(r["arm"], r["chunk"]) for r in rows})
    if orphans:
        ch = len({(r["arm"], r["chunk"]) for r in orphans})
        print(f"[note] recovered {len(orphans)} designs from {ch} chunk(s) that were scored but "
              f"never produced a metrics CSV (no filter_rmsd for these)")
        rows += orphans
    for r in rows:
        vals = [v for v in (r["d2t"], r["t2d"]) if v is not None]
        r["mx"] = max(vals) if vals else None
        # mnd is min(d2t, t2d) recomputed here rather than trusting the *_ipsae_min column.
        # They agreed on 2768/2768 pilot rows, but the whole point of this script is that the
        # convention matters, so the identity is asserted below rather than assumed.
        r["mnd"] = min(vals) if vals else None
    bad = [r for r in rows if r["mnd"] is not None and r["mn"] is not None
           and abs(r["mnd"] - r["mn"]) > 1e-9]
    if bad:
        print(f"[warn] esmfold2_ipsae_min != min(d2t,t2d) for {len(bad)} of {len(rows)} designs "
              f"- e.g. {bad[0]['design_id']}: col={bad[0]['mn']} computed={bad[0]['mnd']}\n")
    return rows


def survival(values, grid):
    n = len(values)
    return [sum(1 for v in values if v >= g) / n for g in grid] if n else []


def per_arm_table(rows):
    """Counts at each threshold under BOTH direction conventions, as max/min pairs.

    Which of the two the organizers use is not stated in the rules (5(2) names only "ipSAE,
    1 seed, 1 sample, no template"), so neither column is "the" answer.

    Note max >= min always, so {min >= t} is a SUBSET of {max >= t}: the min count already IS
    the number of designs that clear t under either convention. There is no third
    "convention-robust" count to report, and ranking by the min is itself the conservative
    choice - min(mx, mnd) == mnd identically.
    """
    print("counts as  max / min    (max = max(d2t,t2d), min = min(d2t,t2d) = the robust count)")
    print(f"{'arm':22s}{'n':>6s}" + "".join(f"{'>=' + str(t):>13s}" for t in THRESHOLDS)
          + f"{'best max':>10s}{'best min':>10s}{'rmsd<2.5':>10s}")
    print("-" * (22 + 6 + 13 * len(THRESHOLDS) + 30))
    for arm in sorted({r["arm"] for r in rows}) + ["TOTAL"]:
        g = rows if arm == "TOTAL" else [r for r in rows if r["arm"] == arm]
        hi = [r["mx"] for r in g if r["mx"] is not None]
        lo = [r["mnd"] for r in g if r["mnd"] is not None]
        if not hi:
            continue
        rm = [r for r in g if r["rmsd"] is not None]
        ok = sum(1 for r in rm if r["rmsd"] < 2.5) / len(rm) if rm else float("nan")
        cells = ""
        for t in THRESHOLDS:
            a = sum(1 for r in g if (r["mx"] or 0) >= t)
            b = sum(1 for r in g if (r["mnd"] or 0) >= t)
            cells += f"{a:>6d}/{b:<6d}"
        print(f"{arm:22s}{len(g):6d}{cells}{max(hi):10.3f}{max(lo):10.3f}{ok:9.0%}")
    print()


def sample_report(root, rows, limit=None):
    """max-of-5 vs mean-of-5: how much BoltzGen's selection inflates the competition's number."""
    recs = []
    pool = [r for r in rows if r["mx"] is not None and r["mx"] >= 0.05]
    if limit:
        pool = sorted(pool, key=lambda r: -r["mx"])[:limit]
    for r in pool:
        j = Path(r["chunk_dir"]) / "intermediate_designs_inverse_folded" / \
            "esmfold2_scores" / f"{r['id']}.json"
        if not j.exists():
            continue
        try:
            d = json.loads(j.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        s = [x.get("esmfold2_ipsae_min") for x in d.get("samples", [])]
        s = [x for x in s if isinstance(x, (int, float))]
        if len(s) < 2:
            continue
        recs.append(dict(design_id=r["design_id"], arm=r["arm"], n=len(s),
                         mx=max(s), mean=st.mean(s), mn=min(s),
                         sd=st.pstdev(s), spread=max(s) - min(s),
                         inflation=max(s) - st.mean(s)))
    if not recs:
        # A 1-sample run (--config esmfold2_scoring diffusion_samples=1) has nothing to compare:
        # every JSON holds a single sample, so there is no best-of-N bias to measure. That is
        # the intended state for a rules-faithful run, not a missing-file problem.
        n_one = 0
        for r in pool[:50]:
            j = Path(r["chunk_dir"]) / "intermediate_designs_inverse_folded" / \
                "esmfold2_scores" / f"{r['id']}.json"
            if j.exists():
                try:
                    if len(json.loads(j.read_text()).get("samples", [])) == 1:
                        n_one += 1
                except (json.JSONDecodeError, OSError):
                    pass
        if n_one:
            print(f"PER-SAMPLE SPREAD: not applicable - this run scored 1 sample per design "
                  f"({n_one} JSONs checked).\n  Nothing to correct for: the CSV score already "
                  f"IS a single draw, as rules 5(2) specifies.\n")
        else:
            print(f"no per-sample JSON with >=2 samples found under {root} "
                  f"({len(pool)} designs checked) - verify the esmfold2_scores paths\n")
        return recs
    infl = sorted(r["inflation"] for r in recs)
    spr = sorted(r["spread"] for r in recs)
    print(f"PER-SAMPLE SPREAD  ({len(recs)} designs scoring >= 0.05, {recs[0]['n']} samples each)")
    print("  BoltzGen reports max-of-5; the competition takes 1 sample. The gap is the bias.")
    for lab, arr in (("max - mean", infl), ("max - min ", spr)):
        print(f"    {lab}: median {arr[len(arr)//2]:.4f}  p90 {arr[int(len(arr)*.9)]:.4f}  "
              f"max {arr[-1]:.4f}")
    big = [r for r in recs if r["inflation"] > 0.05]
    print(f"  designs where max-of-5 exceeds the mean by >0.05: {len(big)} of {len(recs)} "
          f"({len(big)/len(recs):.0%})")
    print()
    return recs


def convention_report(rows):
    """min(d2t,t2d) vs max(d2t,t2d) - BoltzGen ranks on the min, the competition on the max."""
    both = [r for r in rows if r["mx"] is not None and r["mnd"] is not None]
    if not both:
        return
    diff = sorted(r["mx"] - r["mnd"] for r in both)
    n = len(diff)
    print(f"DIRECTION CONVENTION  ({n} designs with both directions)")
    print("  Rules 5(2) names only 'ipSAE, 1 seed, 1 sample, no template' - it does NOT say")
    print("  which direction is scored. BoltzGen ranks on the min; Dunbrack's ipsae.py is")
    print("  reported to use the max. Treat neither as settled.")
    print(f"  max - min: median {diff[n//2]:.4f}  p90 {diff[int(n*.9)]:.4f}  max {diff[-1]:.4f}")
    asym = sum(1 for r in both if r["mx"] - r["mnd"] > 0.05)
    print(f"  designs where the two differ by >0.05: {asym} ({asym/n:.0%})")
    print(f"\n  {'k':>6s}{'top-k by max':>14s}{'top-k by min':>14s}{'shared':>8s}")
    for k in (20, 50, 100, 200):
        if k > n:
            break
        sa = sorted(both, key=lambda r: -r["mx"])[:k]
        sb = sorted(both, key=lambda r: -r["mnd"])[:k]
        shared = {r["design_id"] for r in sa} & {r["design_id"] for r in sb}
        print(f"  {k:>6d}{sa[-1]['mx']:>14.3f}{sb[-1]['mnd']:>14.3f}"
              f"{len(shared):>6d}/{k}")
    print("  (the two right columns are the cut-off score at that rank under each convention)")
    print()


def plots(rows, recs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = sorted({r["arm"] for r in rows})
    cmap = plt.get_cmap("tab10")
    col = {a: cmap(i) for i, a in enumerate(arms)}
    fig, ax = plt.subplots(2, 3, figsize=(19, 10))

    # 1. survival per arm, log y, BOTH conventions - the allocation plot
    grid = [i / 200 for i in range(201)]
    for arm in arms:
        g = [r for r in rows if r["arm"] == arm]
        hi = [r["mx"] for r in g if r["mx"] is not None]
        lo = [r["mnd"] for r in g if r["mnd"] is not None]
        ax[0][0].step(grid, survival(hi, grid), where="post", c=col[arm], lw=1.8,
                      label=f"{arm} (n={len(hi)})")
        ax[0][0].step(grid, survival(lo, grid), where="post", c=col[arm], lw=1.1, ls="--")
    ax[0][0].set_yscale("log")
    ax[0][0].set_ylim(1e-4, 1.5)
    ax[0][0].set_xlabel("ESMFold2 ipSAE")
    ax[0][0].set_ylabel("fraction of designs >= x")
    ax[0][0].set_title("Survival by arm (log y)\nsolid = max(d2t,t2d)   dashed = min(d2t,t2d)")
    ax[0][0].axvline(0.5, ls=":", c="k", lw=1)
    ax[0][0].legend(fontsize=7)
    ax[0][0].grid(alpha=.3)

    # 2. the asymmetry itself: d2t vs t2d. Points off the diagonal are designs whose score
    #    depends on a convention the rules do not specify.
    pts = [r for r in rows if r["d2t"] is not None and r["t2d"] is not None]
    far = [r for r in pts if r["mx"] - r["mnd"] > 0.05]
    ax[0][1].scatter([r["d2t"] for r in pts], [r["t2d"] for r in pts], s=5, alpha=.25,
                     c="grey", label=f"agree within 0.05 (n={len(pts)-len(far)})")
    ax[0][1].scatter([r["d2t"] for r in far], [r["t2d"] for r in far], s=9, alpha=.6,
                     c="crimson", label=f"differ by >0.05 (n={len(far)})")
    ax[0][1].plot([0, 1], [0, 1], ls="--", c="k", lw=1)
    for t in (0.5, 0.7):
        ax[0][1].axvline(t, ls=":", c="k", lw=.8)
        ax[0][1].axhline(t, ls=":", c="k", lw=.8)
    ax[0][1].set_xlabel("esmfold2_design_to_target_ipsae")
    ax[0][1].set_ylabel("esmfold2_target_to_design_ipsae")
    ax[0][1].set_title("Direction asymmetry\n(off-diagonal = score depends on the convention)")
    ax[0][1].legend(fontsize=7, loc="lower right")
    ax[0][1].grid(alpha=.3)

    # 3. best-of-5 inflation
    if recs:
        ax[0][2].scatter([r["mean"] for r in recs], [r["mx"] for r in recs], s=8, alpha=.5)
        lim = max(r["mx"] for r in recs) * 1.05
        ax[0][2].plot([0, lim], [0, lim], ls="--", c="k", lw=1, label="no inflation")
        ax[0][2].set_xlabel("mean of 5 ESMFold2 samples  (~ a single draw)")
        ax[0][2].set_ylabel("max of 5  (what the CSV reports)")
        ax[0][2].set_title("Best-of-5 inflation vs the rules' 1 sample\n"
                           "(on esmfold2_ipsae_min, the only per-sample field)")
        ax[0][2].legend(fontsize=8)
        ax[0][2].grid(alpha=.3)
    else:
        ax[0][2].text(.5, .5, "run with --samples\nfor the per-sample spread",
                      ha="center", va="center", transform=ax[0][2].transAxes, fontsize=10)
        ax[0][2].set_axis_off()

    # 3. does the competition metric agree with the structural check?
    pts = [r for r in rows if r["mx"] is not None and r["rmsd"] is not None]
    sc = ax[1][0].scatter([r["rmsd"] for r in pts], [r["mx"] for r in pts],
                          s=6, alpha=.35, c=[r["length"] for r in pts], cmap="viridis")
    ax[1][0].axvline(2.5, ls=":", c="r", lw=1, label="filter_rmsd 2.5 A")
    ax[1][0].axhline(0.5, ls=":", c="k", lw=1)
    ax[1][0].set_xscale("log")
    ax[1][0].set_xlabel("filter_rmsd (A, log) - refold vs designed pose")
    ax[1][0].set_ylabel("ESMFold2 ipSAE")
    ax[1][0].set_title("ipSAE vs structural sanity (colour = binder length)")
    plt.colorbar(sc, ax=ax[1][0], label="length (aa)")
    ax[1][0].legend(fontsize=8)
    ax[1][0].grid(alpha=.3)

    # 5. per-chunk: binder length is drawn per invocation, so chunks are a length experiment.
    #    On a nanobody run the CHAIN length is a constant framework, so fall back to the
    #    designed (CDR) length, which is the part that actually varies.
    lkey = "length" if len({r["length"] for r in rows}) > 1 else "dlen"
    lname = ("binder chain length" if lkey == "length" else "designed (CDR) residues")
    by = defaultdict(list)
    for r in rows:
        if r["mx"] is not None:
            by[(r["arm"], r["chunk"], r[lkey])].append((r["mx"], r["mnd"]))
    for arm in arms:
        ks = [k for k in by if k[0] == arm]
        ax[1][1].scatter([k[2] for k in ks],
                         [sum(1 for a, _ in by[k] if a >= 0.5) / len(by[k]) for k in ks],
                         c=[col[arm]], s=30, alpha=.8, label=arm)
    ax[1][1].set_xlabel(f"{lname} of that chunk (aa)")
    ax[1][1].set_ylabel("fraction of the chunk with max(d2t,t2d) >= 0.5")
    ax[1][1].set_title("Hit rate per chunk vs binder length\n(length is drawn once per chunk)")
    ax[1][1].legend(fontsize=7)
    ax[1][1].grid(alpha=.3)

    # 6. how much the unresolved convention changes the actual selection
    both = [r for r in rows if r["mx"] is not None and r["mnd"] is not None]
    ks = [k for k in (10, 20, 30, 50, 75, 100, 150, 200, 300, 500) if k <= len(both)]
    sa = sorted(both, key=lambda r: -r["mx"])
    sb = sorted(both, key=lambda r: -r["mnd"])
    frac = [len({r["design_id"] for r in sa[:k]} & {r["design_id"] for r in sb[:k]}) / k
            for k in ks]
    ax[1][2].plot(ks, frac, "o-", c="crimson")
    ax[1][2].axhline(1.0, ls="--", c="k", lw=1, label="conventions agree completely")
    ax[1][2].axvline(20, ls=":", c="b", lw=1.2, label="20 = the submission quota")
    ax[1][2].set_xscale("log")
    ax[1][2].set_ylim(0, 1.05)
    ax[1][2].set_xlabel("top-k by score")
    ax[1][2].set_ylabel("fraction of the top-k shared by both conventions")
    ax[1][2].set_title("Does the direction convention change the submission?\n"
                       "(rules 5(2) does not say which is used)")
    ax[1][2].legend(fontsize=7, loc="lower right")
    ax[1][2].grid(alpha=.3)

    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}_overview.png", dpi=140)
    print(f"plots -> {out}_overview.png")


def write_pymol(rows, n, path, root):
    """A .pml that loads the top n refolded complexes, coloured by chain, labelled with ipSAE.

    NOTE the structures are NOT the ESMFold2 prediction whose score you are reading. BoltzGen's
    esmfold2_scoring step writes scores only - there is no .cif beside the JSON. What you can
    load is Boltz-2's refold of the complex, in
      <chunk>/intermediate_designs_inverse_folded/refold_cif/<id>.cif
    so the picture is Boltz-2's pose annotated with ESMFold2's number. Say so in any figure.
    """
    # ranked by the convention-robust score, so the picture does not depend on a reading of
    # rules 5(2) that has not been confirmed
    top = sorted([r for r in rows if r["mnd"] is not None], key=lambda r: -r["mnd"])[:n]
    lines = ["# generated by run/analyze_t7.py",
             "# ranked by min(d2t,t2d): the conservative convention, since rules 5(2) does",
             "# not state which direction is scored. Labels show both numbers.",
             "bg_color white", "set ray_opaque_background, 0"]
    for i, r in enumerate(top, 1):
        cif = Path(r["chunk_dir"]) / "intermediate_designs_inverse_folded" / "refold_cif" / \
            f"{r['id']}.cif"
        obj = f"top{i:02d}_{r['arm'].split('_', 2)[-1]}_{r['id']}"
        lines += [
            f"# {r['design_id']}  max={r['mx']:.3f}  min={r['mnd']:.3f}"
            f"  d2t={r['d2t']}  t2d={r['t2d']}  rmsd={r['rmsd']}  len={r['length']}",
            f"load {cif.as_posix()}, {obj}",
            f"hide everything, {obj}",
            f"show cartoon, {obj}",
            f"color grey80, {obj} and chain A",
            f"color marine, {obj} and chain B",
            f'label {obj} and chain B and name CA and rank 1, "max {r["mx"]:.2f} / '
            f'min {r["mnd"]:.2f}"',
        ]
    lines += [
        "hide everything",
        f"show cartoon, top01_*",
        "orient",
        "# align the rest onto the first by the TARGET chain, so binders are compared in place:",
        "python",
        "from pymol import cmd",
        "objs = sorted(cmd.get_names('objects'))",
        "ref = objs[0]",
        "for o in objs[1:]:",
        "    cmd.align(f'{o} and chain A and name CA', f'{ref} and chain A and name CA')",
        "python end",
        "set cartoon_transparency, 0.6, *_ and chain A",
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")
    print(f"pymol script -> {path}  ({len(top)} designs)")
    missing = [r for r in top if not (Path(r["chunk_dir"]) /
               "intermediate_designs_inverse_folded" / "refold_cif" / f"{r['id']}.cif").exists()]
    if missing:
        print(f"  [warn] {len(missing)} of {len(top)} .cif files are not present locally.")
        print("  Copy them from Beocat - only these paths are needed, not the whole tree:")
        for r in missing[:5]:
            rel = Path(r['chunk_dir']).resolve().relative_to(Path(root).resolve()).as_posix()
            print(f"    {rel}/intermediate_designs_inverse_folded/refold_cif/{r['id']}.cif")
        if len(missing) > 5:
            print(f"    ... and {len(missing)-5} more (see {path})")
    return top


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="out/t7prod")
    ap.add_argument("--out", default="run/t7")
    ap.add_argument("--samples", action="store_true",
                    help="read every esmfold2_scores JSON for the per-sample spread (slower)")
    ap.add_argument("--sample-limit", type=int, default=400,
                    help="cap how many JSONs --samples reads, highest-scoring first; 0 = all")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--pymol", help="write a .pml loading the top designs")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()

    rows = load(a.root)
    if not rows:
        raise SystemExit(f"no all_designs_metrics.csv under {a.root}/{CSV_GLOB}")
    nchunk = len({(r["arm"], r["chunk"]) for r in rows})
    print(f"{len(rows)} designs from {nchunk} chunks under {a.root}\n")
    per_arm_table(rows)
    convention_report(rows)

    recs = []
    if a.samples:
        recs = sample_report(a.root, rows, a.sample_limit or None)

    full = f"{a.out}_designs.csv"
    Path(full).parent.mkdir(parents=True, exist_ok=True)
    with open(full, "w", newline="", encoding="utf-8") as f:
        cols = ["design_id", "arm", "chunk", "id", "mx", "mnd", "mn", "d2t", "t2d",
                "asym", "rmsd", "length", "dlen", "sel", "orphan", "seq", "dseq"]
        for r in rows:
            # asym = how much the unspecified direction convention is worth for this design.
            # No "robust" column: min(mx, mnd) == mnd identically, so mnd already is it.
            r["asym"] = (round(r["mx"] - r["mnd"], 4)
                         if r["mx"] is not None and r["mnd"] is not None else None)
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: -(r["mx"] or 0)))
    print(f"pooled designs -> {full}")

    scored = [x for x in rows if x["mx"] is not None and x["mnd"] is not None]
    if a.top:
        rank_mn = {r["design_id"]: i for i, r in
                   enumerate(sorted(scored, key=lambda r: -r["mnd"]), 1)}
        rank_mx = {r["design_id"]: i for i, r in
                   enumerate(sorted(scored, key=lambda r: -r["mx"]), 1)}
        notes = {"mx": "optimistic: assumes the organizers score the max direction",
                 "mnd": "BoltzGen's own rank column, and the conservative choice - "
                        "min(max,min) == min, so this IS the convention-robust ranking"}
        for key, lab in (("mx", "max(d2t,t2d)"), ("mnd", "min(d2t,t2d)")):
            print(f"\nTOP {a.top} BY {lab}\n  {notes[key]}")
            print(f"{'design_id':44s}{'max':>7s}{'min':>7s}{'rk_max':>7s}{'rk_min':>7s}"
                  f"{'rmsd':>7s}{'len':>5s}")
            for r in sorted(scored, key=lambda r: -r[key])[:a.top]:
                rm = f"{r['rmsd']:.2f}" if r["rmsd"] is not None else "-"
                flag = "  <- only under this convention" if abs(
                    rank_mx[r["design_id"]] - rank_mn[r["design_id"]]) > a.top else ""
                print(f"{r['design_id'][:44]:44s}{r['mx']:7.3f}{r['mnd']:7.3f}"
                      f"{rank_mx[r['design_id']]:7d}{rank_mn[r['design_id']]:7d}"
                      f"{rm:>7s}{r['length']:5d}{flag}")

    if a.pymol:
        write_pymol(rows, a.top, a.pymol, a.root)
    if not a.no_plots:
        plots(rows, recs, a.out)


if __name__ == "__main__":
    main()
