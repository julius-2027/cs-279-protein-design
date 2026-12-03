#!/usr/bin/env python3
"""
select_final.py - pick the 20 sequences to submit per track.

Selection is ipSAE-first, because that is the organisers' own screening metric (rules 5(2)),
but ipSAE alone leaves a lot of ties and says nothing about whether the molecule survives
being made. So the order is:

  1. HARD GATES, in this order - anything failing is never considered:
       * competition compliance (length window, 20 standard AAs, no tag/linker/protease motif)
       * novelty (novelty_check.py verdict must not be FAIL)
       * exact-duplicate removal within our own submission
  2. RANK by ipSAE.
  3. DIVERSIFY: cap how many of the 20 may come from one arm, and cluster-dedupe by
     sequence identity, so the 20 are not 20 variants of one winner. Only one KD per team
     counts for an award (rules 6), but all 20 are measured, so the 20 are 20 shots, not one.
  4. TIEBREAK among designs within --tie-window of each other on ipSAE, using developability
     proxies and, on track 1, the pH 6.0 requirement.

What the tiebreak is and is not
-------------------------------
Rules section 8 scores five wet-lab developability indicators - AC-SINS dlmax <=9.5 nm,
BVP <=10, Tm >=60 C, Tonset >=55 C, Tagg >=60 C - and needs >=3 of 5 to pass. None of them
is predictable from sequence with real accuracy, and they only gate the award shortlist, not
selection. So this does NOT try to predict them. It uses two things BoltzGen already
computes that are known to track the first two:

  design_largest_hydrophobic_patch_refolded   -> self-interaction (AC-SINS) and
  design_hydrophobicity                          non-specific binding (BVP)

plus net charge from the sequence, since strongly positive binders are the classic
polyspecificity / BVP failure mode. Lower patch, lower hydrophobicity, and a net charge that
is not strongly positive all help. They break ties. They never override ipSAE.

Track 1 and pH 6.0
------------------
Track 1's affinity is measured at pH 6.0 (challenge brief, "Additional requirement"), not
7.4. Histidine pKa is ~6.0, so His is about half protonated in that assay and essentially
neutral in everything BoltzGen or ESMFold2 models - neither has any notion of pH. A design
whose binding depends on His therefore has a charge state in the assay that no part of this
pipeline simulated.

That cuts both ways, so this reports rather than filters: `dcharge_pH6` is how much more
positive the design becomes going from pH 7.4 to 6.0 (~0.5 per His). Whether that helps
depends on the epitope, so the script computes the EGFR epitope's own charge at pH 6.0 from
the arm's selection.csv and scores complementarity: a design that gains positive charge
against a negative epitope is favoured, against a positive epitope it is penalised. This is
a crude electrostatic argument and is weighted as a tiebreak only.

usage:
  python run/select_final.py --metrics-root out/production --arms run/arms.tsv \
      --novelty run/novelty_report.csv --out run/submission
"""
import argparse
import csv
import math
import re
from collections import defaultdict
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
# ipSAE is directional and the rules DO NOT say which direction is scored - 5(2) names only
# "ipSAE, 1 seed, 1 sample, no template". max(d2t, t2d) is an inference from Dunbrack's
# ipsae.py being the reference implementation, not a confirmed rule; see the longer note in
# run/collect_designs.py. BoltzGen's *_ipsae_min is the MINIMUM (2768/2768 pilot rows) and
# rank_esmfold2_ipsae_min sorts on it. The two orderings disagree sharply at the top - 10 of
# 20 shared on the t7 run - so check the final list under both before submitting.
IPSAE_PAIRS = [
    ("esmfold2_design_to_target_ipsae", "esmfold2_target_to_design_ipsae", "esmfold2_max(d2t,t2d)"),
    ("design_to_target_ipsae", "target_to_design_ipsae", "boltz2_max(d2t,t2d)"),
]
IPSAE_COLS = ["esmfold2_design_to_target_ipsae", "esmfold2_ipsae_min",
              "design_to_target_ipsae", "design_ipsae_min"]


def ipsae_value(row):
    """(value, label) under the competition's max-of-both-directions rule."""
    for a, b, label in IPSAE_PAIRS:
        va = fnum(row, a) if a in row else None
        vb = fnum(row, b) if b in row else None
        if va is not None or vb is not None:
            return max(v for v in (va, vb) if v is not None), label
    col = pick(row, IPSAE_COLS)
    return fnum(row, col), (col or "")
SEQ_COLS = ["designed_chain_sequence", "designed_sequence", "sequence"]
PATCH_COLS = ["design_largest_hydrophobic_patch_refolded", "design_largest_hydrophobic_patch"]
PHOB_COLS = ["design_chain_hydrophobicity", "design_hydrophobicity"]

# side-chain pKa, Nozaki-Tanford / Grimsley consensus values
PKA = {"D": 3.9, "E": 4.25, "H": 6.0, "C": 8.3, "Y": 10.1, "K": 10.5, "R": 12.5}
POSITIVE = set("HKR")
NTERM_PKA, CTERM_PKA = 9.69, 2.34


def net_charge(seq, ph):
    """Henderson-Hasselbalch net charge. Crude - it ignores the local environment that
    actually sets a pKa in a folded protein - but the His term is the one that matters here
    and it is the term the models omit entirely."""
    q = 1.0 / (1.0 + 10 ** (ph - NTERM_PKA)) - 1.0 / (1.0 + 10 ** (CTERM_PKA - ph))
    for aa, pka in PKA.items():
        n = seq.count(aa)
        if not n:
            continue
        if aa in POSITIVE:
            q += n / (1.0 + 10 ** (ph - pka))
        else:
            q -= n / (1.0 + 10 ** (pka - ph))
    return q


def metric_files(root, arm):
    """Every all_designs_metrics.csv under <root>/<arm>, searched recursively.

    The filter step writes to <output>/final_ranked_designs, not <output> (filter.py:
    `self.outdir = outdir / "final_ranked_designs"`), and production shards an arm over
    <output>/<chunk>/. An earlier version looked only at <root>/<arm>/all_designs_metrics.csv
    - a path that never exists - and reported every arm as missing.
    """
    return sorted((Path(root) / arm).rglob("all_designs_metrics.csv"))


def pick(row, names):
    for n in names:
        if n in row and row[n] not in ("", None):
            return n
    return None


def fnum(row, col, default=None):
    try:
        return float(row[col])
    except (KeyError, TypeError, ValueError):
        return default


def compliant(seq, kind):
    lo, hi = LENGTH_RANGE[kind]
    if not seq:
        return False, "empty"
    if not lo <= len(seq) <= hi:
        return False, f"length {len(seq)} outside {lo}-{hi}"
    if set(seq) - STANDARD_AA:
        return False, "non-standard aa"
    for name, pat in TAG_MOTIFS.items():
        if re.search(pat, seq):
            return False, f"contains {name}"
    return True, ""


def identity(a, b):
    """Ungapped identity over the shorter sequence, best offset. Cheap, and adequate for
    spotting near-twins inside one arm's output, which all share a scaffold anyway."""
    if len(a) > len(b):
        a, b = b, a
    best = 0
    for off in range(len(b) - len(a) + 1):
        n = sum(1 for i, c in enumerate(a) if c == b[off + i])
        best = max(best, n)
    return best / len(a)


def epitope_charge(arm_dir, ph):
    """Net charge of the arm's hotspot residues at `ph`, from selection.csv."""
    p = Path(arm_dir) / "selection.csv"
    if not p.exists():
        return None
    three2one = {"ASP": "D", "GLU": "E", "HIS": "H", "CYS": "C", "TYR": "Y",
                 "LYS": "K", "ARG": "R"}
    q = 0.0
    for r in csv.DictReader(open(p, newline="", encoding="utf-8-sig")):
        if r.get("is_hotspot") != "1":
            continue
        aa = three2one.get((r.get("resname") or "").upper())
        if not aa:
            continue
        if aa in POSITIVE:
            q += 1.0 / (1.0 + 10 ** (ph - PKA[aa]))
        else:
            q -= 1.0 / (1.0 + 10 ** (PKA[aa] - ph))
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics-root", default="out/production",
                    help="directory of <arm>/[<chunk>/]final_ranked_designs/all_designs_metrics.csv")
    ap.add_argument("--arms", default="run/arms.tsv")
    ap.add_argument("--epitopes", default="epitopes")
    ap.add_argument("--novelty", help="novelty_check.py report CSV; designs whose verdict "
                                      "is FAIL are dropped. Omit at your own risk.")
    ap.add_argument("--n-per-track", type=int, default=20)
    ap.add_argument("--max-per-arm", type=int, default=6,
                    help="cap on how many of the 20 may come from one arm")
    ap.add_argument("--max-identity", type=float, default=0.90,
                    help="drop a design this similar to one already selected")
    ap.add_argument("--tie-window", type=float, default=0.02,
                    help="ipSAE difference below which developability decides")
    ap.add_argument("--ph", type=float, default=6.0, help="assay pH for track 1")
    ap.add_argument("--out", default="run/submission")
    a = ap.parse_args()

    failed = set()
    if a.novelty:
        for r in csv.DictReader(open(a.novelty, newline="", encoding="utf-8-sig")):
            if (r.get("verdict") or "").upper().startswith("FAIL"):
                for k in ("sequence", "seq", "designed_chain_sequence"):
                    if r.get(k):
                        failed.add(r[k].strip().upper())
                        break
        print(f"novelty: {len(failed)} sequence(s) marked FAIL will be dropped")
    else:
        print("WARNING: no --novelty report given. Rules 4(1) rejects a design that is too "
              "close to a known binder for the same target; selecting without that check "
              "risks spending submission slots on sequences that will be thrown out.")

    arms = list(csv.DictReader(open(a.arms), delimiter="\t"))
    pool = defaultdict(list)
    rejects = defaultdict(lambda: defaultdict(int))

    for arm in arms:
        paths = metric_files(a.metrics_root, arm["arm"])
        if not paths:
            print(f"  [missing] {arm['arm']}")
            continue
        rows = []
        for p in paths:                       # one file per chunk; pool them
            rows += list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
        if not rows:
            continue
        scol = pick(rows[0], SEQ_COLS)
        pcol, hcol = pick(rows[0], PATCH_COLS), pick(rows[0], PHOB_COLS)
        track = int(arm["track"])
        eq = epitope_charge(Path(a.epitopes) / arm["arm"], a.ph) if track == 1 else None

        for r in rows:
            seq = re.sub(r"\s+", "", (r.get(scol) or "")).upper()
            ok, why = compliant(seq, arm["kind"])
            if not ok:
                rejects[arm["arm"]][why.split()[0]] += 1
                continue
            if seq in failed:
                rejects[arm["arm"]]["novelty"] += 1
                continue
            ipsae, _ipsae_label = ipsae_value(r)
            if ipsae is None:
                rejects[arm["arm"]]["no-ipsae"] += 1
                continue
            q74, q6 = net_charge(seq, 7.4), net_charge(seq, a.ph)
            pool[track].append(dict(
                arm=arm["arm"], track=track, kind=arm["kind"], sequence=seq, length=len(seq),
                ipsae=ipsae,
                hydrophobic_patch=fnum(r, pcol, float("nan")),
                hydrophobicity=fnum(r, hcol, float("nan")),
                n_his=seq.count("H"),
                charge_pH7_4=round(q74, 2), charge_pH6=round(q6, 2),
                dcharge_pH6=round(q6 - q74, 2),
                epitope_charge_pH6=None if eq is None else round(eq, 2),
                design_id=r.get("design_name") or r.get("name") or r.get("id") or ""))

    if not pool:
        raise SystemExit(f"no usable designs under {a.metrics_root}")

    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    allrows = []

    for track in sorted(pool):
        cand = pool[track]
        # --- developability score, within-track z-scores so tracks stay comparable
        def z(key, invert=True):
            vals = [c[key] for c in cand if not math.isnan(c[key])]
            if len(vals) < 2:
                return {id(c): 0.0 for c in cand}
            m = sum(vals) / len(vals)
            sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 or 1.0
            return {id(c): (-(c[key] - m) / sd if invert else (c[key] - m) / sd)
                    if not math.isnan(c[key]) else 0.0 for c in cand}

        zp, zh = z("hydrophobic_patch"), z("hydrophobicity")
        for c in cand:
            # positive charge is the classic polyspecificity / BVP failure mode; only
            # STRONGLY positive is penalised, a mildly positive binder is normal
            qpen = -max(0.0, c["charge_pH7_4"] - 4.0) / 4.0
            dev = zp[id(c)] + zh[id(c)] + qpen
            ph_term = 0.0
            if track == 1 and c["epitope_charge_pH6"] is not None:
                # gaining positive charge at pH 6 helps against a negative epitope
                ph_term = -0.5 * c["dcharge_pH6"] * c["epitope_charge_pH6"]
            c["dev_score"] = round(dev, 3)
            c["ph6_score"] = round(ph_term, 3)
            c["tiebreak"] = round(dev + ph_term, 3)

        cand.sort(key=lambda c: -c["ipsae"])
        chosen, per_arm = [], defaultdict(int)
        i = 0
        while len(chosen) < a.n_per_track and i < len(cand):
            # everything within tie-window of the best remaining is one tie group,
            # ordered by the tiebreak instead of by ipSAE
            top = cand[i]["ipsae"]
            grp = []
            j = i
            while j < len(cand) and top - cand[j]["ipsae"] <= a.tie_window:
                grp.append(cand[j])
                j += 1
            grp.sort(key=lambda c: -c["tiebreak"])
            for c in grp:
                if len(chosen) >= a.n_per_track:
                    break
                if per_arm[c["arm"]] >= a.max_per_arm:
                    c["skipped"] = "arm cap"
                    continue
                if any(identity(c["sequence"], s["sequence"]) >= a.max_identity
                       for s in chosen):
                    c["skipped"] = "near-duplicate of a selected design"
                    continue
                c["rank"] = len(chosen) + 1
                chosen.append(c)
                per_arm[c["arm"]] += 1
            i = j

        if len(chosen) < a.n_per_track:
            print(f"  WARNING track {track}: only {len(chosen)} of {a.n_per_track} slots "
                  f"filled. Loosen --max-per-arm or --max-identity, or produce more designs.")

        fa = outdir / f"track{track}.fasta"
        with open(fa, "w") as f:
            for c in chosen:
                f.write(f">t{track}_{c['rank']:02d}_{c['arm']}_{c['design_id']}\n"
                        f"{c['sequence']}\n")
        allrows += chosen
        print(f"\n--- track {track} ({cand[0]['kind']}): {len(chosen)} selected "
              f"from {len(cand)} candidates across {len(per_arm)} arms")
        print(f"{'rk':>3} {'arm':26s} {'len':>4} {'ipSAE':>6} {'patch':>6} {'q7.4':>6} "
              f"{'dq6':>5} {'tie':>6}")
        for c in chosen:
            print(f"{c['rank']:3d} {c['arm']:26s} {c['length']:4d} {c['ipsae']:6.3f} "
                  f"{c['hydrophobic_patch']:6.1f} {c['charge_pH7_4']:6.2f} "
                  f"{c['dcharge_pH6']:5.2f} {c['tiebreak']:6.2f}")
        print(f"  -> {fa}")

    cols = ["rank", "track", "arm", "kind", "design_id", "length", "ipsae",
            "hydrophobic_patch", "hydrophobicity", "n_his", "charge_pH7_4", "charge_pH6",
            "dcharge_pH6", "epitope_charge_pH6", "dev_score", "ph6_score", "tiebreak",
            "sequence"]
    with open(outdir / "submission.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(allrows)
    print(f"\n-> {outdir / 'submission.csv'}  ({len(allrows)} sequences)")
    print("Rules 4(3) also wants a method summary alongside the sequences, and 4(4) awards a "
          "duplicate molecule to whoever submitted it first - so submit as soon as these are "
          "final rather than holding them to the deadline.")


if __name__ == "__main__":
    raise SystemExit(main())
