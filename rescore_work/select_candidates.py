#!/usr/bin/env python3
"""select_candidates.py - turn ranked.csv into a defensible submission set.

Adds the three checks nothing else does - sequence diversity, developability liabilities, and
identity to the target's NATIVE ligand - then merges novelty_check.py's format/novelty verdict
so one table carries every reason a design could be dropped.

  # 1. novelty + format (run first; needs the refs/ tree and biopython)
  python novelty_check.py check --designs designs_for_novelty.csv --refs refs --out novelty_report.csv
  # 2. everything else, joined
  python run/select_candidates.py --ranked ranked.csv --novelty novelty_report.csv \
         --refs refs --out candidates.csv --pick 20

WHAT EACH CHECK IS FOR
  diversity    Twenty designs from one sequence family is one bet placed twenty times. Greedy
               clustering at --cluster-identity; --pick takes the best design per cluster, so the
               submitted set spans families and epitope arms instead of oversampling one basin.
  liabilities  Nothing upstream looked at whether a design can be MADE. ipSAE says a structure is
               self-consistent, not that the protein expresses, folds solubly, or survives storage.
               These motifs are the standard pre-synthesis screen; they are advisory, not fatal.
  native       A "binder" that is just the natural ligand is not a design. The target-scoped
               refs/track<N>_partners.fasta are the chains that partner this target in the PDB,
               which is where the native ligand lives (IL-7 for track 7, TNF for track 6).
               novelty_check also aligns these, but it reports one worst-case status; here the
               native identity is its own column so it can be read directly.

IDENTITY IS LOCAL ALIGNMENT over the shorter sequence, which is the conservative reading: it
cannot be deflated by one sequence being longer. Biopython is used when importable (novelty_check
needs it anyway); otherwise a 3-mer Jaccard approximation is used and the header says so.
"""
import argparse
import csv
import io
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
KD = {  # Kyte-Doolittle hydropathy
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
    "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
    "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
PKA = {"D": 3.65, "E": 4.25, "C": 8.18, "Y": 10.07, "H": 6.00, "K": 10.53, "R": 12.48}


# ---------------------------------------------------------------------- identity
_AL = None


def _aligner():
    global _AL
    if _AL is None:
        from Bio import Align
        from Bio.Align import substitution_matrices
        al = Align.PairwiseAligner()
        al.mode = "local"
        al.substitution_matrix = substitution_matrices.load("BLOSUM62")
        al.open_gap_score, al.extend_gap_score = -10, -0.5
        _AL = al
    return _AL


def identity_bio(a, b):
    """Identical aligned columns divided by the length of the SHORTER sequence."""
    aln = _aligner().align(a, b)[0]
    ta, tb = aln.aligned
    ident = sum(sum(1 for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
                for (s1, e1), (s2, e2) in zip(ta, tb))
    return ident / max(1, min(len(a), len(b)))


def kmers(s, k=3):
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def identity_kmer(a, b):
    ka, kb = kmers(a), kmers(b)
    return len(ka & kb) / max(1, min(len(ka), len(kb)))


# ------------------------------------------------------------------ liabilities
def liabilities(seq, kind):
    """Advisory developability flags. Deliberately NOT fatal - a VHH's two framework cysteines
    form its canonical disulfide and are correct, so cysteine is reported, never condemned."""
    out = []
    n = len(seq)
    bad = sorted(set(seq) - STANDARD_AA)
    if bad:
        out.append("nonstandard:" + "".join(bad))

    ncys = seq.count("C")
    if kind == "VHH":
        if ncys not in (2, 4):
            out.append("cys%d" % ncys)          # 2 = canonical; 4 = extra CDR disulfide
    elif ncys:
        out.append("cys%d" % ncys)              # a minibinder with any Cys risks mispairing
    if ncys % 2:
        out.append("odd-cys")                   # unpaired thiol: dimerisation, scrambling

    for m in re.finditer(r"N[^P][ST]", seq):
        out.append("nglyc@%d" % (m.start() + 1))
    for m in re.finditer(r"N[GSH]", seq):
        out.append("deamid@%d" % (m.start() + 1))    # NG fastest, NS/NH slower
    for m in re.finditer(r"D[PG]", seq):
        out.append("isomer@%d" % (m.start() + 1))    # DP acid-labile, DG isomerisation
    for m in re.finditer(r"[AVLIMFWC]{6,}", seq):
        out.append("hydrophobic-run@%d:%s" % (m.start() + 1, m.group()))
    for m in re.finditer(r"(.)\1{4,}", seq):
        out.append("homopolymer@%d:%sx%d" % (m.start() + 1, m.group(1), len(m.group())))
    if seq.startswith("M") and len(seq) > 1 and seq[1] in "KRHDE":
        out.append("met-aminopeptidase-resistant-start")

    gravy = sum(KD.get(c, 0.0) for c in seq) / max(1, n)
    if gravy > 0.0:
        out.append("gravy%+.2f" % gravy)        # net hydrophobic: aggregation risk
    frac_charged = sum(seq.count(c) for c in "DEKR") / max(1, n)
    if frac_charged < 0.15:
        out.append("lowcharge%.2f" % frac_charged)

    pi = isoelectric_point(seq)
    if 6.0 <= pi <= 8.0:
        out.append("pI%.1f-near-neutral" % pi)  # poor solubility near pI at physiological pH
    return out, round(gravy, 3), round(pi, 2), ncys


def isoelectric_point(seq):
    """Bisection on net charge. Plain Henderson-Hasselbalch, the same model as EMBOSS iep."""
    def charge(ph):
        q = 1.0 / (1 + 10 ** (ph - 9.69)) - 1.0 / (1 + 10 ** (2.34 - ph))   # termini
        for aa, pka in PKA.items():
            k = seq.count(aa)
            if not k:
                continue
            if aa in "HKR":
                q += k * (1.0 / (1 + 10 ** (ph - pka)))
            else:
                q -= k * (1.0 / (1 + 10 ** (pka - ph)))
        return q
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if charge(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# -------------------------------------------------------------------------- io
def read_fasta(path):
    seqs, name, buf = {}, None, []
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.startswith(">"):
            if name and buf:
                seqs[name] = "".join(buf).upper()
            name, buf = (line[1:].strip() or ("seq%d" % len(seqs))), []
        elif line.strip():
            buf.append(re.sub(r"[^A-Za-z]", "", line))
    if name and buf:
        seqs[name] = "".join(buf).upper()
    return seqs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ranked", required=True, help="output of run/rank_rescored.py")
    ap.add_argument("--novelty", help="novelty_report.csv from novelty_check.py check")
    ap.add_argument("--refs", default="refs", help="dir holding track<N>_partners.fasta")
    ap.add_argument("--native", nargs="*", default=[],
                    help="extra native-ligand FASTA; refs/track<N>_partners.fasta is used anyway")
    ap.add_argument("--out", default="candidates.csv")
    ap.add_argument("--tracks", type=int, nargs="*", default=[6, 7])
    ap.add_argument("--consider", type=int, default=150,
                    help="how many top designs per track to analyse (clustering is O(n^2))")
    ap.add_argument("--pick", type=int, default=20, help="how many to select per track")
    ap.add_argument("--cluster-identity", dest="cluster_identity", type=float, default=0.80)
    ap.add_argument("--native-max", dest="native_max", type=float, default=0.70,
                    help="flag designs at or above this identity to a native partner chain")
    ap.add_argument("--min-dmin", dest="min_dmin", type=float, default=0.0)
    ap.add_argument("--exclude-liabilities", dest="exclude_liab", default="",
                    help="comma-separated liability PREFIXES that disqualify a design from --pick, "
                         "e.g. odd-cys,hydrophobic-run,gravy,homopolymer. Severity is not uniform: "
                         "odd-cys scrambles disulfides and a hydrophobic run with positive GRAVY is "
                         "the inclusion-body profile, while isomer/deamid are storage-stability "
                         "notes and nglyc is irrelevant in E. coli. Excluded designs stay in the "
                         "CSV with picked='' so the decision remains visible.")
    a = ap.parse_args()

    try:
        _aligner()
        ident, how = identity_bio, "local BLOSUM62 alignment / shorter length"
    except Exception as exc:                                       # noqa: BLE001
        ident = identity_kmer
        how = "3-mer Jaccard APPROXIMATION (biopython unavailable: %s)" % exc
    print("identity metric: %s\n" % how)

    rows = list(csv.DictReader(open(os.path.expanduser(a.ranked), newline="")))
    if not rows:
        sys.exit("ranked.csv is empty")
    for col in ("track", "design_id", "dmin_mean", "sequence"):
        if col not in rows[0]:
            sys.exit("%s has no '%s' column (got %s)" % (a.ranked, col, list(rows[0])))

    nov = {}
    if a.novelty and Path(os.path.expanduser(a.novelty)).exists():
        for r in csv.DictReader(open(os.path.expanduser(a.novelty), newline="")):
            nov[r["design_id"]] = r
        print("merged %d rows from %s" % (len(nov), a.novelty))
    else:
        print("[warn] no novelty report merged - run novelty_check.py check first")

    out_rows = []
    for track in a.tracks:
        sel = [r for r in rows if int(r["track"]) == track
               and float(r["dmin_mean"]) >= a.min_dmin and r.get("sequence")]
        sel.sort(key=lambda r: -float(r["dmin_mean"]))
        sel = sel[:a.consider]
        if not sel:
            print("=== track %d: nothing to analyse" % track)
            continue
        kind = "VHH" if track in (1, 2, 3, 4, 6) else "minibinder"

        natives = {}
        cands = list(Path(a.refs).glob("track%d_partners.fasta" % track))
        cands += [Path(x) for x in a.native]
        for p in cands:
            if p.exists():
                for k, v in read_fasta(p).items():
                    natives["%s:%s" % (p.name, k)] = v
        print("=== track %d: %d designs, %d native/partner refs" % (track, len(sel), len(natives)))

        # Greedy clustering, best design first: each design either joins the first cluster whose
        # representative it resembles, or starts a new one. Representatives are therefore the
        # highest-dmin member, which is exactly what --pick selects.
        reps = []
        for r in sel:
            s = r["sequence"]
            cid = None
            for i, rep in enumerate(reps):
                if ident(s, rep) >= a.cluster_identity:
                    cid = i
                    break
            if cid is None:
                reps.append(s)
                cid = len(reps) - 1
            r["_cluster"] = cid

        for r in sel:
            s = r["sequence"]
            flags, gravy, pi, ncys = liabilities(s, kind)
            best_nat, best_id = "", 0.0
            for nm, ns in natives.items():
                if len(ns) < 20:
                    continue
                v = ident(s, ns)
                if v > best_id:
                    best_nat, best_id = nm, v
            nr = nov.get(r["design_id"], {})
            out_rows.append({
                "track": track, "design_id": r["design_id"], "arm": r["design_id"].split(":")[0],
                "rank_in_track": r.get("rank_in_track", ""),
                "dmin": r["dmin_mean"], "dmax": r.get("dmax_mean", ""), "gap": r.get("gap", ""),
                "iptm": r.get("iptm", ""), "length": len(s), "cluster": r["_cluster"],
                "n_cys": ncys, "gravy": gravy, "pI": pi,
                "liabilities": ";".join(flags), "n_liabilities": len(flags),
                "native_best_identity": round(best_id, 3), "native_best_ref": best_nat,
                "native_flag": "NATIVE-LIKE" if best_id >= a.native_max else "",
                "novelty_status": nr.get("status", ""), "novelty_notes": nr.get("notes", ""),
                "sequence": s,
            })

        tr = [r for r in out_rows if r["track"] == track]
        nclust = len(set(r["cluster"] for r in tr))
        print("    %d clusters at >= %.0f%% identity (%d designs -> %d independent families)"
              % (nclust, a.cluster_identity * 100, len(tr), nclust))
        natflag = [r for r in tr if r["native_flag"]]
        if natflag:
            print("    [!] %d design(s) >= %.0f%% identical to a native partner chain"
                  % (len(natflag), a.native_max * 100))
            for r in natflag[:5]:
                print("        %s  %.0f%% to %s"
                      % (r["design_id"], r["native_best_identity"] * 100, r["native_best_ref"]))
        else:
            mx = max([r["native_best_identity"] for r in tr] or [0.0])
            print("    native-ligand check: none above %.0f%% (max observed %.0f%%)"
                  % (a.native_max * 100, mx * 100))
        bad = [r for r in tr if r["novelty_status"] in ("FAIL", "INVALID", "DUP")]
        if bad:
            print("    [!] %d design(s) with novelty/format status FAIL/INVALID/DUP" % len(bad))

        # Picks: one per cluster, best first, excluding anything disqualifying.
        excl = [x.strip() for x in a.exclude_liab.split(",") if x.strip()]
        for r in tr:
            hit = sorted(set(e for e in excl
                             for f in r["liabilities"].split(";") if f.startswith(e)))
            r["blocking_liabilities"] = ";".join(hit)

        picked, used = [], set()
        for r in sorted(tr, key=lambda r: -float(r["dmin"])):
            if r["cluster"] in used:
                continue
            if r["novelty_status"] in ("FAIL", "INVALID", "DUP") or r["native_flag"]:
                continue
            if r["blocking_liabilities"]:
                continue
            used.add(r["cluster"])
            picked.append(r)
            if len(picked) >= a.pick:
                break
        picked_ids = set(id(r) for r in picked)
        for r in tr:
            r["picked"] = "yes" if id(r) in picked_ids else ""
        print("    picked %d of %d requested (one per cluster; FAIL/INVALID/DUP/NATIVE-LIKE excluded)"
              % (len(picked), a.pick))
        if len(picked) < a.pick:
            print("    [!] only %d clusters available - lower --cluster-identity or raise --consider"
                  % nclust)
        arms = defaultdict(int)
        for r in picked:
            arms[r["arm"]] += 1
        print("    arms: " + ", ".join("%s=%d" % (k, v) for k, v in sorted(arms.items())))
        print("    liabilities: %d of %d picks are completely clean"
              % (sum(1 for r in picked if r["n_liabilities"] == 0), len(picked)))
        if excl:
            blocked = [r for r in tr if r["blocking_liabilities"]]
            print("    excluded %d design(s) on %s" % (len(blocked), ",".join(excl)))
            for r in blocked[:8]:
                print("        %-34s dmin=%-7s %s"
                      % (r["design_id"][:34], r["dmin"], r["blocking_liabilities"]))
        print("")

    if not out_rows:
        sys.exit("nothing analysed")
    for r in out_rows:
        r.setdefault("picked", "")
        r.setdefault("blocking_liabilities", "")
    with io.open(os.path.expanduser(a.out), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()), lineterminator="\n")
        wr.writeheader()
        wr.writerows(out_rows)
    print("wrote %s (%d designs, %d picked)"
          % (a.out, len(out_rows), sum(1 for r in out_rows if r["picked"])))


if __name__ == "__main__":
    main()
