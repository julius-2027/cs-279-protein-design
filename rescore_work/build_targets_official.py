#!/usr/bin/env python3
"""build_targets_official.py - targets.csv built from the BRIEF's UniProt ranges, not the CIFs.

WHY THIS EXISTS. run/build_targets_csv.py took each target sequence from the resolved portion of
the reference structure in epitopes/_targets/*.cif. The challenge brief says plainly: "Target
identity follows the UniProt accession and residue range. Reference structures are for
illustration only." The two disagree, because a crystal structure does not resolve disordered
termini:

    track 6  TNFR1    P19438-1  Leu30-Thr211  182 aa   CIF gave Ser42-..  127 aa  (55 missing)
    track 7  IL-7Ra   P16871-1  Glu21-Asp239  219 aa   CIF gave Asp37-..  193 aa  (26 missing)

The organizers fold each design against THEIR construct. ipSAE's d0 normalisation depends on
chain length, so the same interface scores differently against a 193- and a 219-residue target.
Any score computed against the CIF-derived sequence is therefore not the score that will be
reproduced.

The designs themselves were made against the shorter construct. That is a defensible design
choice - the missing residues are disordered - and nothing here changes the designs. This only
makes the SCORING match the brief.

  python run/build_targets_official.py --out-dir targets_official --out targets_official.csv
  python esmfold2_ipsae_score.py msa --targets targets_official.csv      # login node

TAGS ARE NOT INCLUDED. The brief lists a C-terminal His-tag for tracks 6 and 7, but a
purification tag is part of the experimental construct, not the target identity - the brief ties
identity to "the UniProt accession and residue range". Pass --tag HHHHHH to append one and see
how much it matters; it lengthens the chain and so moves d0 again.
"""
import argparse
import csv
import io
import sys
import urllib.request
from pathlib import Path

# From "The challenge - Changjiang Cup", one row per track:
#   accession, first residue (UniProt numbering), last residue, expected first/last aa, name
BRIEF = {
    1: ("P00533", 1, 645, "M", "S", "t1_egfr"),
    2: ("P01375", 77, 233, "V", "L", "t2_tnf"),
    3: ("P43220", 24, 432, "R", "S", "t3_glp1r"),
    4: ("P02786", 89, 760, "C", "F", "t4_tfr1"),
    5: ("O95150", 72, 251, "L", "L", "t5_tl1a"),
    6: ("P19438", 30, 211, "L", "T", "t6_tnfr1"),
    7: ("P16871", 21, 239, "E", "D", "t7_il7r"),
}
# Oligomeric state from the brief; only used with --copies-mode assembly.
COPIES = {2: 3, 4: 2, 5: 3}

UNIPROT = "https://rest.uniprot.org/uniprotkb/%s.fasta"


def fetch(acc):
    """Canonical (isoform-1) sequence. Only a public accession leaves this machine."""
    req = urllib.request.Request(UNIPROT % acc, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as r:
        text = r.read().decode("utf-8", "replace")
    return "".join(l.strip() for l in text.splitlines() if l and not l.startswith(">"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="targets_official")
    ap.add_argument("--out", default="targets_official.csv")
    ap.add_argument("--tracks", type=int, nargs="*", default=[6, 7])
    ap.add_argument("--tag", default="", help="appended C-terminally, e.g. HHHHHH (default: none)")
    ap.add_argument("--cache", default="", help="dir of <acc>.fasta to use instead of the network")
    a = ap.parse_args()

    rows, bad = [], False
    for t in a.tracks:
        if t not in BRIEF:
            print("[warn] track %d not in the brief table" % t, file=sys.stderr)
            continue
        acc, first, last, aa_first, aa_last, name = BRIEF[t]

        if a.cache and (Path(a.cache) / ("%s.fasta" % acc)).exists():
            full = "".join(l.strip() for l in (Path(a.cache) / ("%s.fasta" % acc)).read_text()
                           .splitlines() if l and not l.startswith(">"))
        else:
            full = fetch(acc)

        if len(full) < last:
            print("[FATAL] track %d: %s is %d aa, brief asks for residue %d"
                  % (t, acc, len(full), last), file=sys.stderr)
            bad = True
            continue
        seq = full[first - 1:last]

        # The brief names the first and last residue, so verify rather than trust the slice.
        ok_f, ok_l = seq[0] == aa_first, seq[-1] == aa_last
        if not (ok_f and ok_l):
            print("[FATAL] track %d %s: expected %s%d..%s%d, got %s%d..%s%d"
                  % (t, acc, aa_first, first, aa_last, last, seq[0], first, seq[-1], last),
                  file=sys.stderr)
            bad = True
            continue
        if a.tag:
            seq = seq + a.tag

        d = Path(a.out_dir) / ("t%d" % t)
        d.mkdir(parents=True, exist_ok=True)
        with io.open(d / "construct.fasta", "w", newline="\n") as f:
            f.write(">%s_%s_%d-%d%s\n" % (name, acc, first, last, "_tag" if a.tag else ""))
            for k in range(0, len(seq), 60):
                f.write(seq[k:k + 60] + "\n")
        rows.append({"track": t, "name": name,
                     "target_fasta": (d / "construct.fasta").as_posix(),
                     "msa_a3m": (d / "target.a3m").as_posix(),
                     "copies": COPIES.get(t, 1)})
        print("track %d: %s %s %s%d-%s%d = %d aa%s -> %s"
              % (t, name, acc, aa_first, first, aa_last, last, len(seq),
                 (" + %s" % a.tag) if a.tag else "", d / "construct.fasta"))

    if bad or not rows:
        sys.exit("refusing to write a targets file with unverified sequences")
    with io.open(a.out, "w", newline="\n") as f:
        wr = csv.DictWriter(f, fieldnames=["track", "name", "target_fasta", "msa_a3m", "copies"],
                            lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    print("\nwrote %s (%d tracks)" % (a.out, len(rows)))
    print("next: python esmfold2_ipsae_score.py msa --targets %s   (login node)" % a.out)


if __name__ == "__main__":
    main()
