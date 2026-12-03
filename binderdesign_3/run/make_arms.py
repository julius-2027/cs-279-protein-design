#!/usr/bin/env python3
"""make_arms.py - regenerate run/arms.tsv from the specs on disk.

arms.tsv is what pilot_array.sbatch indexes with SLURM_ARRAY_TASK_ID, so it has to be
rebuilt whenever make_epitope_targets.py changes an include: selection - a stale manifest
silently points an array task at the wrong arm, or asks for a 16h walltime for a 130-residue
target. Tier is decided by the number of SELECTED residues, which is what drives both
runtime and memory, not by the size of the target file.

usage:  python run/make_arms.py [--epitopes epitopes] [--out run/arms.tsv] [--large-at 250]
"""
import argparse
import csv
from pathlib import Path

import yaml


def expand(spec):
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        if ".." in part:
            lo, hi = part.split("..")
            out |= set(range(int(lo), int(hi) + 1))
        elif part:
            out.add(int(part))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epitopes", default="epitopes")
    ap.add_argument("--out", default="run/arms.tsv")
    ap.add_argument("--large-at", type=int, default=250,
                    help="selected-residue count at which an arm needs the long/fat tier")
    ap.add_argument("--xl-at", type=int, default=1000,
                    help="count at which an arm needs the biggest GPU. On Beocat this is "
                         "the line between an L40S (46 GB) and an RTX PRO 6000 (96 GB); "
                         "only the full TfR1 dimer is above it")
    a = ap.parse_args()

    rows = []
    for y in sorted(Path(a.epitopes).glob("*/binder.yaml")):
        spec = yaml.safe_load(y.read_text(encoding="utf-8"))
        ents = spec["entities"]
        fe = [e["file"] for e in ents if "file" in e and "include" in e.get("file", {})][0]
        n = 0
        import gemmi
        st = None
        for item in fe["include"]:
            c = item["chain"]
            if "res_index" in c:
                n += len(expand(c["res_index"]))
            else:
                if st is None:
                    st = gemmi.read_structure(str((y.parent / fe["path"]).resolve()))
                    st.setup_entities()
                ch = st[0][c["id"]]
                n += sum(1 for r in ch
                         if (i := gemmi.find_tabulated_residue(r.name)) and i.is_amino_acid())
        kind = ("minibinder" if any("protein" in e and "sequence" in e.get("protein", {})
                                    for e in ents) else "VHH")
        rows.append(dict(arm=y.parent.name, track=int(y.parent.name[1]), kind=kind,
                         protocol="protein-anything" if kind == "minibinder"
                                  else "nanobody-anything",
                         target_res=n,
                         tier=("xl" if n >= a.xl_at
                               else "large" if n >= a.large_at else "small")))

    # lineterminator="\n" is not cosmetic. csv defaults to \r\n on EVERY platform, and
    # pilot_array.sbatch picks its arm with awk '$6=="small"' - against a CRLF file the
    # last field is "small\r", nothing ever matches, and all 28 array tasks exit with
    # "no arm N in tier small" after waiting in the queue.
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t",
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    GRES = {"small": "gpu:l40s:1", "large": "gpu:l40s:1", "xl": "gpu:rtx_pro_6000:1"}
    MEM = {"small": "48G", "large": "64G", "xl": "96G"}
    TIME = {"small": "04:00:00", "large": "08:00:00", "xl": "16:00:00"}
    for tier in ("small", "large", "xl"):
        sel = [r for r in rows if r["tier"] == tier]
        if not sel:
            continue
        print(f"{tier:6s} {len(sel):2d} arms   sbatch --array=1-{len(sel)} "
              f"--gres={GRES[tier]} --mem={MEM[tier]} --time={TIME[tier]} "
              f"run/pilot_array.sbatch {tier}")
        for i, r in enumerate(sel, 1):
            print(f"   {i:2d}  {r['arm']:28s} {r['target_res']:5d} res  {r['kind']}")
    print(f"\n-> {a.out}  ({len(rows)} arms)")


if __name__ == "__main__":
    raise SystemExit(main())
