#!/usr/bin/env python3
"""
verify_specs.py - static check of every arm's BoltzGen spec. Runs anywhere, no GPU, no boltzgen.

This exists because the one bug that cost the most so far was silent: a residue index that
pointed at the wrong residue. Nothing errors, nothing looks odd in the logs, and you only
find out after the GPU time is spent. So before `boltzgen check` and long before a pilot:

  * the referenced target CIF exists
  * that CIF is numbered 1..N per chain with label_seq_id == auth_seq_id, which is the
    premise that lets us write include:/binding: indices straight from target.cif
  * every include: res_index actually exists in the file
  * every binding: residue is inside the include: selection (otherwise BoltzGen is being
    pointed at a site it cannot see)
  * the arm's protocol matches its entity shape (a minibinder arm has a designed protein
    entity; a VHH arm has scaffolds instead)

SETTLED: what numbering does `binding:` use?
--------------------------------------------
File numbering - the same as `include:`. NOT renumbered inside the include selection.

In boltzgen/data/parse/schema.py, `include`, `exclude`, `design`, `not_design` and
`binding_types` all resolve their res_index the same way:

    data_chain = structure.chains[structure.chains["name"] == chain_id]
    c_start = data_chain["res_idx"].item()
    c_end   = c_start + data_chain["res_num"].item()
    indices = parse_range(chain["res_index"], c_start, c_end)   # or chain["binding"]

`c_start` is the chain's offset in the WHOLE parsed file and does not depend on
include_mask, which is applied later. So every index is an offset into the full chain.

One subtlety this makes load-bearing: parse_range does `c_start + int(spec) - 1`, so an
index is the Nth RESIDUE OF THE CHAIN, not auth_seq_id. Those coincide only because
target.cif is numbered 1..N per chain with no gaps - which is exactly the invariant this
script checks above, and the reason it checks it.

usage:  python verify_specs.py [--epitopes epitopes] [--arms run/arms.tsv]
"""
import argparse
import csv
import sys
from pathlib import Path

import gemmi
import yaml

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def aa_residues(chain):
    for r in chain:
        info = gemmi.find_tabulated_residue(r.name)
        if info is not None and info.is_amino_acid():
            yield r


def load_cif(path):
    """Return {chain: set(seqid)} and a list of numbering complaints."""
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    chains, problems = {}, []
    for ch in st[0]:
        res = list(aa_residues(ch))
        if not res:
            continue
        nums = [r.seqid.num for r in res]
        chains[ch.name] = set(nums)
        if nums != list(range(1, len(nums) + 1)):
            problems.append(f"chain {ch.name} is not numbered 1..N")
        elif [r.label_seq for r in res] != nums:
            problems.append(f"chain {ch.name}: label_seq_id != auth_seq_id")
    return chains, problems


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
    ap.add_argument("--arms", default="run/arms.tsv")
    a = ap.parse_args()

    kinds = {}
    if Path(a.arms).exists():
        for r in csv.DictReader(open(a.arms), delimiter="\t"):
            kinds[r["arm"]] = r["kind"]

    cifs, bad = {}, 0
    for y in sorted(Path(a.epitopes).glob("*/binder.yaml")):
        arm = y.parent.name
        probs = []
        try:
            spec = yaml.safe_load(y.read_text(encoding="utf-8"))
        except yaml.YAMLError as e:
            print(f"  !! {arm:28s} unparseable YAML: {e}")
            bad += 1
            continue

        files = [e["file"] for e in spec.get("entities", [])
                 if "file" in e and "include" in e.get("file", {})]
        if len(files) != 1:
            print(f"  !! {arm:28s} expected exactly one target file entity, found {len(files)}")
            bad += 1
            continue
        fe = files[0]
        cif_path = (y.parent / fe["path"]).resolve()
        if not cif_path.exists():
            print(f"  !! {arm:28s} missing target {fe['path']}")
            bad += 1
            continue
        if cif_path not in cifs:
            cifs[cif_path] = load_cif(cif_path)
        chains, numbering = cifs[cif_path]
        probs += [f"{cif_path.name}: {p}" for p in numbering]

        inc = {}
        for item in fe["include"]:
            c = item["chain"]
            inc[c["id"]] = (expand(c["res_index"]) if "res_index" in c
                            else set(chains.get(c["id"], ())))
        for cid, sel in inc.items():
            if cid not in chains:
                probs.append(f"include chain {cid} absent from the CIF")
            elif sel - chains[cid]:
                miss = sorted(sel - chains[cid])
                probs.append(f"chain {cid}: {len(miss)} res_index not in the CIF "
                             f"(e.g. {miss[:5]})")

        n_bind = None
        for bt in fe.get("binding_types", []):
            c = bt["chain"]
            b = expand(c.get("binding", ""))
            n_bind = len(b)
            outside = b - inc.get(c["id"], set())
            if outside:
                probs.append(f"binding: {len(outside)} residues outside include "
                             f"({sorted(outside)[:8]})")

        kind = kinds.get(arm)
        has_design = any("protein" in e and "sequence" in e.get("protein", {})
                         for e in spec["entities"])
        scaffold_entities = [e["file"] for e in spec["entities"]
                             if "file" in e and "include" not in e.get("file", {})]
        has_scaffold = bool(scaffold_entities)
        # every scaffold path must resolve relative to the spec file, because that is how
        # BoltzGen resolves them and how pilot_array.sbatch cds before running
        for se in scaffold_entities:
            paths = se["path"] if isinstance(se["path"], list) else [se["path"]]
            for p in paths:
                if not (y.parent / p).exists():
                    probs.append(f"scaffold not found: {p}")
        if kind == "minibinder" and not has_design:
            probs.append("minibinder arm has no designed protein entity")
        if kind == "VHH" and not has_scaffold:
            probs.append("VHH arm has no nanobody scaffold entity")
        if kind == "VHH" and has_design:
            probs.append("VHH arm also declares a de novo protein entity")

        tot = sum(len(v) for v in inc.values())
        full = sum(len(chains[c]) for c in inc if c in chains)
        if probs:
            bad += 1
            for p in probs:
                print(f"  !! {arm:28s} {p}")
        else:
            print(f"  ok {arm:28s} {cif_path.stem:10s} chains={','.join(sorted(inc)):7s} "
                  f"include={tot:4d}/{full:<4d} "
                  f"{'binding=' + str(n_bind) if n_bind else '[unconstrained]'}")

    print(f"\n{bad} arm(s) with problems")
    if bad == 0:
        print("Static checks pass. binding: and include: are both in target.cif numbering\n"
              "(see the note at the top of this file), so these indices mean what they say.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
