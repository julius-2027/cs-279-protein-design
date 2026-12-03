#!/usr/bin/env python3
"""Extract interface (epitope) residues on a target chain from a reference complex,
and map them into the per-target 1..N numbering used in targets_out/*/target.cif."""
import csv
import sys
from collections import defaultdict

import gemmi


def load_map(path):
    """(chain, pdb_auth_seq) -> (new_index, uniprot_pos, resname)"""
    m = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            m[(r["chain"], int(r["pdb_auth_seq"]))] = (
                int(r["new_index"]), r["uniprot_pos"], r["resname"])
    return m


def interface(cif, target_chain, partner_chains, cutoff=5.0):
    st = gemmi.read_structure(cif)
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    st.remove_waters()
    model = st[0]
    tgt = {ch.name: ch for ch in model}.get(target_chain)
    if tgt is None:
        raise SystemExit(f"chain {target_chain} not in {cif}")
    partners = [ch for ch in model if ch.name in partner_chains]
    pat = [(a.pos, ch.name) for ch in partners for res in ch for a in res
           if res.name != "HOH"]
    hits = defaultdict(lambda: [1e9, set()])

    def is_aa(res):
        info = gemmi.find_tabulated_residue(res.name)
        return info is not None and info.is_amino_acid()

    for res in tgt:
        if not is_aa(res):
            continue
        for a in res:
            for pos, pname in pat:
                d = a.pos.dist(pos)
                if d < cutoff:
                    rec = hits[res.seqid.num]
                    rec[0] = min(rec[0], d)
                    rec[1].add(pname)
    return {k: (round(v[0], 2), sorted(v[1])) for k, v in hits.items()}


def ranges(nums):
    nums = sorted(nums)
    out, start, prev = [], None, None
    for n in nums:
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            out.append((start, prev))
            start = prev = n
    if start is not None:
        out.append((start, prev))
    return ",".join(str(a) if a == b else f"{a}..{b}" for a, b in out)


def main():
    cif, tmap, tchain, partners = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
    rmap = load_map(tmap)
    hits = interface(cif, tchain, partners)
    rows = []
    for auth, (dist, pnames) in sorted(hits.items()):
        new = rmap.get((tchain, auth))
        if new is None:
            continue
        rows.append((new[0], auth, new[1], new[2], dist, "+".join(pnames)))
    print(f"{len(hits)} contacting residues, {len(rows)} mapped into target.cif numbering\n")
    print(f"{'new':>5} {'auth':>6} {'uniprot':>8} {'res':>4} {'dmin':>6}  partner")
    for r in rows:
        print(f"{r[0]:>5} {r[1]:>6} {r[2]:>8} {r[3]:>4} {r[4]:>6}  {r[5]}")
    new_idx = [r[0] for r in rows]
    print("\nbinding (target.cif numbering):")
    print("  " + ranges(new_idx))
    print(f"\nspan {min(new_idx)}..{max(new_idx)}  ({max(new_idx)-min(new_idx)+1} residues)")


if __name__ == "__main__":
    main()
