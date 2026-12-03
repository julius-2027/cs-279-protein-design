#!/usr/bin/env python3
"""
discover_epitopes.py - enumerate every experimentally observed binding site on a target.

For each track: ask the RCSB for every PDB entry referencing the target's UniProt accession,
download it, find the chain that IS the target, compute the interface with every OTHER polymer
chain that is not just another copy of the target, transfer those positions onto
targets_out/<target>/target.cif by alignment, then cluster the resulting epitopes by Jaccard
overlap. A cluster supported by several independent structures and partners is a site that
demonstrably binds things - exactly what you want to aim a designed binder at.

Output per track: epitope_clusters_<target>.csv  (one row per cluster)
                  epitope_partners_<target>.csv  (one row per observed partner chain)

usage:
  python discover_epitopes.py --prep-dir ../targets/targets_out --tracks 1 2 4 6 7 \
      --cache refstruct/cache --out discovery
"""
import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import gemmi
import requests
from Bio import Align
from Bio.Align import substitution_matrices

TRACK_DIR = {1: "t1_egfr", 2: "t2_tnf", 3: "t3_glp_1r", 4: "t4_tfr1",
             5: "t5_tl1a", 6: "t6_tnfr1", 7: "t7_il_7r"}
TGT_CHAIN = {1: "A", 2: "A", 3: "R", 4: "A", 5: "A", 6: "A", 7: "B"}
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"


def is_aa(res):
    info = gemmi.find_tabulated_residue(res.name)
    return info is not None and info.is_amino_acid()


def one_letter(residues):
    return gemmi.one_letter_code([r.name for r in residues]).upper()


def aligner():
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -11
    al.extend_gap_score = -1
    return al


def identity_to(al, a, b):
    """(% identity over aligned columns, aligned columns, ref->tgt index map)"""
    if not a or not b:
        return 0.0, 0, {}
    aln = next(iter(al.align(a, b)))
    ra, ta = aln.aligned
    ident = cols = 0
    m = {}
    for (rs, re_), (ts, _) in zip(ra, ta):
        for k in range(int(re_ - rs)):
            i, j = int(rs) + k, int(ts) + k
            m[i] = j
            ident += a[i] == b[j]
            cols += 1
    return (ident / cols if cols else 0.0), cols, m


def rcsb_entries(accession, limit):
    q = {"query": {"type": "terminal", "service": "text", "parameters": {
        "attribute": "rcsb_polymer_entity_container_identifiers."
                     "reference_sequence_identifiers.database_accession",
        "operator": "exact_match", "value": accession}},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": limit}}}
    r = requests.post(SEARCH, json=q, timeout=90)
    if r.status_code != 200:
        print(f"  [warn] RCSB search failed ({r.status_code})")
        return []
    return [x["identifier"] for x in r.json().get("result_set", [])]


def fetch(pdb_id, cache):
    p = Path(cache) / f"{pdb_id}.cif"
    if p.exists() and p.stat().st_size > 2000:
        return p
    try:
        r = requests.get(f"https://files.rcsb.org/download/{pdb_id}.cif", timeout=120)
        if r.status_code != 200 or len(r.content) < 2000:
            return None
        p.write_bytes(r.content)
        return p
    except Exception as e:
        print(f"  [warn] {pdb_id}: {e}")
        return None


def descriptions(path, st):
    """auth chain name -> entity description.

    _struct_asym.id is the LABEL asym id while gemmi chain names are AUTH ids, and the two
    disagree in most entries. Bridge them through residue.subchain (= label asym id), using
    the subchain that carries the chain's amino acids so glycan/water subchains of the same
    auth chain cannot hijack the label.
    """
    try:
        blk = gemmi.cif.read(str(path)).sole_block()
        desc = {r[0]: r[1].strip('"\'') for r in blk.find("_entity.", ["id", "pdbx_description"])}
        asym = {r[0]: r[1] for r in blk.find("_struct_asym.", ["id", "entity_id"])}
    except Exception:
        return {}
    out = {}
    for ch in st[0]:
        subs = [r.subchain for r in ch if is_aa(r)]
        if not subs:
            continue
        main = max(set(subs), key=subs.count)
        out[ch.name] = desc.get(asym.get(main, ""), "?")
    return out


def ranges(nums):
    nums = sorted(set(nums))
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


def analyse_entry(path, tgt_seq, tgt_nums, al, cutoff, min_partner, min_id, min_cov):
    """-> list of (target_chain, partner_chain, partner_desc, frozenset(target.cif indices))"""
    try:
        st = gemmi.read_structure(str(path))
        st.remove_alternative_conformations()
        st.remove_hydrogens()
        st.remove_waters()
    except Exception:
        return []
    if len(st) == 0:
        return []
    model = st[0]
    desc = descriptions(path, st)
    chains = {}
    for ch in model:
        res = [r for r in ch if is_aa(r)]
        if len(res) >= 20:
            chains[ch.name] = res

    # which chains are the target?
    tgt_like, maps = [], {}
    for name, res in chains.items():
        seq = one_letter(res)
        ident, cols, m = identity_to(al, seq, tgt_seq)
        if ident >= min_id and cols >= min_cov * min(len(seq), len(tgt_seq)):
            tgt_like.append(name)
            maps[name] = (res, m)
    if not tgt_like:
        return []

    # Group partner chains into MOLECULES: an Fab's heavy and light chains bind one epitope
    # between them, so scoring them separately splits a single site into two fake ones.
    # Chains that touch each other are one partner; chains that don't stay separate.
    pnames = [n for n, r in chains.items() if n not in tgt_like and len(r) >= min_partner]
    ca = {n: [a.pos for r in chains[n] for a in r if a.name == "CA"] for n in pnames}
    adj = {n: set() for n in pnames}
    for i, n1 in enumerate(pnames):
        for n2 in pnames[i + 1:]:
            if any(p.dist(q) < 8.0 for p in ca[n1] for q in ca[n2]):
                adj[n1].add(n2)
                adj[n2].add(n1)
    groups, seen = [], set()
    for n in pnames:
        if n in seen:
            continue
        comp, stack = [], [n]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.append(x)
            stack.extend(adj[x] - seen)
        groups.append(sorted(comp))

    out = []
    for tname in tgt_like:
        tres, m = maps[tname]
        tatoms = [(a.pos, i) for i, r in enumerate(tres) for a in r]
        for group in groups:
            pname = "+".join(group)
            patoms = [a.pos for g in group for r in chains[g] for a in r]
            hit = set()
            for pos, i in tatoms:
                if i in hit:
                    continue
                for q in patoms:
                    if pos.dist(q) < cutoff:
                        hit.add(i)
                        break
            if len(hit) < 5:
                continue
            mapped = frozenset(tgt_nums[m[i]] for i in hit if i in m)
            if len(mapped) >= 5:
                d = "; ".join(sorted({desc.get(g, "?") for g in group}))
                out.append((tname, pname, d, mapped))
    return out


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def cluster(epitopes, thresh):
    """single-linkage clustering of residue sets by Jaccard overlap"""
    n = len(epitopes)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(n):
        for j in range(i + 1, n):
            if jaccard(epitopes[i][3], epitopes[j][3]) >= thresh:
                union(i, j)
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep-dir", default="../targets/targets_out")
    ap.add_argument("--tracks", nargs="+", type=int, default=[1, 2, 4, 6, 7])
    ap.add_argument("--cache", default="refstruct/cache")
    ap.add_argument("--out", default="discovery")
    ap.add_argument("--max-entries", type=int, default=60)
    ap.add_argument("--cutoff", type=float, default=5.0)
    ap.add_argument("--min-partner", type=int, default=30,
                    help="ignore partner chains shorter than this")
    ap.add_argument("--min-identity", type=float, default=0.90,
                    help="identity needed to call a chain 'the target'")
    ap.add_argument("--min-coverage", type=float, default=0.50)
    ap.add_argument("--jaccard", type=float, default=0.25,
                    help="overlap at which two epitopes are the same site")
    a = ap.parse_args()

    try:                      # target names contain CJK characters; cp1252 consoles choke
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    Path(a.cache).mkdir(parents=True, exist_ok=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    al = aligner()

    for track in a.tracks:
        tdir = Path(a.prep_dir) / TRACK_DIR[track]
        info = json.loads((tdir / "info.json").read_text(encoding="utf-8"))
        acc = info["uniprot"].split("-")[0]
        st = gemmi.read_structure(str(tdir / "target.cif"))
        st.remove_waters()
        tres = [r for r in {c.name: c for c in st[0]}[TGT_CHAIN[track]] if is_aa(r)]
        tgt_seq, tgt_nums = one_letter(tres), [r.seqid.num for r in tres]

        print(f"\n=== track {track}  {info['name']}  ({acc})  "
              f"target chain {TGT_CHAIN[track]}, {len(tgt_seq)} aa", flush=True)
        ids = rcsb_entries(acc, a.max_entries)
        print(f"  {len(ids)} PDB entries", flush=True)

        found, t0 = [], time.time()
        for k, pid in enumerate(ids, 1):
            p = fetch(pid, a.cache)
            if p is None:
                continue
            for tname, pname, pdesc, eset in analyse_entry(
                    p, tgt_seq, tgt_nums, al, a.cutoff, a.min_partner,
                    a.min_identity, a.min_coverage):
                found.append((pid, pname, pdesc, eset))
            if k % 10 == 0:
                print(f"    {k}/{len(ids)} entries, {len(found)} interfaces "
                      f"({time.time()-t0:.0f}s)", flush=True)

        print(f"  {len(found)} target-partner interfaces", flush=True)
        if not found:
            continue

        with open(Path(a.out) / f"epitope_partners_t{track}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pdb", "partner_chain", "partner_description", "n_residues", "epitope"])
            for pid, pname, pdesc, eset in sorted(found):
                w.writerow([pid, pname, pdesc[:80], len(eset), ranges(eset)])

        groups = cluster(found, a.jaccard)
        rows = []
        for g in sorted(groups, key=len, reverse=True):
            members = [found[i] for i in g]
            counts = defaultdict(int)
            for _, _, _, eset in members:
                for r in eset:
                    counts[r] += 1
            core = sorted([r for r, c in counts.items() if c >= max(2, 0.5 * len(members))])
            if not core:
                core = sorted(counts, key=counts.get, reverse=True)[:15]
            union = sorted(counts)
            partners = sorted({m[2][:48] for m in members})
            rows.append(dict(
                n_structures=len({m[0] for m in members}),
                n_interfaces=len(members),
                n_core=len(core),
                core_residues=ranges(core),
                union_residues=ranges(union),
                example_pdbs=",".join(sorted({m[0] for m in members})[:6]),
                partners="; ".join(partners[:4])))
        with open(Path(a.out) / f"epitope_clusters_t{track}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

        print(f"  {len(rows)} distinct epitope clusters:")
        for i, r in enumerate(rows[:6], 1):
            print(f"    [{i}] {r['n_structures']:3d} structures, core {r['n_core']:2d} res: "
                  f"{r['core_residues'][:60]}")
            print(f"        {r['partners'][:100]}")


if __name__ == "__main__":
    main()
