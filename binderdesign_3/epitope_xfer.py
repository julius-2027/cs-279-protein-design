#!/usr/bin/env python3
"""Find the interface on a chain of an arbitrary reference complex and transfer those
positions onto a prepped target.cif (1..N numbering) by sequence alignment.

usage: epitope_xfer.py REF.cif REFCHAIN PARTNERS TARGET.cif TARGETCHAIN [cutoff]
"""
import sys
from collections import defaultdict

import gemmi
from Bio import Align
from Bio.Align import substitution_matrices


def is_aa(res):
    info = gemmi.find_tabulated_residue(res.name)
    return info is not None and info.is_amino_acid()


def chain_seq(cif, chain_name):
    """-> (one_letter_sequence, [auth_seq_id per residue])"""
    st = gemmi.read_structure(cif)
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    st.remove_waters()
    ch = {c.name: c for c in st[0]}.get(chain_name)
    if ch is None:
        raise SystemExit(f"chain {chain_name} not in {cif}")
    res = [r for r in ch if is_aa(r)]
    seq = gemmi.one_letter_code([r.name for r in res]).upper()
    return seq, [r.seqid.num for r in res], st, ch


def interface_auth(cif, tchain, partner_chains, cutoff):
    st = gemmi.read_structure(cif)
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    st.remove_waters()
    model = st[0]
    tgt = {c.name: c for c in model}.get(tchain)
    pat = [a.pos for c in model if c.name in partner_chains for r in c for a in r]
    hits = defaultdict(lambda: 1e9)
    for r in tgt:
        if not is_aa(r):
            continue
        for a in r:
            for p in pat:
                d = a.pos.dist(p)
                if d < cutoff:
                    hits[r.seqid.num] = min(hits[r.seqid.num], d)
    return hits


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


def main():
    ref, refch, partners = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    tgt, tgtch = sys.argv[4], sys.argv[5]
    cutoff = float(sys.argv[6]) if len(sys.argv) > 6 else 5.0

    rseq, rauth, _, _ = chain_seq(ref, refch)
    tseq, tauth, _, _ = chain_seq(tgt, tgtch)

    al = Align.PairwiseAligner()
    al.mode = "global"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -11
    al.extend_gap_score = -1
    aln = next(iter(al.align(rseq, tseq)))
    ra, ta = aln.aligned
    r2t = {}
    for (rs, re_), (ts, te) in zip(ra, ta):
        for k in range(int(re_ - rs)):
            r2t[rauth[int(rs) + k]] = tauth[int(ts) + k]
    ident = sum(rseq[int(rs) + k] == tseq[int(ts) + k]
                for (rs, re_), (ts, _) in zip(ra, ta) for k in range(int(re_ - rs)))
    cols = sum(int(e - s) for s, e in ra)
    print(f"ref {refch} len={len(rseq)}  target {tgtch} len={len(tseq)}  "
          f"aligned {cols} cols, {ident/cols:.1%} identity")

    hits = interface_auth(ref, refch, partners, cutoff)
    mapped, unmapped = [], []
    for auth in sorted(hits):
        if auth in r2t:
            mapped.append(r2t[auth])
        else:
            unmapped.append(auth)
    print(f"{len(hits)} interface residues within {cutoff} A; "
          f"{len(mapped)} transferred, {len(unmapped)} not present in the target construct")
    if unmapped:
        print(f"  not transferred (ref numbering): {ranges(unmapped)}")
    print("\nbinding (target.cif numbering):")
    print("  " + ranges(mapped))
    if mapped:
        print(f"\nspan {min(mapped)}..{max(mapped)} ({max(mapped)-min(mapped)+1} residues)")


if __name__ == "__main__":
    main()
