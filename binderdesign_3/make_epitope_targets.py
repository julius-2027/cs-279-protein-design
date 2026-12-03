#!/usr/bin/env python3
"""
make_epitope_targets.py - build cropped, epitope-annotated BoltzGen inputs for the
Changjiang Cup 2026 tracks.

For each (track, epitope) in EPITOPES below it:
  1. finds the interface on the target chain of a REFERENCE COMPLEX (a structure in which
     something already binds the site: a clinical antibody, the natural receptor/ligand),
  2. transfers those positions onto the prepped targets_out/<target>/target.cif by global
     sequence alignment (the reference and the competition structure rarely share numbering),
  3. ranks the epitope residues by the number of partner heavy atoms within --contact-cutoff
     and keeps the top --n-hotspots as the BoltzGen `binding:` list,
  4. selects how much of the target to show BoltzGen - by default ALL of it,
  5. writes binder.yaml, selection.csv and epitope_report.txt.

NO CROPPING, BY DEFAULT
-----------------------
--no-crop-below now defaults to 100000, so every chain of every target is kept whole. Only
targets 1 (EGFR, 609 res), 3 (GLP-1R, 384) and 4 (TfR1, 2x639) were ever cropped; the rest
were already under the old 300-residue threshold.

Cropping was there to save GPU time, and it cost more than it saved. The clearest case is
TfR1: it is an obligate disulfide-linked homodimer, and a radius crop around one epitope
keeps only part of the dimer interface. Refolding that is not merely approximate, it is
unphysical - the two protomers have nothing left holding them in register, so the folded
complex can be arbitrarily wrong, and every metric computed from it with it. The
unconstrained arms are worse again: they have no epitope to crop around, so BoltzGen is
free to pick a site anywhere on a surface that is partly an artefact of where we cut.

Set --no-crop-below 300 to restore the old behaviour if GPU time ever forces it back.

NUMBERING (settled). The target CIF is never modified on disk. Everything is selected with
BoltzGen's own `include: res_index`, and `binding:` uses the SAME numbering - verified in
boltzgen/data/parse/schema.py, where both resolve against the chain's offset in the whole
parsed file, independent of include_mask. See run/verify_specs.py for the details and the
one invariant that makes it safe (target.cif numbered 1..N per chain, no gaps).

usage:
  python make_epitope_targets.py --prep-dir ../targets/targets_out --out epitopes
  python make_epitope_targets.py ... --only t1_egfr_cetuximab t6_tnfr1_tnf
"""
import argparse
import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import gemmi
import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices

# --------------------------------------------------------------------------- epitope table
# ref_chain  : chain of the TARGET protein inside the reference complex
# partners   : chains of the binding partner in the reference complex
# tgt_chain  : chain of the target protein in targets_out/<target>/target.cif
# keep_chains: chains of target.cif to carry into the crop (None = all)
EPITOPES = [
    dict(name="t1_egfr_domIII_rim", track=1, kind="VHH", target="t1_egfr",
         ref="refstruct/6ARU.cif", ref_chain="A", partners=["B", "C"], tgt_chain="A",
         note="Cetuximab Fab epitope, EGFR domain III. Validated therapeutic epitope."),
    dict(name="t1_egfr_egf_site", track=1, kind="VHH", target="t1_egfr",
         ref="refstruct/cache/1IVO.cif", ref_chain="A", partners=["C"], tgt_chain="A",
         crop_mode="span",
         note="EGF / TGF-alpha ligand-binding cleft between domains I and III."),
    dict(name="t1_egfr_egf_site2", track=1, kind="VHH", target="t1_egfr",
         ref="refstruct/cache/1IVO.cif", ref_chain="A", partners=["C"], tgt_chain="A",
         crop_mode="span", patch=2,
         note="SECOND lobe of the EGF site. EGF bridges EGFR domains I and III, so its "
              "footprint spans 71 A - far beyond one VHH paratope (~30 A). t1_egfr_ligand "
              "takes the lobe around the top-contact residue; this arm takes the other, "
              "which still holds 35 interface residues. Both are genuine ligand-contact "
              "surfaces; neither alone blocks EGF the way the intact ligand engages."),
    dict(name="t1_egfr_domIII_distal", track=1, kind="VHH", target="t1_egfr",
         ref="refstruct/cache/3C09.cif", ref_chain="D", partners=["L", "H"], tgt_chain="A",
         crop_mode="span",
         note="Matuzumab Fab epitope on EGFR domain III, distinct from the cetuximab face."),
    dict(name="t2_tnf_receptor_rim", track=2, kind="VHH", target="t2_tnf",
         ref="refstruct/3WD5.cif", ref_chain="A", partners=["L", "H"], tgt_chain="A",
         note="Adalimumab Fab epitope on human TNF-alpha (98.7% id transfer)."),
    dict(name="t2_tnf_apex_lateral", track=2, kind="VHH", target="t2_tnf",
         ref="refstruct/4G3Y.cif", ref_chain="C", partners=["L", "H"], tgt_chain="A",
         note="Infliximab Fab epitope on human TNF-alpha (99.3% id transfer)."),
    dict(name="t2_tnf_groove_lateral", track=2, kind="VHH", target="t2_tnf",
         ref="refstruct/cache/21TW.cif", ref_chain="B", partners=["A"], tgt_chain="A",
         note="TNF30 VHH (ozoralizumab-derived) epitope. Best-supported TNF cluster "
              "(9 structures) and the only one validated by actual nanobodies."),
    dict(name="t2_tnf_receptor_groove", track=2, kind="VHH", target="t2_tnf",
         ref="refstruct/cache/3ALQ.cif", ref_chain="A", partners=["R", "V"], tgt_chain="A",
         note="TNFR2 (TNFRSF1B) binding groove - the site etanercept occupies, since "
              "etanercept is a TNFR2 ectodomain-Fc decoy receptor, not an antibody. "
              "TNFR1 (7KPB) uses the same groove, so this is the consensus receptor site "
              "and the functionally blocking epitope. Jaccard 0.39 vs our adalimumab arm "
              "and 0.07 vs infliximab/ozoralizumab: overlapping but not redundant."),
    dict(name="t2_tnf_apex", track=2, kind="VHH", target="t2_tnf",
         ref="refstruct/cache/5YOY.cif", ref_chain="B", partners=["D", "G"], tgt_chain="A",
         note="Golimumab Fv epitope. A 5-structure cluster also hit by llama VHH3 (5M2M) "
              "and shark VNAR C4 (9BN7), i.e. validated by single-domain binders, and not "
              "covered by any existing track-2 arm (Jaccard <=0.34 against all three)."),
    # ---- track 3: GLP-1R. Cropped to the EXTRACELLULAR DOMAIN on purpose. The full 384-
    # residue chain is a 7TM bundle whose transmembrane surface is lipid-facing in reality;
    # designing against it unconstrained would produce binders aimed at a surface that does
    # not exist in solution. Every arm here therefore targets the ECD.
    dict(name="t3_glp1r_ecd_orthosteric", track=3, kind="VHH", target="t3_glp_1r",
         ref="refstruct/cache/6X18.cif", ref_chain="R", partners=["P"], tgt_chain="R",
         restrict=[(1, 120)], crop_mode="span",
         note="ECD half of the orthosteric agonist groove - where the C-terminal helix of "
              "GLP-1, semaglutide, exenatide, tirzepatide and retatrutide all dock "
              "(16 structures). A binder here COMPETES with the agonist, so expect an "
              "antagonist; see the arm note on why agonism is not reachable for a VHH."),
    dict(name="t3_glp1r_ecd_distal", track=3, kind="VHH", target="t3_glp_1r",
         ref="refstruct/cache/6LN2.cif", ref_chain="A", partners=["B", "C"], tgt_chain="R",
         restrict=[(1, 120)], crop_mode="span",
         note="Fab7F38 epitope on the GLP-1R ECD (6LN2) - a separate ECD face from the "
              "peptide groove, proven bindable by an actual antibody. Does not compete "
              "with the agonist, so it is the arm with the least functional downside."),
    dict(name="t5_tl1a_receptor_groove", track=5, kind="minibinder", target="t5_tl1a",
         ref="refstruct/cache/3K51.cif", ref_chain="A", partners=["B"], tgt_chain="A",
         keep_chains=None,
         note="Receptor-binding groove of the TL1A trimer, from the DcR3 complex (3K51); "
              "3MI8 gives the identical site. DcR3 and DR3 (TNFRSF25) bind the same groove "
              "between adjacent protomers, as TNFR1 does on TNF. This is the ONLY site any "
              "solved TL1A complex shows - all 7 PDB entries, 2 interfaces, 1 cluster. "
              "Chain C forms the far wall of the groove (9/11 site residues within 12 A, vs "
              "2/11 for chain B). An earlier version kept only A+C for the 164 residues it "
              "saved, but TL1A is assayed as the trimer (brief: chains A, B, C) and chain B "
              "runs within 2.6 A of the A+C surface, so dropping it offered a face that does "
              "not exist. All three protomers, 492 residues."),
    dict(name="t4_tfr1_apical", track=4, kind="VHH", target="t4_tfr1",
         ref="refstruct/3KAS.cif", ref_chain="A", partners=["B"], tgt_chain="A",
         keep_chains=None, crop_mode="span",
         note="TfR1 apical domain (Machupo virus GP1 site). Does not overlap the "
              "transferrin site and is clear of all N-glycosylation sequons."),
    dict(name="t4_tfr1_transferrin", track=4, kind="VHH", target="t4_tfr1",
         ref="refstruct/cache/1SUV.cif", ref_chain="A", partners=["C", "E"], tgt_chain="A",
         keep_chains=None, crop_mode="span",
         note="The natural transferrin site on TfR1, from 1SUV (both transferrin lobes). "
              "NOT the same footprint as the HFE arm: HFE and transferrin are usually "
              "described as competing for one site, but measured against our HFE-derived "
              "arm the transferrin interfaces score Jaccard 0.34-0.48 (1SUV, 3S9L/M/N, "
              "6D03) while HFE interfaces score 0.58-0.65. Overlapping, clearly distinct. "
              "Note a transferrin-blocking binder would block iron uptake - irrelevant for "
              "a KD-scored track, but it is why the published TfR1 binders avoid this site."),
    dict(name="t4_tfr1_transferrin2", track=4, kind="VHH", target="t4_tfr1",
         ref="refstruct/cache/1SUV.cif", ref_chain="A", partners=["C", "E"], tgt_chain="A",
         keep_chains=None, crop_mode="radius", patch=2,
         note="SECOND lobe of the transferrin site. Transferrin is a two-lobe protein that "
              "wraps TfR1 over 52 A, so one paratope cannot cover it. t4_tfr1_transferrin "
              "takes the helical-domain lobe; this takes the remaining 21 interface "
              "residues near the TfR1 N-terminal region."),
    dict(name="t4_tfr1_hfe", track=4, kind="VHH", target="t4_tfr1",
         ref="refstruct/cache/1DE4.cif", ref_chain="C", partners=["A", "B"], tgt_chain="A",
         keep_chains=None, crop_mode="span",
         note="TfR1 helical domain, the HFE / transferrin site (10 structures). The crop "
              "keeps both protomers near the site: this epitope is 3-5 A from the second "
              "TfR1 chain, and the assayed construct (89-760, starting at the Cys89 "
              "dimerisation cysteine) is the disulfide-linked homodimer."),
    dict(name="t6_tnfr1_crd3", track=6, kind="VHH", target="t6_tnfr1",
         ref="refstruct/7KP7.cif", ref_chain="D", partners=["A", "B", "C"], tgt_chain="A",
         note="Full natural TNF-binding face of TNFR1, CRD2-CRD3 (99.2% id transfer)."),
    dict(name="t6_tnfr1_crd2", track=6, kind="VHH", target="t6_tnfr1",
         ref="refstruct/7KP7.cif", ref_chain="D", partners=["A", "B", "C"], tgt_chain="A",
         restrict=[(1, 62)],
         note="Membrane-distal half (CRD2) of the TNF-binding face. TNFR1 has only one "
              "well-supported site, so it is split into two overlapping sub-epitopes "
              "to diversify binding mode rather than invent a second site."),
    dict(name="t7_il7r_il7_site", track=7, kind="minibinder", target="t7_il_7r",
         ref="../targets/targets_out/raw/3DI3.cif", ref_chain="B", partners=["A"],
         tgt_chain="B",
         note="IL-7 cytokine-binding face of IL-7Ralpha, straight from the 3DI3 complex."),
    dict(name="t7_il7r_d2_distal", track=7, kind="minibinder", target="t7_il_7r",
         ref="refstruct/cache/6P67.cif", ref_chain="K", partners=["A", "B"], tgt_chain="B",
         note="Anti-IL-7R 2B8 Fab epitope, distinct from the cytokine site."),
    dict(name="t7_il7r_d1_distal", track=7, kind="minibinder", target="t7_il_7r",
         ref="refstruct/cache/6P50.cif", ref_chain="C", partners=["H", "L"], tgt_chain="B",
         note="Anti-IL-7R 4A10 Fab epitope. NB: chain C of 6P50 is a 90-residue fragment, "
              "so the transfer covers only part of the receptor."),
]

MINIBINDER_LEN = "55..95"     # competition range is 40-100; margin left on both sides

# Nanobody scaffolds shipped with BoltzGen. Predicted design length per scaffold, computed
# from (included residues - excluded + design_insertions), all inside the 100-150 aa window:
#   7eow(caplacizumab) 118-139 | 7xl0 112-131 | 8coh(gefurulimab) 116-137
#   8z8v(ozoralizumab) 109-128 | gontivimab 123-142 | isecarosmab 111-130
#   sonelokimab 114-133
SCAFFOLDS_ALL = ["7eow", "7xl0", "8coh", "gontivimab", "isecarosmab", "sonelokimab", "8z8v"]
# 8z8v IS ozoralizumab, an approved anti-TNF nanobody. Pairing its framework with the
# ozoralizumab epitope on track 2 is the closest a de novo design can get to "lightly
# editing a known binder", so it is dropped from every track-2 arm.
SCAFFOLDS_T2 = [x for x in SCAFFOLDS_ALL if x != "8z8v"]

# One unconstrained exploration arm per TRACK (not per epitope). For tracks 2/6/7 nothing
# was cropped, so the arm is genuinely unconstrained over the whole target; for tracks 1/4
# the full target is too big to be worth it, so the arm explores freely within a loose crop.
# One unconstrained arm per TARGET, named after the target alone - it has no epitope, so
# naming it after the arm whose structural context it borrows would be misleading.
# key = the arm supplying that context, value = the free arm's name.
FREE_ARMS = {"t1_egfr_domIII_rim": "t1_egfr_free",
             "t2_tnf_receptor_rim": "t2_tnf_free",
             "t3_glp1r_ecd_orthosteric": "t3_glp1r_free",
             "t4_tfr1_apical": "t4_tfr1_free",
             "t5_tl1a_receptor_groove": "t5_tl1a_free",
             "t6_tnfr1_crd3": "t6_tnfr1_free",
             "t7_il7r_il7_site": "t7_il7r_free"}
BACKBONE = {"N", "CA", "C", "O"}


# ------------------------------------------------------------------------------- utilities
def is_aa(res):
    info = gemmi.find_tabulated_residue(res.name)
    return info is not None and info.is_amino_acid()


def load(path):
    st = gemmi.read_structure(str(path))
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    st.remove_waters()
    return st


def chain_residues(st, name):
    ch = {c.name: c for c in st[0]}.get(name)
    if ch is None:
        raise SystemExit(f"chain {name!r} not found (have {[c.name for c in st[0]]})")
    return [r for r in ch if is_aa(r)]


def one_letter(residues):
    return gemmi.one_letter_code([r.name for r in residues]).upper()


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


# ------------------------------------------------------------------- interface + transfer
def contact_counts(st, tgt_chain, partner_chains, cutoff):
    """target residue auth id -> (n partner heavy atoms within cutoff, min distance)"""
    model = st[0]
    partner_atoms = [a.pos for c in model if c.name in partner_chains for r in c for a in r]
    if not partner_atoms:
        raise SystemExit(f"no atoms in partner chains {partner_chains}")
    ns = gemmi.NeighborSearch(st, 5.0).populate()
    counts, dmin = defaultdict(int), {}
    for res in chain_residues(st, tgt_chain):
        n, best = 0, 1e9
        for a in res:
            for p in partner_atoms:
                d = a.pos.dist(p)
                if d < cutoff:
                    n += 1
                    best = min(best, d)
        if n:
            counts[res.seqid.num] = n
            dmin[res.seqid.num] = round(best, 2)
    return counts, dmin


def transfer_map(ref_res, tgt_res):
    """ref auth id -> target auth id, by global alignment; also returns % identity."""
    rseq, tseq = one_letter(ref_res), one_letter(tgt_res)
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -11
    al.extend_gap_score = -1
    aln = next(iter(al.align(rseq, tseq)))
    ra, ta = aln.aligned
    m, ident, cols = {}, 0, 0
    for (rs, re_), (ts, _) in zip(ra, ta):
        for k in range(int(re_ - rs)):
            i, j = int(rs) + k, int(ts) + k
            m[ref_res[i].seqid.num] = tgt_res[j].seqid.num
            ident += rseq[i] == tseq[j]
            cols += 1
    return m, (ident / cols if cols else 0.0), cols


# ------------------------------------------------------------------------------- cropping
def crop(st_tgt, hotspot_ids, hot_chain, keep_chains, radius, no_crop_below,
         fill_gap=4, min_island=5, mode="radius"):
    """Return {chain_name: sorted[kept auth ids]}.

    mode 'radius': keep every residue within `radius` of a hotspot, tidy ragged edges.
    mode 'span'  : as above, then collapse to one contiguous stretch running from the first
                   to the last residue of the hotspot-bearing segments. Slightly larger,
                   but yields a single connected chain instead of loose fragments.

    The selection is computed once, on the chain carrying the epitope, and then applied
    UNCHANGED to every other copy of that chain in the assembly.

    All three multi-chain targets here - TNF, TL1A, TfR1 - are homo-oligomers whose chains
    have identical sequences. The other protomers are not binding partners to be selected
    by proximity; they are more of the same protein, and the assayed construct is the whole
    oligomer. Cropping them by distance from the epitope produced a shell of disconnected
    fragments that is not a structure anyone could point at, and made the spec depend on
    which face of the epitope happened to look at which protomer. Taking the same residue
    range from each chain instead crops the ASSEMBLY to a domain - both apical domains of
    the TfR1 dimer, say - which is a real sub-structure, symmetric, and trivial to read.
    """
    model = st_tgt[0]
    hot_atoms = [a.pos for r in chain_residues(st_tgt, hot_chain)
                 if r.seqid.num in hotspot_ids for a in r]
    res = [r for r in chain_residues(st_tgt, hot_chain)]
    allnums = [r.seqid.num for r in res]

    if len(res) <= no_crop_below or not hot_atoms:
        final = list(allnums)
    else:
        near = sorted({r.seqid.num for r in res
                       if any(a.pos.dist(p) < radius for a in r for p in hot_atoms)})
        if not near:
            return {}
        # fill short gaps, then drop short isolated islands
        present = set(near)
        filled = set(near)
        for i, n in enumerate(allnums):
            if n in present:
                continue
            prev = [x for x in allnums[:i] if x in present]
            nxt = [x for x in allnums[i + 1:] if x in present]
            if prev and nxt and (allnums.index(nxt[0]) - allnums.index(prev[-1])) <= fill_gap + 1:
                filled.add(n)
        segs, cur = [], []
        for n in allnums:
            if n in filled:
                cur.append(n)
            elif cur:
                segs.append(cur)
                cur = []
        if cur:
            segs.append(cur)
        final = [n for s in segs
                 if len(s) >= min_island or any(x in hotspot_ids for x in s)
                 for n in s]
        if mode == "span":
            hot_segs = [s for s in segs if any(x in hotspot_ids for x in s)]
            if hot_segs:
                lo, hi = min(s[0] for s in hot_segs), max(s[-1] for s in hot_segs)
                final = [n for n in allnums if lo <= n <= hi]
    if not final:
        return {}

    sel = sorted(final)
    kept = {}
    for ch in model:
        cres = [r for r in ch if is_aa(r)]
        if not cres:
            continue
        if keep_chains is not None and ch.name not in keep_chains:
            continue
        have = {r.seqid.num for r in cres}
        mine = [n for n in sel if n in have]
        if mine:
            kept[ch.name] = mine
    return kept


# Tags the COMMITTEE adds to each target construct (challenge brief, "Target tag").
# They are not ours and we cannot remove them, but they are attached at a known terminus of
# every copy of the chain, and a binder aimed next to one competes with a flexible, often
# charged peptide for the same space. KD is the ranking metric, so an epitope under a tag is
# systematically handicapped - for every team equally, which is exactly why our best designs
# should be aimed somewhere else.
TARGET_TAGS = {
    "t1_egfr":   ["C"],        # C-terminal His
    "t2_tnf":    ["C"],        # C-terminal His, on each of the three protomers
    "t3_glp_1r": ["N", "C"],   # N-terminal FLAG (DYKDDDDK, charged) AND C-terminal His
    "t4_tfr1":   ["N"],        # N-terminal His
    "t5_tl1a":   ["N"],        # N-terminal His, on each of the three protomers
    "t6_tnfr1":  ["C"],        # C-terminal His
    "t7_il_7r":  ["C"],        # C-terminal His
}


def tag_anchors(st_tgt, target):
    """CA positions of the residues the committee's tags hang off, on every chain."""
    out = []
    for end in TARGET_TAGS.get(target, []):
        for ch in st_tgt[0]:
            res = [r for r in ch if is_aa(r)]
            if res:
                out.append(ca_pos(res[0] if end == "N" else res[-1]))
    return out


def ca_pos(res):
    a = res.find_atom("CA", "*")
    return (a or res[0]).pos


def pick_hotspots(scored, st_tgt, tgt_chain, n_max, radius):
    """Choose a PARATOPE-SIZED hotspot set, and return the leftover patch.

    A natural ligand is a whole protein and wraps its receptor, so its interface can be far
    wider than anything one binder could touch: transferrin's footprint on TfR1 spans 52 A
    and EGF's on EGFR spans 71 A, against roughly 25-30 A for a VHH paratope. Handing all of
    that to `binding:` asks BoltzGen for a binder that cannot exist, and it will either
    ignore most of the request or straddle the site badly.

    So: seed on the residue with the most partner contacts, keep the best residues within
    `radius` of that seed, and hand back whatever is left over so the caller can make a
    SECOND arm from the other lobe instead of silently discarding it.
    """
    by_num = {r.seqid.num: r for r in chain_residues(st_tgt, tgt_chain)}
    ranked = [x for x in scored if x[2] in by_num]
    if not ranked:
        return [], []
    seed = ranked[0][2]
    sp = ca_pos(by_num[seed])
    near, far = [], []
    for x in ranked:
        (near if ca_pos(by_num[x[2]]).dist(sp) <= radius else far).append(x)
    primary = sorted(x[2] for x in near[:n_max])
    return primary, far


# Oligomeric state of the ASSAYED construct, from the challenge brief's residue range.
# This matters because every target.cif here is a biological assembly, and any chain an arm
# leaves out of its include: selection is still present in the protein the committee will
# titrate. A hotspot buried under an omitted protomer is a site that does not exist.
OLIGOMER = {
    "t2_tnf":    "homotrimer",
    "t4_tfr1":   "disulfide-linked homodimer (Cys89/Cys98; the assayed construct starts "
                 "at 89, so both cysteines are present and the dimer is obligate)",
    "t5_tl1a":   "homotrimer",
}


VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "H": 1.20}
PROBE = 1.4


def _sphere(n=92):
    """n roughly-even points on the unit sphere (golden spiral)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


def _atom_arrays(residues):
    pos, rad, owner = [], [], []
    for key, r in residues:
        for a in r:
            pos.append([a.pos.x, a.pos.y, a.pos.z])
            rad.append(VDW.get(a.element.name.upper()[:1], 1.70))
            owner.append(key)
    return np.array(pos, float).reshape(-1, 3), np.array(rad, float), owner


def _sasa(target_residues, context_residues, n_points=92):
    """Shrake-Rupley SASA per residue of `target_residues`, occluded by `context_residues`
    (which must include the target residues themselves)."""
    tp, tr, towner = _atom_arrays(target_residues)
    cp, cr, _ = _atom_arrays(context_residues)
    sphere = _sphere(n_points)
    out = defaultdict(float)
    if len(tp) == 0:
        return out
    reach = cr.max() + tr.max() + 2 * PROBE
    for i in range(len(tp)):
        ri = tr[i] + PROBE
        d = np.linalg.norm(cp - tp[i], axis=1)
        sel = (d < reach) & (d > 1e-6)
        pts = tp[i] + ri * sphere
        if sel.any():
            dist = np.linalg.norm(pts[:, None, :] - cp[None, sel, :], axis=2)
            free = (dist >= (cr[sel] + PROBE)[None, :]).all(axis=1)
        else:
            free = np.ones(len(pts), bool)
        out[towner[i]] += 4 * np.pi * ri * ri * free.mean()
    return out


def oligomer_burial(st_tgt, kept, hotspots, tgt_chain, cutoff=8.0):
    """Residues of the include: selection that an OMITTED chain sits on top of.

    `kept` is what include: will select. Anything in the CIF outside it is invisible to
    BoltzGen but very much present in the assay, so an included residue with omitted-chain
    atoms this close is offering a surface that is buried in the real protein.

    This deliberately checks the WHOLE selection, not just the hotspots. An unconstrained
    arm has no hotspots at all and is precisely the case where BoltzGen is free to pick the
    buried face; and even on a directed arm, 'span' cropping extends the selection well past
    the hotspot neighbourhood. Checking hotspots alone passed TfR1's apical arm while 60
    residues of the second protomer sat within 12 A of its included surface.

    Returns (chain, resnum, distance) triples, worst first.
    """
    kept_set = {(c, n) for c, v in kept.items() for n in v}
    inc, omit = [], []
    for ch in st_tgt[0]:
        for r in ch:
            if not is_aa(r):
                continue
            (inc if (ch.name, r.seqid.num) in kept_set else omit).append(
                ((ch.name, r.seqid.num), r))
    if not omit or not inc:
        return []
    # Distance alone cannot answer this. Any crop of a globular domain has a 3D boundary
    # where omitted residues sit in van der Waals contact with kept ones - that is the crop
    # working, not occlusion. What matters is whether the omitted material COVERS surface
    # the binder would otherwise reach, so compare solvent-accessible area with and without
    # it and keep the residues that actually lose exposure.
    free = _sasa(inc, inc)
    withall = _sasa(inc, inc + omit)
    out = []
    for key, a0 in free.items():
        lost = a0 - withall.get(key, 0.0)
        if a0 > 1.0 and lost >= cutoff and lost / a0 >= 0.25:
            out.append((key[0], key[1], round(lost, 1)))
    out.sort(key=lambda x: -x[2])
    return out


def patch_diameter(residues, st_tgt, tgt_chain):
    by_num = {r.seqid.num: r for r in chain_residues(st_tgt, tgt_chain)}
    pts = [ca_pos(by_num[n]) for n in residues if n in by_num]
    return max((p.dist(q) for i, p in enumerate(pts) for q in pts[i + 1:]), default=0.0)


def stage_target(prep_dir, target, out_root):
    """Copy the UNMODIFIED target.cif into epitopes/_targets/ once, and return the path an
    arm's YAML should use to reach it.

    Nothing is ever cropped on disk. Cropping is expressed as an `include: res_index:`
    selection against this file, which BoltzGen applies itself. Three reasons:
      * target.cif is numbered 1..N per chain, so label_seq_id == the index we write. Cutting
        a CIF ourselves left label_seq_id starting at 70 or 310 with gaps, and every
        res_index in the YAML then silently pointed at the wrong residue.
      * ESMFold2 scoring keeps the FULL source sequence for ESMC encoding when the selection
        is done in the spec ("spatial selection retains the full source sequence for ESMC",
        docs/esmfold2.md). Handing it a pre-cut 190-residue fragment instead tells it that
        fragment is the whole protein - and ESMFold2 ipSAE is the competition's metric.
      * BoltzGen records `source_context` so results map back to the original numbering
        without our own crop_map.
    """
    dst_dir = Path(out_root) / "_targets"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{target}.cif"
    if not dst.exists():
        shutil.copy(Path(prep_dir) / target / "target.cif", dst)
    return f"../_targets/{target}.cif"


# ------------------------------------------------------------------------------ yaml write
def write_yaml(spec, path, tgt_chain, kept, hotspots, scaffolds, target_rel,
               full_sizes, unconstrained=False):
    """Write a complete, runnable BoltzGen spec against the UNMODIFIED target.cif.

    Every res_index here is a target.cif index, which for these files equals label_seq_id
    because prep_targets.py numbered them 1..N per chain with no gaps. There is no second
    numbering space to get wrong.

    A chain that is kept whole gets a bare `- chain: id:` with no res_index. A chain that is
    cropped gets `res_index:` listing the retained stretch; BoltzGen does the cropping.
    """
    hot = ranges(hotspots)
    chains = sorted(kept)
    L = []
    L.append(f"# {spec['name']}  (track {spec['track']}, {spec['kind']})"
             + ("  [UNCONSTRAINED]" if unconstrained else ""))
    L.append(f"# {spec['note']}")
    if not unconstrained:
        L.append(f"# epitope from {spec['ref']} chain {spec['ref_chain']} "
                 f"vs partner chain(s) {','.join(spec['partners'])}")
    L.append("#")
    n_sel = sum(len(v) for v in kept.values())
    n_all = sum(full_sizes.get(c, 0) for c in kept)
    if n_sel >= n_all:
        L.append("# WHOLE TARGET. Every chain is included in full - nothing is cropped, on")
        L.append("# disk or in the include: below. A partial target makes refolding solve a")
        L.append("# different problem from the one the assay measures, and on an oligomer it")
        L.append("# removes the interface that holds the protomers in register.")
    else:
        L.append(f"# PARTIAL TARGET: {n_sel} of {n_all} residues. The CIF is NOT cut on disk;")
        L.append("# the crop is the include: res_index: selection below, applied by BoltzGen.")
        L.append("# Re-run make_epitope_targets.py without --no-crop-below to get all of it.")
    L.append("# Every res_index is a target.cif index (== label_seq_id; target.cif is")
    L.append("# numbered 1..N per chain, no gaps), and binding: uses that SAME numbering -")
    L.append("# confirmed in boltzgen/data/parse/schema.py, not assumed.")
    if not unconstrained:
        L.append(f"# hotspots: {hot}")
    L.append("# selection.csv maps target_cif_index <-> uniprot_pos and flags the epitope.")
    L.append("")
    L.append("entities:")
    if spec["kind"] == "minibinder":
        L.append("  - protein:")
        L.append("      id: X")
        L.append(f"      sequence: {MINIBINDER_LEN}   # competition range 40-100 aa")
    L.append("  - file:")
    L.append(f"      path: {target_rel}")
    L.append("      include:")
    for c in chains:
        L.append("        - chain:")
        L.append(f"            id: {c}")
        if len(kept[c]) < full_sizes.get(c, len(kept[c])):
            L.append(f"            res_index: {ranges(kept[c])}"
                     f"   # {len(kept[c])} of {full_sizes[c]} residues")
    if not unconstrained:
        L.append("      binding_types:")
        L.append("        - chain:")
        L.append(f"            id: {tgt_chain}")
        L.append(f"            binding: {hot}")
    if spec["kind"] == "VHH":
        L.append("")
        L.append("  # nanobody scaffolds: BoltzGen samples among these and designs the CDRs.")
        L.append("  # Predicted output lengths are all inside the 100-150 aa VHH window.")
        L.append("  - file:")
        L.append("      path:")
        for s in scaffolds:
            L.append(f"        - ../../scaffolds/{s}.yaml")
    Path(path).write_text("\n".join(L) + "\n")


# ----------------------------------------------------------------------------------- main
def build(spec, a):
    here = Path(__file__).parent
    out = Path(a.out) / spec["name"]
    out.mkdir(parents=True, exist_ok=True)

    ref_path = (here / spec["ref"]).resolve()
    tgt_dir = (Path(a.prep_dir) / spec["target"]).resolve()
    st_ref, st_tgt = load(ref_path), load(tgt_dir / "target.cif")

    ref_res = chain_residues(st_ref, spec["ref_chain"])
    tgt_res = chain_residues(st_tgt, spec["tgt_chain"])
    r2t, ident, cols = transfer_map(ref_res, tgt_res)

    counts, dmin = contact_counts(st_ref, spec["ref_chain"], spec["partners"], a.contact_cutoff)
    scored = []
    for auth, n in counts.items():
        if auth in r2t:
            scored.append((n, dmin[auth], r2t[auth], auth))
    scored.sort(key=lambda x: (-x[0], x[1]))
    if spec.get("restrict"):
        allowed = set()
        for lo, hi in spec["restrict"]:
            allowed |= set(range(lo, hi + 1))
        scored = [x for x in scored if x[2] in allowed]
        if not scored:
            raise SystemExit(f"{spec['name']}: restrict={spec['restrict']} left no epitope")
    epitope_all = sorted(x[2] for x in scored)

    # drop interface residues sitting under a committee tag before choosing hotspots
    anchors = tag_anchors(st_tgt, spec["target"])
    tag_drop = []
    if anchors and not spec.get("ignore_tags"):
        by_num = {r.seqid.num: r for r in chain_residues(st_tgt, spec["tgt_chain"])}
        keep = []
        for x in scored:
            r = by_num.get(x[2])
            d = min((ca_pos(r).dist(p) for p in anchors), default=1e9) if r else 1e9
            (keep if d > a.tag_clearance else tag_drop).append(x)
        if not keep:
            raise SystemExit(f"{spec['name']}: every interface residue is within "
                             f"{a.tag_clearance} A of a target tag - this site is unusable")
        scored = keep
    hotspots, leftover = pick_hotspots(scored, st_tgt, spec["tgt_chain"],
                                       a.n_hotspots, a.hotspot_radius)
    if spec.get("patch") == 2:            # this arm IS the leftover lobe of another site
        if not leftover:
            raise SystemExit(f"{spec['name']}: no second patch at this site")
        hotspots, leftover = pick_hotspots(leftover, st_tgt, spec["tgt_chain"],
                                           a.n_hotspots, a.hotspot_radius)
    diam = patch_diameter(hotspots, st_tgt, spec["tgt_chain"])
    by_num2 = {r.seqid.num: r for r in chain_residues(st_tgt, spec["tgt_chain"])}
    tag_dist = min((ca_pos(by_num2[h]).dist(p) for h in hotspots if h in by_num2
                    for p in anchors), default=float("inf"))

    # glycosylation sequons on the target chain
    tseq = one_letter(tgt_res)
    tnum = [r.seqid.num for r in tgt_res]
    import re as _re
    sequons = [tnum[m.start()] for m in _re.finditer(r"(?=N[^P][ST])", tseq)]
    clash = [s for s in sequons if any(abs(s - h) <= 2 for h in hotspots)]

    # Narrowing the hotspots to one paratope also narrows the crop, and a 48-residue
    # fragment is not a target: the binder has nothing to pack against and the fragment
    # would not hold its fold in isolation. Grow the radius until enough context is kept.
    mode = spec.get("crop_mode", a.crop_mode)
    radius = a.crop_radius
    while True:
        kept = crop(st_tgt, set(hotspots), spec["tgt_chain"], spec.get("keep_chains"),
                    radius, a.no_crop_below, mode=mode)
        n_kept = sum(len(v) for v in kept.values())
        # The floor is about the TARGET chain holding its fold and giving the binder
        # something to pack against. Counting a neighbouring protomer's contribution here
        # would let a 60-residue sliver of the target pass because the partner padded the
        # total - which is how the first version of the TfR1 dimer fix broke these arms.
        n_tgt = len(kept.get(spec["tgt_chain"], ()))
        full_n = len([r for r in chain_residues(st_tgt, spec["tgt_chain"])])
        if n_tgt >= min(a.min_crop, full_n) or radius >= 40:
            break
        radius += 4.0
    if radius > a.crop_radius:
        print(f"  (crop radius grown {a.crop_radius:.0f} -> {radius:.0f} A to keep "
              f"{n_tgt} target residues ({n_kept} total) of context)")
    sizes = {c: len(v) for c, v in kept.items()}
    target_rel = stage_target(a.prep_dir, spec["target"], a.out)

    rows = []
    rmap = {}
    with open(tgt_dir / "residue_map.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rmap[(r["chain"], int(r["new_index"]))] = (r["uniprot_pos"], r["resname"])
    cset = {x[2]: (x[0], x[1]) for x in scored}
    for cname in sorted(kept):
        for auth in kept[cname]:
            up, rn = rmap.get((cname, auth), ("", ""))
            n, d = cset.get(auth, ("", "")) if cname == spec["tgt_chain"] else ("", "")
            rows.append(dict(chain=cname, target_cif_index=auth,
                             uniprot_pos=up, resname=rn,
                             is_epitope=int(cname == spec["tgt_chain"] and auth in epitope_all),
                             is_hotspot=int(cname == spec["tgt_chain"] and auth in hotspots),
                             n_partner_atoms=n, min_dist=d))
    with open(out / "selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    orig_sizes = {c.name: len([r for r in c if is_aa(r)]) for c in st_tgt[0]}
    kept_set = {(c, n) for c, v in kept.items() for n in v}
    dropped = [h for h in hotspots if (spec["tgt_chain"], h) not in kept_set]
    buried = oligomer_burial(st_tgt, kept, hotspots, spec["tgt_chain"],
                             a.oligomer_buried_sasa)
    # Two different failures hide behind "something is missing", and only one is a bug.
    #
    # Cropping a chain by SEQUENCE always creates some fake surface at the cut; that is
    # unavoidable and harmless as long as it is not where the binder goes. Dropping a whole
    # CHAIN is more serious, because the brief names the chains of each assayed construct -
    # but it is only a real problem if that chain would have covered surface the binder can
    # reach. TfR1's apical epitope is 37.7 A from the second protomer, further than a VHH
    # can stretch from its paratope, so leaving B out of that one arm costs nothing. The
    # test below is therefore proximity to the epitope, not mere absence.
    missing_chains = sorted({c.name for c in st_tgt[0]
                             if any(is_aa(r) for r in c)} - set(kept))
    by_num_h = {r.seqid.num: r for r in chain_residues(st_tgt, spec["tgt_chain"])}
    hot_pos = [ca_pos(by_num_h[h]) for h in hotspots if h in by_num_h]
    all_res = {(c.name, r.seqid.num): r for c in st_tgt[0] for r in c if is_aa(r)}
    near_buried = []
    for cn, num, area in buried:
        r = all_res.get((cn, num))
        if r is None:
            continue
        d = min((ca_pos(r).dist(p) for p in hot_pos), default=0.0)
        if not hot_pos or d <= a.fake_surface_reach:
            near_buried.append((cn, num, area, round(d, 1)))
    scaffolds = SCAFFOLDS_T2 if spec["track"] == 2 else SCAFFOLDS_ALL
    write_yaml(spec, out / "binder.yaml", spec["tgt_chain"], kept, hotspots,
               scaffolds, target_rel, orig_sizes)
    if a.unconstrained and spec["name"] in FREE_ARMS:
        uout = Path(a.out) / FREE_ARMS[spec["name"]]
        uout.mkdir(parents=True, exist_ok=True)
        shutil.copy(out / "selection.csv", uout / "selection.csv")
        ufree = dict(spec)
        ufree["name"] = FREE_ARMS[spec["name"]]
        whole = sum(len(v) for v in kept.values()) >= sum(orig_sizes.get(c, 0) for c in kept)
        ufree["note"] = (
            "UNCONSTRAINED exploration arm for this target: no binding_types, so BoltzGen "
            "picks the site itself, anywhere on the target."
            + ("" if whole else
               " It borrows the include: selection of " + spec["name"] + " purely for "
               "structural context and target size; it is not aimed at that epitope, and "
               "note that BoltzGen can only choose among the sites that selection leaves "
               "visible."))
        write_yaml(ufree, uout / "binder.yaml", spec["tgt_chain"], kept, hotspots,
                   scaffolds, target_rel, orig_sizes, unconstrained=True)

    rep = [
        f"{spec['name']}   track {spec['track']}   {spec['kind']}",
        f"{spec['note']}",
        "",
        f"reference      : {spec['ref']} chain {spec['ref_chain']} "
        f"vs {','.join(spec['partners'])}",
        f"transfer       : {cols} aligned columns, {ident:.1%} identity to target.cif "
        f"chain {spec['tgt_chain']}",
        f"interface      : {len(epitope_all)} residues within {a.contact_cutoff} A",
        f"hotspots       : top {len(hotspots)} by partner-atom contacts, "
        f"{diam:.0f} A across (paratope limit ~30 A)"
        + (f"; {len(leftover)} further interface residues lie outside "
           f"{a.hotspot_radius} A of the seed - a second patch" if len(leftover) >= 6 else ""),
        f"                 {ranges(hotspots)}",
        f"include        : {sizes} of {orig_sizes}"
        f"   ({sum(sizes.values())} of {sum(orig_sizes.values())} residues selected)",
        f"target tag     : {'+'.join(TARGET_TAGS.get(spec['target'], [])) or 'none'}-terminal; "
        f"nearest hotspot {tag_dist:.0f} A from an anchor"
        + (f"; {len(tag_drop)} interface residues dropped as tag-occluded" if tag_drop else ""),
        f"N-glyc sequons : {sequons}",
        f"  near hotspots: {clash if clash else 'none'}",
        f"assembly       : {OLIGOMER.get(spec['target'], 'monomer')}; "
        f"chains in the CIF {sorted(c.name for c in st_tgt[0] if any(is_aa(r) for r in c))}, "
        f"chains included {sorted(kept)}",
        f"fake surface   : {len(buried)} included residue(s) lose >={a.oligomer_buried_sasa} "
        f"A^2 of solvent-accessible area to omitted structure"
        + (f", worst {buried[0][0]}{buried[0][1]} at {buried[0][2]} A^2" if buried else "")
        + (f"; {len(near_buried)} of them within {a.fake_surface_reach} A of a hotspot"
           if hot_pos else "; NO hotspots on this arm, so all of it is reachable"),
    ]
    if dropped:
        rep.append(f"WARNING: hotspots outside the include selection: {dropped}")
    if missing_chains and near_buried:
        rep.append(f"WARNING: chain(s) {missing_chains} of this assembly are not included "
                   "at all, and omitted structure covers surface within "
                   f"{a.fake_surface_reach} A of this epitope. That is a face of the real "
                   "molecule BoltzGen cannot see, at a place the binder can reach. Set "
                   "keep_chains=None.")
    elif missing_chains:
        rep.append(f"note: chain(s) {missing_chains} are not included, but nothing they "
                   f"cover lies within {a.fake_surface_reach} A of this epitope, so a "
                   "binder at this site cannot reach them.")
    if near_buried:
        rep.append(f"NOTE: {len(near_buried)} residues within reach of this epitope are "
                   "exposed only because the crop cut the chain - in the intact target "
                   "they are covered. Cropping by sequence always does this; it matters "
                   "only if a design drifts onto that surface, so check the top designs' "
                   f"contacts against: {near_buried[:6]}")
    rep.append("")
    rep.append("ranked epitope residues (target.cif numbering):")
    rep.append(f"  {'idx':>5} {'uniprot':>8} {'res':>4} {'contacts':>9} {'dmin':>6}  hotspot")
    for n, d, tnum_, _ in scored:
        up, rn = rmap.get((spec["tgt_chain"], tnum_), ("", ""))
        rep.append(f"  {tnum_:>5} {up:>8} {rn:>4} {n:>9} {d:>6}  "
                   f"{'*' if tnum_ in hotspots else ''}")
    (out / "epitope_report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep[:12]))
    print(f"  -> {out}\n")
    return dict(name=spec["name"], track=spec["track"], kind=spec["kind"],
                identity=round(ident, 3), n_interface=len(epitope_all),
                n_hotspots=len(hotspots), hotspot_diameter=round(diam, 1),
                tag_dist=round(tag_dist, 1), n_tag_dropped=len(tag_drop),
                n_leftover=len(leftover), residues_before=sum(orig_sizes.values()),
                residues_after=sum(sizes.values()), glyc_near_hotspot=len(clash),
                n_buried_by_omitted=len(buried),
                n_fake_surface_near_epitope=len(near_buried),
                missing_chains=",".join(missing_chains))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep-dir", default="../targets/targets_out")
    ap.add_argument("--out", default="epitopes")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--contact-cutoff", type=float, default=5.0)
    ap.add_argument("--n-hotspots", type=int, default=15)
    ap.add_argument("--tag-clearance", type=float, default=18.0,
                    help="exclude interface residues within this of a committee tag anchor")
    ap.add_argument("--fake-surface-reach", type=float, default=15.0,
                    help="how far from a hotspot crop-exposed surface still matters; "
                         "roughly the radius a paratope can wander")
    ap.add_argument("--oligomer-buried-sasa", type=float, default=10.0,
                    help="flag an included residue that loses at least this many A^2 of "
                         "solvent-accessible surface (and >=25%% of its area) to a chain "
                         "the arm omits: that surface is buried in the assayed assembly")
    ap.add_argument("--hotspot-radius", type=float, default=15.0,
                    help="hotspots must lie within this of the top-contact residue, so the "
                         "requested site stays inside one paratope (~30 A across)")
    ap.add_argument("--crop-radius", type=float, default=18.0)
    ap.add_argument("--min-crop", type=int, default=130,
                    help="grow the crop radius until at least this many target residues are "
                         "kept; a binder needs surrounding structure to pack against")
    ap.add_argument("--unconstrained", action="store_true",
                    help="also emit a no-binding_types exploration arm per epitope")
    ap.add_argument("--crop-mode", choices=["radius", "span"], default="radius")
    ap.add_argument("--no-crop-below", type=int, default=100000,
                    help="chains with at most this many residues are kept whole. The "
                         "default keeps EVERY target whole; pass a smaller value (300 was "
                         "the old default) to crop the big ones again")
    a = ap.parse_args()

    specs = EPITOPES if not a.only else [s for s in EPITOPES if s["name"] in a.only]
    if not specs:
        raise SystemExit(f"no epitopes matched {a.only}; "
                         f"have {[s['name'] for s in EPITOPES]}")
    summary = [build(s, a) for s in specs]
    with open(Path(a.out) / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"{len(summary)} epitope targets -> {Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
