#!/usr/bin/env python3
"""
novelty_check.py - check designs against the Changjiang Cup 2026 format and novelty rules (section 4).

Rules implemented (each design is judged against known binders for the SAME target):
  * Format: minibinder 40-100 aa, VHH 100-150 aa; the 20 standard amino acids only; no tags,
    signal peptide, Fc or other fusion in the submitted sequence.
  * Duplicate: covers >90% of an earlier sequence and is 100% identical (for VHHs only the CDRs
    are compared). Checked inside your own submission here; across teams you cannot check, so
    submit early (the first valid submission keeps a molecule).
  * Minibinder: identity to a known minibinder must be <=70% when the aligned region covers >=80%
    of the full length.
  * VHH: CDRs are defined with ANARCII using IMGT numbering; identity to a known VHH's CDRs must
    be <=70% when the aligned region covers >=80% of the CDR regions.

The rules do not say exactly how "identity" and "covers" are computed, so every design is scored
under several plausible definitions and judged by the worst one:
  * 'sum'    : align CDR1, CDR2, CDR3 separately and pool matches and lengths.
  * 'concat' : align the concatenated CDR1+CDR2+CDR3 as a single string.
  Identity = identical / aligned columns (gaps excluded, the more generous-to-the-reference reading);
  coverage = aligned span over the design's CDRs OR the reference's CDRs, whichever is larger.
Status: FAIL (violates the rule), NEAR (identity >= --near, default 0.60, with coverage >= 0.8),
INVALID (format problem), DUP (duplicate of an earlier design of yours), UNCHECKED (no reference
sequences were supplied for the track), PASS. Because local alignments drop mismatched ends, a FAIL
can be borderline: the notes also give the identity counted over the longer sequence.

WHAT YOU MUST SUPPLY: reference sets. The organizers' reference set is not public, so `fetch-refs`
collects what it can from the PDB. `build_refs.py sabdab` adds the whole SAbDab single-domain
set as refs/shared_vhh_sabdab.fasta, and `build_refs.py pdb` adds named non-antibody binders.
Still missing: PLAbDab-nano, Proteinbase (Adaptyv designs), literature and patent sequences.
A PASS here is only as good as the reference set; keep a safety margin.

Reference files are of two classes. refs/track<N>*.fasta are TARGET-SCOPED and can produce a
FAIL - that is the rule. refs/shared_<kind>*.fasta are CROSS-TARGET and only ever annotate,
because the rule judges a design against known binders for the same target and half of all real
nanobodies exceed 70% CDR identity to *something* in SAbDab.

SUBCOMMANDS
  selftest    unit tests of the alignment logic (no ANARCII needed)
  fetch-refs  best-effort download of known binders per target from the RCSB PDB (needs internet)
  check       the novelty/format report

designs.csv columns: track,design_id,sequence
Reference FASTA files: refs/track<N>*.fasta  (any header; one or several files per track)
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

# target names include CJK and Greek (TNF-alpha, IL-7Ralpha); a cp1252 console
# otherwise kills the run mid-way through writing reference files.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
TRACK_TYPE = {1: "VHH", 2: "VHH", 3: "VHH", 4: "VHH", 5: "minibinder", 6: "VHH", 7: "minibinder"}
LENGTH_RANGE = {"VHH": (100, 150), "minibinder": (40, 100)}
IMGT_CDR = {"CDR1": (27, 38), "CDR2": (56, 65), "CDR3": (105, 117)}
TAG_MOTIFS = {
    "His-tag": r"H{6,}", "FLAG-tag": r"DYKDDDDK", "Myc-tag": r"EQKLISEEDL", "HA-tag": r"YPYDVPDYA",
    "Strep-tag": r"WSHPQFEK", "TEV site": r"ENLYFQ[GS]", "thrombin site": r"LVPRGS",
    "(GGGGS)n linker": r"(GGGGS){2,}", "V5-tag": r"GKPIPNPLLGLDST",
}


# ======================================================================== alignment logic
_ALIGNER = None


def _aligner():
    global _ALIGNER
    if _ALIGNER is None:
        from Bio import Align
        from Bio.Align import substitution_matrices
        al = Align.PairwiseAligner()
        al.mode = "local"
        al.substitution_matrix = substitution_matrices.load("BLOSUM62")
        al.open_gap_score = -10
        al.extend_gap_score = -1
        _ALIGNER = al
    return _ALIGNER


def local_stats(a, b):
    """(matches, aligned_columns, span_in_a, span_in_b) for the best local alignment of a and b."""
    if not a or not b:
        return 0, 0, 0, 0
    try:
        aln = next(iter(_aligner().align(a, b)))
    except StopIteration:          # no positive-scoring local alignment at all
        return 0, 0, 0, 0
    ta, tb = aln.aligned
    if len(ta) == 0:
        return 0, 0, 0, 0
    cols = sum(int(e - s) for s, e in ta)
    matches = sum(a[int(s) + k] == b[int(t) + k] for (s, e), (t, _) in zip(ta, tb) for k in range(int(e - s)))
    return matches, cols, int(ta[-1][1] - ta[0][0]), int(tb[-1][1] - tb[0][0])


def longest_block(a, b):
    """Longest ungapped block of the best local alignment, and its identity.

    Used to recognise a chain that CONTAINS a piece of the target rather than being the
    target. The fraction-based test cannot: PDB 8S1M is a 145-residue GABARAP fusion
    carrying EGFR 1076-1099, so it matches the target protein over only 24 residues - 17%
    of the chain, far under any sensible fraction threshold - yet it is a fragment of the
    target, not a binder of it. A long, near-exact block is the signature of a fusion
    construct or an expression-tagged fragment.
    """
    if not a or not b:
        return 0, 0.0
    try:
        aln = next(iter(_aligner().align(a, b)))
    except StopIteration:
        return 0, 0.0
    best = (0, 0.0)
    for (s, e), (u, _) in zip(*aln.aligned):
        n = int(e - s)
        if n > best[0]:
            m = sum(a[int(s) + k] == b[int(u) + k] for k in range(n))
            best = (n, m / n)
    return best


def kmers(s, k=2):
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def compare(q_parts, r_parts):
    """Compare two designs given as lists of strings (CDR1..3, or [full sequence]).
    Returns dict with identity/coverage under both definitions and the verdict inputs."""
    out = {}
    # definition 1: pooled per-part alignments
    m = c = sq = sr = lq = lr = 0
    for qa, ra in zip(q_parts, r_parts):
        mm, cc, aq, ar = local_stats(qa, ra)
        m, c, sq, sr = m + mm, c + cc, sq + aq, sr + ar
        lq, lr = lq + len(qa), lr + len(ra)
    out["sum"] = (m / c if c else 0.0, max(sq / lq if lq else 0, sr / lr if lr else 0), lq, lr,
                  m / max(lq, lr, 1))
    # definition 2: concatenated string
    if len(q_parts) > 1:
        qa, ra = "".join(q_parts), "".join(r_parts)
        mm, cc, aq, ar = local_stats(qa, ra)
        out["concat"] = (mm / cc if cc else 0.0, max(aq / len(qa), ar / len(ra)), len(qa), len(ra),
                         mm / max(len(qa), len(ra), 1))
    return out


def worst_case(cmp, max_identity, min_coverage):
    """Pick the definition with the highest identity among those meeting the coverage rule.
    Returns (definition, identity, coverage, meets_coverage_rule, global_like_identity)."""
    best = None
    for name, vals in cmp.items():
        ident, cov = vals[0], vals[1]
        if cov >= min_coverage and (best is None or ident > best[1]):
            best = (name, ident, cov, vals[4])
    if best is None:   # nothing reaches the coverage rule: report the best identity anyway
        name = max(cmp, key=lambda n: cmp[n][0])
        return name, cmp[name][0], cmp[name][1], False, cmp[name][4]
    return best[0], best[1], best[2], True, best[3]


# ================================================================================= ANARCII
_ANARCII = None


def imgt_regions(seqs):
    """Number VHH/antibody heavy domains with ANARCII (IMGT) and return, per sequence, a dict
    {'CDR1','CDR2','CDR3','C23','W41','C104','chain'} or None if it cannot be numbered."""
    global _ANARCII
    from anarcii import Anarcii
    if _ANARCII is None:
        _ANARCII = Anarcii(seq_type="antibody", mode="accuracy", cpu=True, verbose=False)
    results = _ANARCII.number(list(seqs))
    out = {}
    for i, s in enumerate(seqs):
        out[s] = _parse_anarcii_entry(results, i, s)
    return out


def _parse_anarcii_entry(results, i, seq):
    """Turn one ANARCII result into IMGT CDR strings. ANARCII returns a dict keyed 'Sequence 1',
    'Sequence 2', ... in input order, each value holding 'numbering' = [((pos, icode), aa), ...]."""
    entry = list(results.values())[i] if isinstance(results, dict) else results[i]
    if not isinstance(entry, dict) or not entry.get("numbering") or entry.get("error"):
        return None
    chain = entry.get("chain_type")
    if chain != "H":                       # heavy-chain variable domain (VH / VHH) only
        return None
    regions = {k: "" for k in IMGT_CDR}
    resid = {}
    for (pos, ins), aa in entry["numbering"]:
        if aa == "-":
            continue
        resid[(int(pos), str(ins).strip())] = aa
        for name, (lo, hi) in IMGT_CDR.items():
            if lo <= int(pos) <= hi:
                regions[name] += aa           # list order is kept: IMGT CDR3 insertions are not monotonic
    regions["C23"] = resid.get((23, ""), "")
    regions["W41"] = resid.get((41, ""), "")
    regions["C104"] = resid.get((104, ""), "")
    regions["chain"] = chain
    return regions


# ============================================================================== I/O helpers
def parse_track(s):
    m = re.search(r"\d+", str(s))
    if not m or not 1 <= int(m.group()) <= 7:
        raise ValueError(f"cannot read a track number 1-7 from {s!r}")
    return int(m.group())


def read_designs(path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append({"track": parse_track(r["track"]), "design_id": r["design_id"].strip(),
                         "sequence": re.sub(r"\s+", "", r["sequence"]).upper()})
    return rows


def read_fasta(path):
    recs, name, seq = [], None, []
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                recs.append((name, "".join(seq)))
            name, seq = line[1:].strip(), []
        elif line.strip():
            seq.append(line.strip().upper())
    if name is not None:
        recs.append((name, "".join(seq)))
    return recs


def load_refs(refs_dir, track, kind=None, skip_advisory=False):
    """Per-track references, plus any set shared by every track of the same kind.

    refs/shared_vhh*.fasta holds the whole SAbDab single-domain set: it is the same known-binder
    corpus for tracks 1/2/3/4/6, so it lives in one file rather than five copies.

    Shared sets are ADVISORY. The rule judges a design "against known binders for the same
    target", so only the per-track files can produce a FAIL. Measured on 120 held-out SAbDab
    nanobodies, the median real nanobody is 71% identical to its nearest neighbour anywhere in
    SAbDab - germline-encoded CDR1/CDR2 are shared across the whole family - so gating on the
    cross-target set would reject half of all genuine nanobodies. It is still worth comparing:
    a 100% hit means the design never moved away from its scaffold's own CDRs, which is an
    originality problem whatever the target.

    skip_advisory drops the shared sets. They can never cause a FAIL, but a hit at or above
    --advisory-flag does promote PASS to NEAR (cmd_check, "scaffold leakage"), so dropping
    them is not status-neutral: it cost 3 NEARs out of the 2,768 pilot designs. On the pilot
    they were
    1,354 of 1,433 references for every VHH track, and because SAbDab nanobodies share
    germline CDR1/CDR2 with the designs the k-mer prefilter skips almost none of them. That
    was ~3M of the ~3.2M alignments: 4.5 minutes with it, 40 without, same FAIL set. Use it
    for the per-arm pass that drives allocation; leave it off for the final shortlist, where
    the originality annotation is the point.
    """
    patterns = [(f"track{track}*.fa*", False)]
    if kind and not skip_advisory:
        patterns.append((f"shared_{kind.lower()}*.fa*", True))
    refs = []
    for pat, adv in patterns:
        for p in sorted(Path(refs_dir).glob(pat)):
            for name, seq in read_fasta(p):
                seq = re.sub(r"[^A-Z]", "", seq)
                if seq:
                    refs.append((f"{p.stem}:{name}", seq, adv))
    seen, uniq = set(), []
    for n, s, adv in refs:
        if s not in seen:
            seen.add(s)
            uniq.append((n, s, adv))
    return uniq


# ==================================================================================== checks
def format_problems(seq, kind):
    probs = []
    lo, hi = LENGTH_RANGE[kind]
    if not lo <= len(seq) <= hi:
        probs.append(f"length {len(seq)} outside {lo}-{hi}")
    bad = sorted(set(seq) - STANDARD_AA)
    if bad:
        probs.append(f"non-standard characters {''.join(bad)}")
    for name, pat in TAG_MOTIFS.items():
        if re.search(pat, seq):
            probs.append(f"contains {name}")
    return probs


def is_duplicate(a, b):
    """Rule: one sequence covers >90% of the other and is 100% identical over it."""
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    return len(short) > 0.9 * len(long_) and short in long_


def nearest_refs(parts_q, full_q, ref_items, kind, a):
    """Compare a design with every reference; returns the worst few, sorted by identity.

    Each reference carries the representation it was built in: CDR-wise references are compared
    against the design's CDRs, whole-sequence references against its whole sequence. Mixing the
    two would compare a 60-residue CDR concatenation with a 120-residue protein and report a
    meaningless identity.
    """
    rep = {"cdr": (parts_q, kmers("".join(parts_q))), "full": ([full_q], kmers(full_q))}
    scored = []
    for rid, rparts in ref_items:
        mode = rparts.get("mode", "cdr" if len(parts_q) > 1 else "full")
        qp, qk = rep[mode]
        rk = rparts["kmers"]
        if qk and len(qk & rk) / len(qk) < a.prefilter:
            continue
        cmp = compare(qp, rparts["parts"])
        name, ident, cov, ok, glob = worst_case(cmp, a.max_identity, a.min_coverage)
        scored.append({"ref": rid, "identity": round(ident, 3), "coverage": round(cov, 3),
                       "definition": name, "compared": mode, "meets_coverage": ok,
                       "global_like": round(glob, 3), "advisory": bool(rparts.get("advisory"))})
    scored.sort(key=lambda r: (r["meets_coverage"], r["identity"]), reverse=True)
    gating = [r for r in scored if not r["advisory"]][:3]
    advisory = [r for r in scored if r["advisory"]][:2]
    return gating, advisory


def prepare_refs(ref_list, kind, cache):
    """Convert reference sequences to comparable parts (CDRs for VHH, full sequence otherwise).

    A VHH-track reference that ANARCII cannot number is not a reference we may drop: the de novo
    designed TfR1 binders (2DS25.1, 2DS25.5, 3DS18) are known binders that are not antibodies at
    all, and so have no CDRs. Those are kept and compared whole-sequence instead.
    """
    items, need = [], []
    if kind == "VHH":
        for rid, seq, adv in ref_list:
            if seq not in cache:
                need.append(seq)
        if need:
            print(f"  numbering {len(set(need))} reference sequences with ANARCII ...")
            for s, reg in imgt_regions(sorted(set(need))).items():
                cache[s] = reg
        n_full = 0
        for rid, seq, adv in ref_list:
            reg = cache.get(seq)
            if reg and all(reg[k] for k in IMGT_CDR):
                parts = [reg["CDR1"], reg["CDR2"], reg["CDR3"]]
                items.append((rid, {"parts": parts, "kmers": kmers("".join(parts)),
                                    "mode": "cdr", "advisory": adv}))
            # Length floor, not 30: a VHH-track reference set contains peptide ligands
            # (semaglutide is 30 aa, GLP-1 31 aa). A local alignment of a 120-residue design
            # against a 30-mer can cover >80% OF THE PEPTIDE and so meet the coverage rule on
            # a chance match, producing a FAIL that means nothing. Only compare whole-sequence
            # against references big enough for the comparison to be meaningful.
            elif 60 <= len(seq) <= 400:
                items.append((rid, {"parts": [seq], "kmers": kmers(seq),
                                    "mode": "full", "advisory": adv}))
                n_full += 1
        if n_full:
            print(f"  {n_full} reference(s) are not antibodies: compared whole-sequence, not CDR-wise")
    else:
        for rid, seq, adv in ref_list:
            if 20 <= len(seq) <= 300:
                items.append((rid, {"parts": [seq], "kmers": kmers(seq),
                                    "mode": "full", "advisory": adv}))
    n_gate = sum(1 for _, it in items if not it["advisory"])
    print(f"  {n_gate} target-scoped reference(s) can produce a FAIL; "
          f"{len(items) - n_gate} cross-target reference(s) are advisory only")
    return items


def cmd_check(a):
    designs = read_designs(a.designs)
    if a.tracks:
        keep = {parse_track(t) for t in a.tracks}
        designs = [d for d in designs if d["track"] in keep]
    cache_path = Path(a.refs) / ".cdr_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    def flush_cache():
        """Persist the ANARCII numbering after every track.

        This used to run once, after the last track. A run killed or crashed partway through
        therefore threw away every sequence it had numbered - on the pilot, 39 minutes of work
        for nothing. Writing via a temp file and replacing keeps the cache intact if the
        process dies mid-write, which a plain write to the real path does not.
        """
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cache))
        tmp.replace(cache_path)

    rows, summary = [], {}
    for track in sorted({d["track"] for d in designs}):
        kind = TRACK_TYPE[track]
        ds = [d for d in designs if d["track"] == track]
        refs = load_refs(a.refs, track, kind, skip_advisory=a.skip_advisory)
        print(f"track {track} ({kind}): {len(ds)} designs, {len(refs)} reference sequences")
        if not refs:
            print(f"  [warn] no reference sequences found (refs/track{track}*.fasta): novelty NOT checked")
        ref_items = prepare_refs(refs, kind, cache) if refs else []
        flush_cache()
        if kind == "VHH":
            valid = [d for d in ds if not set(d["sequence"]) - STANDARD_AA and d["sequence"]]
            # Designs go through the SAME cache as the references. They did not before, so
            # every re-run renumbered every design from scratch even though the numbering is a
            # pure function of the sequence. At production scale the designs are the bulk of
            # the work, and a campaign gets checked more than once.
            want = sorted({d["sequence"] for d in valid})
            need = [s for s in want if s not in cache]
            if need:
                print(f"  numbering {len(need)} design sequences with ANARCII ...")
                for s, r in imgt_regions(need).items():
                    cache[s] = r
                flush_cache()
            reg = {s: cache.get(s) for s in want}
        seen = []
        for d in ds:
            seq = d["sequence"]
            probs = format_problems(seq, kind)
            row = {"track": track, "design_id": d["design_id"], "type": kind, "length": len(seq),
                   "n_cys": seq.count("C"), "cdr1": "", "cdr2": "", "cdr3": "", "status": "PASS", "notes": "",
                   "nearest": "", "nearest_crosstarget": ""}
            parts = [seq]
            if kind == "VHH" and not (set(seq) - STANDARD_AA):
                r = reg.get(seq)
                if not r or not all(r[k] for k in IMGT_CDR):
                    probs.append("ANARCII could not number a complete heavy-chain domain")
                else:
                    parts = [r["CDR1"], r["CDR2"], r["CDR3"]]
                    row.update(cdr1=parts[0], cdr2=parts[1], cdr3=parts[2])
                    if r["C23"] != "C" or r["C104"] != "C":
                        probs.append("conserved Cys23/Cys104 missing (framework disulfide)")
                    if len(parts[2]) < 4:
                        probs.append("very short CDR3")
            row["notes"] = "; ".join(probs)
            if probs:
                row["status"] = "INVALID"
                rows.append(row)
                continue
            key = "".join(parts)
            dup_of = next((sid for sid, k in seen if is_duplicate(key, k)), None)
            if dup_of:
                row.update(status="DUP", notes=f"duplicate of your design {dup_of} (same CDRs/sequence)")
                rows.append(row)
                continue
            seen.append((d["design_id"], key))
            near, adv = nearest_refs(parts, seq, ref_items, kind, a) if ref_items else ([], [])
            row["nearest"] = json.dumps(near)
            row["nearest_crosstarget"] = json.dumps(adv)
            if not near:
                row["status"] = "UNCHECKED"
                row["notes"] = ("no target-scoped reference sequences for this track "
                                f"(refs/track{track}*.fasta): novelty NOT gated")
            if near:
                top = near[0]
                if top["meets_coverage"] and top["identity"] > a.max_identity:
                    row.update(status="FAIL", notes=f"{top['identity']:.0%} identity to {top['ref']} "
                                                    f"(coverage {top['coverage']:.0%}, {top['definition']}; "
                                                    f"{top['global_like']:.0%} if counted over the longer sequence)")
                elif top["meets_coverage"] and top["identity"] >= a.near:
                    row.update(status="NEAR", notes=f"{top['identity']:.0%} identity to {top['ref']} "
                                                    f"(coverage {top['coverage']:.0%}, {top['definition']})")
            # cross-target hits never gate, but a very high one means the design did not move
            # away from a known binder's CDRs at all - worth seeing even on another target.
            if adv and adv[0]["meets_coverage"] and adv[0]["identity"] >= a.advisory_flag:
                row["notes"] = (row["notes"] + "; " if row["notes"] else "") + \
                    (f"{adv[0]['identity']:.0%} identity to {adv[0]['ref']} - a DIFFERENT target, "
                     f"so not a rule violation, but check it is not scaffold leakage")
                if row["status"] == "PASS":
                    row["status"] = "NEAR"
            if row["n_cys"] and kind == "VHH":
                row["notes"] = (row["notes"] + "; " if row["notes"] else "") + \
                    f"{row['n_cys']} Cys: disclose the natural disulfide in the method summary"
            rows.append(row)
        summary[track] = {s: sum(1 for r in rows if r["track"] == track and r["status"] == s)
                          for s in ("PASS", "NEAR", "FAIL", "DUP", "INVALID", "UNCHECKED")}
        flush_cache()
    fields = ["track", "design_id", "type", "length", "n_cys", "cdr1", "cdr2", "cdr3", "status", "notes", "nearest", "nearest_crosstarget"]
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    print("\nstatus counts per track:")
    for t, s in summary.items():
        print(f"  track {t}: " + ", ".join(f"{k}={v}" for k, v in s.items()))
    print(f"report -> {a.out}\nNEAR/FAIL rows list the closest known binder; drop FAIL, review NEAR.")


# ============================================================================ fetch-refs
def cmd_fetch_refs(a):
    """Best-effort: sequences of non-target chains in PDB entries containing each target's UniProt ID.
    UNTESTED against the live RCSB servers when written - check the output files before relying on them."""
    import requests
    out = Path(a.refs)
    out.mkdir(parents=True, exist_ok=True)
    for info_path in sorted(Path(a.prep_dir).glob("*/info.json")):
        info = json.loads(info_path.read_text())
        track, acc = int(info["index"]), info["uniprot"].split("-")[0]
        tseq = "".join(l for l in (info_path.parent / "construct.fasta").read_text().splitlines() if not l.startswith(">"))
        q = {"query": {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
            "operator": "exact_match", "value": acc}},
            "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": 1000}}}
        # Compare candidate chains against the WHOLE UniProt protein, not just the construct.
        # The construct is one slice of the target: for EGFR it is the ectodomain Met1-Ser645,
        # so the EGFR kinase domain (2RGP, 3BEL, 5GNK) aligns to it at 32% over 9% of the
        # chain and sails through as a "known binder". It is a different part of the same
        # protein, which is not a binder of anything.
        selfseqs = [tseq]
        try:
            u = requests.get(f"https://rest.uniprot.org/uniprotkb/{acc}.fasta", timeout=60)
            full = "".join(l for l in u.text.splitlines() if not l.startswith(">"))
            if len(full) > len(tseq):
                selfseqs.append(full)
                print(f"  track {track}: full {acc} is {len(full)} aa vs {len(tseq)} aa construct")
        except Exception as e:
            print(f"  track {track}: could not fetch {acc} from UniProt ({e}); "
                  f"self-filter uses the construct only")

        r = requests.post("https://search.rcsb.org/rcsbsearch/v2/query", json=q, timeout=60)
        ids = [x["identifier"] for x in r.json().get("result_set", [])] if r.status_code == 200 else []
        # One sanity window for every track, NOT a per-kind one. An earlier version used
        # 90-320 aa on VHH tracks and 20-150 on minibinder tracks, as a crude proxy for "is
        # this reference the same class of molecule as my design". That was wrong twice over:
        # the reference set is meant to hold everything that BINDS the target, whatever shape
        # it is, and deciding what is comparable is prepare_refs' job (CDRs for antibodies,
        # whole sequence otherwise). It also silently discarded real data - a Fab chain is
        # 210-225 aa, so the 150 aa cap dropped every anti-IL-7R Fab from track 7, leaving
        # three references on a track the rule says to gate. These bounds now only exclude
        # fragments too short to align meaningfully and chains too long to be plausible.
        lines, n, dropped = [], 0, {}
        for pid in ids:
            fa = requests.get(f"https://www.rcsb.org/fasta/entry/{pid}", timeout=60).text
            for name, seq in read_fasta_text(fa):
                if not a.min_len <= len(seq) <= a.max_len:
                    dropped["length"] = dropped.get("length", 0) + 1
                    continue
                if set(seq) - STANDARD_AA:
                    dropped["non-standard residues"] = dropped.get("non-standard residues", 0) + 1
                    continue
                if any(local_stats(seq, t)[0] > 0.6 * min(len(seq), len(t)) for t in selfseqs):
                    dropped["is the target"] = dropped.get("is the target", 0) + 1
                    continue
                blocks = [longest_block(seq, t) for t in selfseqs]
                if any(n >= a.frag_len and idt >= a.frag_identity for n, idt in blocks):
                    dropped["contains a target fragment"] = \
                        dropped.get("contains a target fragment", 0) + 1
                    continue
                lines.append(f">pdb|{name.replace(' ', '_')[:80]}\n{seq}")
                n += 1
        (out / f"track{track}_pdb.fasta").write_text("\n".join(lines) + ("\n" if lines else ""))
        print(f"track {track} ({info['name']}, {acc}): {len(ids)} PDB entries -> {n} candidate reference chains"
              + (f"   [dropped: " + ", ".join(f"{v} {k}" for k, v in sorted(dropped.items())) + "]" if dropped else ""))
    print("Now add SAbDab-nano / PLAbDab-nano / Proteinbase / literature / patent sequences as extra "
          f"{out}/track<N>_*.fasta files.")


def read_fasta_text(text):
    recs, name, seq = [], None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if name is not None:
                recs.append((name, "".join(seq)))
            name, seq = line[1:].strip(), []
        elif line.strip():
            seq.append(line.strip().upper())
    if name is not None:
        recs.append((name, "".join(seq)))
    return recs


# ================================================================================== selftest
def cmd_selftest(a):
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")

    q = ["GRTFSSYA", "ISWSGGST", "AADLRGYSSWYYDY"]
    same = compare(q, q)
    check("identical CDRs -> identity 1.0, coverage 1.0", same["sum"][0] == 1.0 and same["sum"][1] == 1.0)
    one_sub = ["GRTFSSYA", "ISWSGGST", "AADLRGYSSWYYDF"]       # 1 mismatch in 30 residues
    c = compare(q, one_sub)
    check("one substitution -> identity ~0.97", 0.95 < c["sum"][0] < 1.0, f"({c['sum'][0]:.3f})")
    other = ["GFTFSDYW", "IKQDGSEK", "ARGGGSPFDY"]
    c2 = compare(q, other)
    check("unrelated CDRs -> low identity or low coverage", c2["sum"][0] < 0.5 or c2["sum"][1] < 0.8,
          f"(identity {c2['sum'][0]:.2f}, coverage {c2['sum'][1]:.2f})")
    # ~70% identical CDR3 only partly covering: should not meet the 80% coverage rule
    part = ["WWWWWWWW", "KKKKKKKK", "AADLRGYSSWYYDY"]
    c3 = compare(q, part)
    name, ident, cov, meets, _ = worst_case(c3, 0.7, 0.8)
    check("a match confined to CDR3 does not meet the 80% coverage rule", not meets or ident <= 0.7,
          f"(identity {ident:.2f}, coverage {cov:.2f})")
    check("duplicate rule: identical or contained >90%", is_duplicate("A" * 100, "A" * 95) and not is_duplicate("A" * 100, "A" * 80))
    check("format: His-tag detected", "contains His-tag" in format_problems("M" + "A" * 105 + "HHHHHH", "VHH"))
    check("format: length and alphabet", len(format_problems("ACDX" * 5, "minibinder")) == 2)
    mini = ["SEEELLKKAEELIKRAEELGDPELAKRALELLKEAAKRGN"]
    mini_mut = ["SEEELLKKAEELIKRAEELGDPELAKRALELLKEAAKRGQ"]
    c4 = compare(mini, mini_mut)
    check("minibinder with 1 substitution is ~97% identical", c4["sum"][0] > 0.95, f"({c4['sum'][0]:.3f})")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("selftest")
    p.set_defaults(fn=cmd_selftest)
    p = sub.add_parser("fetch-refs")
    p.add_argument("--prep-dir", required=True, help="output folder of prep_targets.py")
    p.add_argument("--refs", default="refs")
    p.add_argument("--min-len", dest="min_len", type=int, default=25,
                   help="shorter chains cannot be aligned meaningfully")
    p.add_argument("--max-len", dest="max_len", type=int, default=600)
    p.add_argument("--frag-len", dest="frag_len", type=int, default=20,
                   help="a chain containing an ungapped block of at least this many residues "
                        "of the target protein is a fragment OF the target, not a binder of it")
    p.add_argument("--frag-identity", dest="frag_identity", type=float, default=0.80)
    p.set_defaults(fn=cmd_fetch_refs)
    p = sub.add_parser("check")
    p.add_argument("--designs", required=True)
    p.add_argument("--refs", default="refs")
    p.add_argument("--out", default="novelty_report.csv")
    p.add_argument("--tracks", nargs="*")
    p.add_argument("--max-identity", dest="max_identity", type=float, default=0.70)
    p.add_argument("--min-coverage", dest="min_coverage", type=float, default=0.80)
    p.add_argument("--advisory-flag", dest="advisory_flag", type=float, default=0.90,
                   help="note cross-target (shared_*) hits at or above this identity")
    p.add_argument("--near", type=float, default=0.60, help="flag identities >= this as NEAR")
    p.add_argument("--skip-advisory", dest="skip_advisory", action="store_true",
                   help="do not load refs/shared_*.fasta. They can never cause a FAIL, but a hit "
                        ">= --advisory-flag does promote PASS to NEAR (3 designs in the 2,768 "
                        "pilot), so statuses are not identical. They were 95%% of the pilot's "
                        "alignments: 4.5 min with this flag vs 40 without, same FAIL set. Use "
                        "for the per-arm pass; omit for the final shortlist.")
    p.add_argument("--prefilter", type=float, default=0.12, help="skip alignment if fewer 2-mers are shared")
    p.set_defaults(fn=cmd_check)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
