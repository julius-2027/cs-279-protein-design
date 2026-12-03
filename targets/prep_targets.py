#!/usr/bin/env python3
"""
prep_targets.py - turn the competition's target table into BoltzGen-ready inputs.

Usage:
    python prep_targets.py targets.txt --out targets_out
    python prep_targets.py targets.txt --out targets_out --only 2,5

Input: a text file with any number of blocks like
    Target 2: TNF-a
    Target
    TNF-a
    Design goal
    VHH
    ...
For each target it:
  1. downloads the UniProt sequence and cuts out the competition construct
     (residue range, in UniProt numbering),
  2. downloads the reference PDB entry (mmCIF) and keeps only the requested chains,
  3. aligns each kept chain to the UniProt sequence, so the PDB numbering never matters,
     and keeps only residues inside the construct range,
  4. removes waters/ligands/hydrogens/altlocs and renumbers residues 1..N per chain
     (BoltzGen indexes residues by mmCIF label_seq_id, starting at 1),
  5. writes target.cif / target.pdb, residue_map.csv (new index -> PDB -> UniProt),
     construct.fasta, info.json, and a draft BoltzGen YAML.

Requires: pip install requests gemmi biopython
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import gemmi
import requests
from Bio import Align
from Bio.Align import substitution_matrices

LABELS = {
    "target": "name",
    "design goal": "goal",
    "additional requirement": "requirement",
    "sequence (uniprot)": "uniprot",
    "residue range": "range",
    "reference structure": "reference",
    "oligomeric state": "oligomer",
    "target tag": "tag",
}
HEADER_RE = re.compile(r"^\s*Target\s+(\d+)\s*[:\uff1a]\s*(.+?)\s*$", re.I)
RANGE_RE = re.compile(r"^([A-Za-z]{3})?\s*(\d+)\s*[-\u2013\u2014~]\s*([A-Za-z]{3})?\s*(\d+)$")
HTTP = requests.Session()
HTTP.headers["User-Agent"] = "prep_targets.py (class project)"


# ----------------------------------------------------------------------------- parsing
def parse_targets(text):
    """Parse the competition's table format into a list of dicts."""
    blocks, cur, label = [], None, None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = HEADER_RE.match(line)
        if m:
            cur = {"index": int(m.group(1)), "header_name": m.group(2)}
            blocks.append(cur)
            label = None
            continue
        if cur is None:
            continue
        key = line.lower().rstrip(":").strip()
        if key in LABELS:
            label = LABELS[key]
            cur.setdefault(label, "")
            continue
        # also accept "Label: value" on one line
        if ":" in line:
            k, v = line.split(":", 1)
            if k.strip().lower() in LABELS:
                label = LABELS[k.strip().lower()]
                cur[label] = v.strip()
                continue
        if label:
            cur[label] = (cur.get(label, "") + " " + line).strip()
    for b in blocks:
        b.setdefault("name", b["header_name"])
        b["slug"] = f"t{b['index']}_" + re.sub(r"[^a-z0-9]+", "_", b["header_name"].lower()).strip("_")
        b["slug"] = re.sub(r"_+", "_", b["slug"].encode("ascii", "ignore").decode()).strip("_")
        b["range_parsed"] = parse_range(b.get("range", ""))
        b["pdb"], b["chains"] = parse_reference(b.get("reference", ""))
        b["uniprot"] = b.get("uniprot", "").strip()
    return blocks


def parse_range(s):
    m = RANGE_RE.match(s.strip())
    if not m:
        raise ValueError(f"Cannot parse residue range: {s!r} (expected e.g. 'Met1-Ser645')")
    a1, start, a2, end = m.groups()
    return {"start": int(start), "end": int(end), "start_aa": a1, "end_aa": a2}


def parse_reference(s):
    m = re.match(r"^\s*([0-9][A-Za-z0-9]{3})\b\s*(.*)$", s.strip())
    if not m:
        raise ValueError(f"Cannot parse reference structure: {s!r} (expected e.g. '1TNF chains A, B, and C')")
    pdb, rest = m.group(1).upper(), m.group(2)
    rest = re.sub(r"\bchains?\b", " ", rest, flags=re.I)
    toks = [t for t in re.findall(r"[A-Za-z0-9]+", rest) if t.lower() != "and"]
    return pdb, toks


# --------------------------------------------------------------------------- downloading
def http_get(url):
    r = HTTP.get(url, timeout=90)
    r.raise_for_status()
    return r.text


def fetch_uniprot(acc):
    fasta = http_get(f"https://rest.uniprot.org/uniprotkb/{acc}.fasta")
    return "".join(l.strip() for l in fasta.splitlines() if not l.startswith(">"))


def fetch_structure(pdb, raw_dir, assembly=False):
    """Download mmCIF from RCSB (cached in raw_dir; you can also drop a file there by hand)."""
    name = f"{pdb}-assembly1" if assembly else pdb
    path = raw_dir / f"{name}.cif"
    if not path.exists():
        path.write_text(http_get(f"https://files.rcsb.org/download/{name}.cif"))
    return path


# ------------------------------------------------------------------------------ logic
def one_letter(resname):
    info = gemmi.find_tabulated_residue(resname)
    code = info.one_letter_code.upper() if info and info.one_letter_code != " " else "X"
    return code if code.isalpha() else "X"


def check_range_labels(seq, rng):
    """Check that e.g. 'Met1' / 'Ser645' really match the UniProt sequence."""
    warns = []
    if rng["end"] > len(seq):
        warns.append(f"range end {rng['end']} exceeds UniProt length {len(seq)}")
        return warns
    for pos, aa in ((rng["start"], rng["start_aa"]), (rng["end"], rng["end_aa"])):
        if aa:
            exp = one_letter(aa.upper())
            if seq[pos - 1] != exp:
                warns.append(f"range label {aa}{pos} does not match UniProt (has {seq[pos-1]} at {pos}); "
                             f"wrong isoform or numbering?")
    return warns


def make_aligner():
    al = Align.PairwiseAligner()
    al.mode = "local"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -11
    al.extend_gap_score = -1
    return al


def map_chain_to_uniprot(chain_seq, uniprot_seq, aligner):
    """Return (dict chain_index -> uniprot_index (0-based), identity, coverage)."""
    aln = next(iter(aligner.align(uniprot_seq, chain_seq)))
    tb, qb = aln.aligned
    q2u, matches, aligned = {}, 0, 0
    for (ts, te), (qs, qe) in zip(tb, qb):
        for k in range(te - ts):
            q2u[int(qs) + k] = int(ts) + k
            aligned += 1
            matches += uniprot_seq[int(ts) + k] == chain_seq[int(qs) + k]
    identity = matches / aligned if aligned else 0.0
    coverage = aligned / len(chain_seq) if chain_seq else 0.0
    return q2u, identity, coverage


def trim_structure(st, chain_ids, uniprot_seq, start, end):
    """Keep requested chains, residues in [start, end] (UniProt numbering). Returns new Structure + info."""
    st = st.clone()
    while len(st) > 1:
        del st[1]
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    st.remove_ligands_and_waters()
    model = st[0]
    avail = [c.name for c in model]
    if not chain_ids:
        chain_ids = avail
    missing = [c for c in chain_ids if c not in avail]
    if missing:
        raise KeyError(f"chains {missing} not found; available: {avail}")

    aligner = make_aligner()
    new = gemmi.Structure()
    new.cell, new.spacegroup_hm, new.name = st.cell, st.spacegroup_hm, st.name
    new_model = gemmi.Model("1")
    rows, chain_info, warnings = [], [], []

    for cid in chain_ids:
        poly = list(model[cid].get_polymer())
        seq = "".join(one_letter(r.name) for r in poly)
        q2u, ident, cov = map_chain_to_uniprot(seq, uniprot_seq, aligner)
        kept = [(i, r) for i, r in enumerate(poly) if i in q2u and start - 1 <= q2u[i] <= end - 1]
        if not kept:
            warnings.append(f"chain {cid}: no residues inside range {start}-{end} (identity {ident:.2f}); skipped")
            continue
        if ident < 0.9:
            warnings.append(f"chain {cid}: only {ident:.0%} identical to UniProt over the aligned region")
        nonstd = sorted({r.name for _, r in kept
                         if (gemmi.find_tabulated_residue(r.name) is None
                             or not gemmi.find_tabulated_residue(r.name).is_amino_acid()
                             or not gemmi.find_tabulated_residue(r.name).is_standard())})
        if nonstd:
            warnings.append(f"chain {cid}: non-standard residues {nonstd}")
        new_chain = gemmi.Chain(cid)
        ups = []
        for n, (i, r) in enumerate(kept, 1):
            new_chain.add_residue(r)
            nr = new_chain[len(new_chain) - 1]
            nr.seqid = gemmi.SeqId(n, " ")
            nr.label_seq = n
            nr.subchain = cid          # label_asym_id == chain id
            nr.entity_type = gemmi.EntityType.Polymer
            ups.append(q2u[i] + 1)
            rows.append({"chain": cid, "new_index": n, "resname": r.name,
                         "pdb_auth_seq": f"{r.seqid.num}{r.seqid.icode.strip()}",
                         "uniprot_pos": q2u[i] + 1})
        gaps = sum(1 for a, b in zip(ups, ups[1:]) if b != a + 1)
        covered = len(kept) / (end - start + 1)
        if covered < 0.6:
            warnings.append(f"chain {cid}: structure covers only {covered:.0%} of the construct range")
        chain_info.append({"chain": cid, "n_residues": len(kept), "identity": round(ident, 3),
                           "construct_coverage": round(covered, 3), "internal_gaps": gaps,
                           "uniprot_first": ups[0], "uniprot_last": ups[-1]})
        new_model.add_chain(new_chain)

    if len(new_model) == 0:
        raise ValueError("no chains left after trimming")
    new.add_model(new_model)
    new.setup_entities()
    for ent in new.entities:           # make _entity_poly_seq match the trimmed chains
        if ent.entity_type == gemmi.EntityType.Polymer and ent.subchains:
            sub = next(iter(ent.subchains))
            for ch in new[0]:
                polymer = ch.get_polymer()
                if polymer and polymer[0].subchain == sub:
                    ent.full_sequence = [r.name for r in polymer]
                    break
    return new, rows, chain_info, warnings


def free_chain_id(used):
    for c in "XYZWVUTSRQPONMLKJIHGFEDCBA":
        if c not in used:
            return c
    return "Z"


def write_yaml(path, tgt, chains, minibinder_len):
    binder = free_chain_id(chains)
    lines = []
    if tgt["goal"].strip().lower().startswith("mini"):
        lines += ["# Draft spec for a MINIBINDER (protocol: protein-anything).",
                  f"# Binder length is sampled from {minibinder_len}; adjust as you like.",
                  "entities:", "  - protein:", f"      id: {binder}", f"      sequence: {minibinder_len}"]
    else:
        lines += ["# TARGET HALF ONLY for a VHH (protocol: nanobody-anything).",
                  "# Copy the nanobody design entity/scaffold section from the example in",
                  "# boltzgen/example/ (the nanobody one) and paste the 'file' entity below into it.",
                  "entities:"]
    lines += ["  - file:", "      path: target.cif", "      include:"]
    for c in chains:
        lines += ["        - chain:", f"            id: {c}"]
    lines += ["      # Optional: steer the binder to an epitope, using the NEW numbering from residue_map.csv:",
              "      # binding_types:", "      #   - chain:", f"      #       id: {chains[0]}",
              "      #       binding: 10..20,45"]
    path.write_text("\n".join(lines) + "\n")


def process(tgt, out_dir, raw_dir, minibinder_len):
    d = out_dir / tgt["slug"]
    d.mkdir(parents=True, exist_ok=True)
    rng = tgt["range_parsed"]
    warnings = []

    seq = fetch_uniprot(tgt["uniprot"])
    warnings += check_range_labels(seq, rng)
    construct = seq[rng["start"] - 1: rng["end"]]
    (d / "uniprot_full.fasta").write_text(f">{tgt['uniprot']} full\n{seq}\n")
    (d / "construct.fasta").write_text(f">{tgt['slug']} {tgt['uniprot']}:{rng['start']}-{rng['end']}\n{construct}\n")

    try:
        st = gemmi.read_structure(str(fetch_structure(tgt["pdb"], raw_dir)))
        new, rows, chain_info, w = trim_structure(st, tgt["chains"], seq, rng["start"], rng["end"])
    except KeyError as e:
        # requested chains may live in a biological assembly rather than the asymmetric unit
        warnings.append(f"asymmetric unit lacked requested chains ({e}); trying assembly 1")
        st = gemmi.read_structure(str(fetch_structure(tgt["pdb"], raw_dir, assembly=True)))
        new, rows, chain_info, w = trim_structure(st, tgt["chains"], seq, rng["start"], rng["end"])
    warnings += w

    new.make_mmcif_document().write_file(str(d / "target.cif"))
    new.write_pdb(str(d / "target.pdb"))
    with open(d / "residue_map.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    kept_chains = [c["chain"] for c in chain_info]
    write_yaml(d / ("boltzgen_spec.yaml" if tgt["goal"].lower().startswith("mini") else "boltzgen_target_snippet.yaml"),
               tgt, kept_chains, minibinder_len)

    if tgt.get("requirement", "").strip().lower() not in ("", "none"):
        warnings.append(f"SPECIAL REQUIREMENT: {tgt['requirement']}")
    info = {k: tgt.get(k) for k in ("index", "name", "goal", "requirement", "uniprot", "range", "reference", "oligomer", "tag")}
    info.update({"construct_length": len(construct), "chains": chain_info, "warnings": warnings,
                 "note": "Tags are not modelled. Residue numbers in target.cif are 1..N per chain (see residue_map.csv)."})
    (d / "info.json").write_text(json.dumps(info, indent=2))
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", help="text file with the target blocks")
    ap.add_argument("--out", default="targets_out")
    ap.add_argument("--only", help="comma-separated target numbers, e.g. 1,4")
    ap.add_argument("--minibinder-length", default="60..100", help="BoltzGen length range for minibinders")
    args = ap.parse_args()

    targets = parse_targets(Path(args.table).read_text(encoding="utf-8"))
    if args.only:
        keep = {int(x) for x in args.only.split(",")}
        targets = [t for t in targets if t["index"] in keep]
    if not targets:
        sys.exit("No targets found - check the input format (blocks must start with 'Target N: name').")

    out = Path(args.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    summary = []
    for t in targets:
        print(f"\n=== {t['slug']}: {t['goal']} | UniProt {t['uniprot']} {t['range_parsed']['start']}-{t['range_parsed']['end']} "
              f"| {t['pdb']} chains {t['chains']}")
        try:
            info = process(t, out, raw, args.minibinder_length)
            for c in info["chains"]:
                print(f"  chain {c['chain']}: {c['n_residues']} res, identity {c['identity']:.2f}, "
                      f"covers {c['construct_coverage']:.0%} of construct, {c['internal_gaps']} internal gaps")
            for w in info["warnings"]:
                print(f"  ! {w}")
            summary.append({"target": t["slug"], "goal": t["goal"], "status": "ok",
                            "warnings": " | ".join(info["warnings"])})
        except Exception as e:  # keep going so one bad entry doesn't block the others
            print(f"  FAILED: {type(e).__name__}: {e}")
            summary.append({"target": t["slug"], "goal": t["goal"], "status": f"FAILED: {e}", "warnings": ""})
    with open(out / "summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["target", "goal", "status", "warnings"])
        wr.writeheader()
        wr.writerows(summary)
    print(f"\nDone. Outputs in {out}/ (see summary.csv). Review every warning before designing.")


if __name__ == "__main__":
    main()
