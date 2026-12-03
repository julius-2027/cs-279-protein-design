#!/usr/bin/env python3
"""
build_refs.py - assemble novelty-check reference sets.

The organizers' reference set is not public, so our PASS is only as good as what we compare
against. Two sources matter:

  sabdab  Every single-domain antibody structure in SAbDab. This is the one that counts for
          the VHH tracks: the rule is <=70% CDR identity to a *known binder*, and essentially
          every structurally characterised nanobody is here - including all seven BoltzGen
          scaffolds, so it also catches a design that failed to move away from its scaffold's
          original CDRs. Written once to refs/shared_vhh_*.fasta and used by every VHH track.

  pdb     Named chains from named PDB entries, for binders that are NOT antibodies and so are
          not in SAbDab - e.g. the de novo designed TfR1 binders 2DS25.1 / 2DS25.5 / 3DS18
          (PDB 6WRX / 6WRW / 6WRV), or a natural ligand that counts as a known binder.

SAbDab was rebuilt as SAbDab2 in 2025; the old flat-file summary URL is gone and the site is a
SPA. The JSON/CSV API below is what its frontend calls. If the schema moves, --raw lets you
point at a summary file you downloaded by hand from https://sabdab.opig.stats.ox.ac.uk/downloads

usage:
  python -I build_refs.py sabdab
  python -I build_refs.py pdb --entries 6WRV 6WRW 6WRX --match designed \
      --out refs/track4_designed_binders.fasta
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SABDAB_API = "https://sabdab.opig.stats.ox.ac.uk/api/download/all-single-domain-summary"
RCSB_FASTA = "https://www.rcsb.org/fasta/entry/{}"
UA = {"User-Agent": "reference-set-builder/1.0"}
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def get(url, timeout=300):
    with urlopen(Request(url, headers=UA), timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def clean(s, n=60):
    """Header fields go into the novelty report, so keep them short and pipe-free."""
    s = re.sub(r"[|\r\n\t]+", " ", (s or "").strip())
    s = re.sub(r"\s{2,}", " ", s)
    return s[:n] if s else "?"


def write_fasta(path, records):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for name, seq in records:
            f.write(f">{name}\n")
            for i in range(0, len(seq), 60):
                f.write(seq[i:i + 60] + "\n")


# ===================================================================================== sabdab
def cmd_sabdab(a):
    raw = Path(a.raw)
    if a.refresh or not raw.exists():
        print(f"downloading SAbDab single-domain summary -> {raw}")
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(get(SABDAB_API), encoding="utf-8")
    else:
        print(f"using cached {raw} (--refresh to re-download)")

    rows = list(csv.DictReader(open(raw, newline="", encoding="utf-8")))
    want = set(a.types)
    kept, by_seq = 0, {}
    for r in rows:
        if r.get("type") not in want:
            continue
        seq = re.sub(r"[^A-Z]", "", (r.get("VH") or "").upper())
        if not seq or set(seq) - STANDARD_AA:
            continue
        if not a.min_len <= len(seq) <= a.max_len:
            continue
        kept += 1
        # several PDB entries share a sequence; keep the first and remember how many
        if seq not in by_seq:
            label = clean(r.get("compound") or r.get("short_header"))
            ag = clean(r.get("antigen_name"), 40)
            pdb = (r.get("PDB") or "").replace("pdb_0000", "")
            by_seq[seq] = [f"sabdab:{pdb}_{r.get('Hchain') or '?'}", r.get("type"), label, ag, 1]
        else:
            by_seq[seq][4] += 1

    records = []
    for seq, (ident, typ, label, ag, n) in by_seq.items():
        extra = f" (+{n - 1} more entries)" if n > 1 else ""
        records.append((f"{ident}|{typ}|{label}|vs {ag}{extra}", seq))
    records.sort()
    write_fasta(a.out, records)
    print(f"{len(rows)} summary rows -> {kept} matching {sorted(want)} -> "
          f"{len(records)} unique sequences")
    print(f"-> {a.out}")
    print("Shared across every VHH track. novelty_check.py numbers these with ANARCII once and "
          "caches the CDRs in refs/.cdr_cache.json, so only the first run pays for it.")


# ======================================================================================== pdb
def parse_rcsb_fasta(text):
    """RCSB headers look like: >6WRV_3|Chains C,D|Computationally designed...|synthetic"""
    recs, hdr, seq = [], None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if hdr:
                recs.append((hdr, "".join(seq)))
            hdr, seq = line[1:].strip(), []
        elif line.strip():
            seq.append(line.strip().upper())
    if hdr:
        recs.append((hdr, "".join(seq)))
    out = []
    for hdr, seq in recs:
        f = hdr.split("|")
        entity = f[0]
        chains = re.sub(r"^Chains?\s+", "", f[1]) if len(f) > 1 else "?"
        desc = f[2] if len(f) > 2 else "?"
        out.append((entity, chains, desc, seq))
    return out


def cmd_pdb(a):
    pat = re.compile(a.match, re.I) if a.match else None
    records, skipped = [], []
    for pid in a.entries:
        pid = pid.upper()
        print(f"fetching {pid} ...")
        for entity, chains, desc, seq in parse_rcsb_fasta(get(RCSB_FASTA.format(pid))):
            why = None
            if pat and not pat.search(desc):
                why = "description did not match"
            elif not a.min_len <= len(seq) <= a.max_len:
                why = f"length {len(seq)}"
            elif set(seq) - STANDARD_AA:
                why = "non-standard residues"
            if why:
                skipped.append(f"    skip {pid} {chains:8s} {clean(desc, 45):45s} {why}")
                continue
            records.append((f"pdb:{pid}_{chains.replace(',', '')}|{clean(desc)}|{len(seq)}aa", seq))
            print(f"    keep {pid} {chains:8s} {clean(desc, 45):45s} {len(seq)}aa")
    for s in skipped:
        print(s)
    if not records:
        raise SystemExit("nothing matched - loosen --match or the length bounds")
    if a.append and Path(a.out).exists():
        existing = Path(a.out).read_text(encoding="utf-8").rstrip("\n")
        Path(a.out).write_text(existing + "\n", encoding="utf-8")
        with open(a.out, "a", encoding="utf-8", newline="\n") as f:
            for name, seq in records:
                f.write(f">{name}\n")
                for i in range(0, len(seq), 60):
                    f.write(seq[i:i + 60] + "\n")
    else:
        write_fasta(a.out, records)
    print(f"\n{len(records)} sequences -> {a.out}")


# =================================================================================== partners
def cmd_partners(a):
    """Every chain discover_epitopes.py saw touching the target IS a known binder for that
    target - which is exactly the rule's definition. Read them out of the structures already
    in the cache rather than re-fetching from RCSB."""
    import gemmi
    src = Path(a.discovery) / f"epitope_partners_t{a.track}.csv"
    rows = list(csv.DictReader(open(src, newline="", encoding="utf-8")))
    cache = Path(a.cache)
    by_seq, missing = {}, set()
    for r in rows:
        pdb = r["pdb"].upper()
        path = cache / f"{pdb}.cif"
        if not path.exists():
            missing.add(pdb)
            continue
        st = gemmi.read_structure(str(path))
        st.setup_entities()
        for ch in r["partner_chain"].split("+"):
            ch = ch.strip()
            try:
                chain = st[0][ch]
            except (KeyError, RuntimeError):
                continue
            seq = "".join(
                gemmi.find_tabulated_residue(res.name).one_letter_code.upper()
                for res in chain
                if gemmi.find_tabulated_residue(res.name)
                and gemmi.find_tabulated_residue(res.name).is_amino_acid())
            if not a.min_len <= len(seq) <= a.max_len or set(seq) - STANDARD_AA:
                continue
            by_seq.setdefault(seq, f"pdb:{pdb}_{ch}|{clean(r['partner_description'])}|{len(seq)}aa")
    records = sorted((v, k) for k, v in by_seq.items())
    write_fasta(a.out, records)
    for name, _ in records:
        print(f"    {name[:95]}")
    if missing:
        print(f"  [warn] not in {cache}: {', '.join(sorted(missing))}")
    print(f"\n{len(rows)} partner interfaces -> {len(records)} unique chains -> {a.out}")


# ====================================================================================== prune
def read_fasta(path):
    recs, h, s = [], None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if h:
                recs.append((h, "".join(s)))
            h, s = line[1:], []
        elif line.strip():
            s.append(line.strip())
    if h:
        recs.append((h, "".join(s)))
    return recs


def cmd_prune(a):
    """Remove chains that are the target, or carry a fragment of it, from ANY refs file.

    A reference set is a catalogue of things that BIND the target, so a piece of the target
    does not belong in it however it got there. Two ways it gets there:
      * whole or nearly whole - a second copy, or another construct of the same protein;
      * embedded in something else - PDB 8S1M is a 145-residue GABARAP fusion carrying EGFR
        1076-1099, which is 24 residues, 17% of the chain. Fraction-based tests miss it;
        a long near-exact block does not.
    The target is taken as BOTH the construct and the full UniProt entry, because the
    construct is one slice (EGFR's construct is the ectodomain, so the kinase domain only
    matches the full protein).

    This applies to partners files too: discovery excludes other copies of the target, but
    a fusion construct in contact with the target is still not a binder of it.

    usage:  python -I build_refs.py prune --track 1
            python -I build_refs.py prune --track 1 --dry-run
    """
    sys.path.insert(0, str(Path(__file__).parent))
    import importlib.util
    spec = importlib.util.spec_from_file_location("nc", Path(__file__).parent / "novelty_check.py")
    nc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nc)

    info = json.loads((Path(a.prep_dir) / a.target / "info.json").read_text(encoding="utf-8"))
    acc = info["uniprot"].split("-")[0]
    tseq = "".join(l for l in (Path(a.prep_dir) / a.target / "construct.fasta")
                   .read_text().splitlines() if not l.startswith(">"))
    selfseqs = [tseq]
    try:
        full = "".join(l for l in get(f"https://rest.uniprot.org/uniprotkb/{acc}.fasta")
                       .splitlines() if not l.startswith(">"))
        if len(full) > len(tseq):
            selfseqs.append(full)
    except Exception as e:
        print(f"  [warn] UniProt {acc} unreachable ({e}); using the construct only")

    total_before = total_after = 0
    for p in sorted(Path(a.refs).glob(f"track{a.track}*.fa*")):
        recs = read_fasta(p)
        keep, drop = [], []
        for h, q in recs:
            why = None
            for t in selfseqs:
                if nc.local_stats(q, t)[0] > 0.6 * min(len(q), len(t)):
                    why = "is the target"
                    break
                n, idt = nc.longest_block(q, t)
                if n >= a.frag_len and idt >= a.frag_identity:
                    why = f"carries a {n}-residue target fragment at {idt:.0%}"
                    break
            (drop if why else keep).append((h, q, why))
        total_before += len(recs)
        total_after += len(keep)
        tag = "" if drop else "   (unchanged)"
        print(f"  {p.name}: {len(recs)} -> {len(keep)}{tag}")
        for h, q, why in drop:
            print(f"      drop {len(q):4d}aa  {h[:66]}   [{why}]")
        if drop and not a.dry_run:
            write_fasta(p, [(h, q) for h, q, _ in keep])
    print(f"\ntrack {a.track}: {total_before} -> {total_after} reference chains"
          + ("   (dry run, nothing written)" if a.dry_run else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sabdab", help="all single-domain antibodies from SAbDab2")
    p.add_argument("--raw", default="refs/sabdab_raw/all-single-domain-summary.csv")
    p.add_argument("--out", default="refs/shared_vhh_sabdab.fasta")
    p.add_argument("--types", nargs="+", default=["SD-H"],
                   help="SD-H = VHH / heavy single domain (default). Add VNAR for shark "
                        "IgNAR domains, SD-L for single light-chain domains.")
    p.add_argument("--min-len", type=int, default=90)
    p.add_argument("--max-len", type=int, default=200)
    p.add_argument("--refresh", action="store_true")
    p.set_defaults(fn=cmd_sabdab)

    p = sub.add_parser("pdb", help="named chains from named PDB entries")
    p.add_argument("--entries", nargs="+", required=True)
    p.add_argument("--match", default=None, help="regex the chain description must match")
    p.add_argument("--out", required=True)
    p.add_argument("--append", action="store_true")
    p.add_argument("--min-len", type=int, default=25)
    p.add_argument("--max-len", type=int, default=400)
    p.set_defaults(fn=cmd_pdb)

    p = sub.add_parser("partners", help="every chain observed binding the target, from discovery")
    p.add_argument("--track", type=int, required=True)
    p.add_argument("--discovery", default="discovery")
    p.add_argument("--cache", default="refstruct/cache")
    p.add_argument("--out", required=True)
    p.add_argument("--min-len", type=int, default=25)
    p.add_argument("--max-len", type=int, default=600)
    p.set_defaults(fn=cmd_partners)

    p = sub.add_parser("prune", help="drop target/target-fragment chains from refs files")
    p.add_argument("--track", type=int, required=True)
    p.add_argument("--target", required=True, help="targets_out subdirectory name")
    p.add_argument("--prep-dir", default="../targets/targets_out")
    p.add_argument("--refs", default="refs")
    p.add_argument("--frag-len", type=int, default=20)
    p.add_argument("--frag-identity", type=float, default=0.80)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_prune)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
