#!/usr/bin/env python3
"""Build targets.csv + per-track construct.fasta for esmfold2_ipsae_score.py.

prep_targets.py / targets_out never existed in this tree, so `targets-init` cannot run.
Everything it needs is already here: the target structure is epitopes/_targets/t*.cif and the
chain actually designed against is the one under `include:` in that track's binder.yaml.
This reproduces targets-init's output format exactly (track,name,target_fasta,msa_a3m,copies).

  python run/build_targets_csv.py --out-dir targets_msa --tracks 6 7
"""
import argparse, csv, io, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # binderdesign_3/


def entity_poly_chains(cif_text):
    """{strand_id: one_letter_seq} from the _entity_poly loop (single-line values here)."""
    lines = cif_text.splitlines()
    out = {}
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_":
            j, hdr = i + 1, []
            while j < len(lines) and lines[j].startswith("_"):
                hdr.append(lines[j].strip())
                j += 1
            if any(h.startswith("_entity_poly.") for h in hdr):
                try:
                    ci = hdr.index("_entity_poly.pdbx_strand_id")
                    cs = hdr.index("_entity_poly.pdbx_seq_one_letter_code")
                except ValueError:
                    i = j
                    continue
                while j < len(lines) and lines[j].strip() and not lines[j].startswith(("loop_", "#", "_")):
                    f = lines[j].split()
                    if len(f) > max(ci, cs):
                        for strand in f[ci].split(","):
                            out[strand.strip()] = re.sub(r"[^A-Z]", "", f[cs].upper())
                    j += 1
                return out
            i = j
        else:
            i += 1
    return out


def first_include_chain(yaml_text):
    """The chain id under the first `include:` block. Not a YAML parse - these files are
    hand-written with a fixed shape, and pyyaml is not guaranteed on the login node."""
    m = re.search(r"include:\s*\n\s*-\s*chain:\s*\n\s*id:\s*([A-Za-z0-9]+)", yaml_text)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="targets_msa")
    ap.add_argument("--out", default="targets.csv")
    ap.add_argument("--tracks", type=int, nargs="*", default=list(range(1, 8)))
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    rows = []
    for t in a.tracks:
        arms = sorted(p for p in (HERE / "epitopes").glob(f"t{t}_*") if (p / "binder.yaml").is_file())
        if not arms:
            print(f"[warn] track {t}: no epitope dir", file=sys.stderr)
            continue
        ytxt = (arms[0] / "binder.yaml").read_text()
        chain = first_include_chain(ytxt)
        mcif = re.search(r"path:\s*(\S*_targets/\S+\.cif)", ytxt)
        if not (chain and mcif):
            print(f"[warn] track {t}: cannot read chain/cif from {arms[0].name}", file=sys.stderr)
            continue
        cif = (arms[0] / mcif.group(1)).resolve()
        chains = entity_poly_chains(cif.read_text())
        if chain not in chains:
            print(f"[warn] track {t}: chain {chain} not in {cif.name} (have {sorted(chains)})", file=sys.stderr)
            continue
        seq = chains[chain]

        # Every arm of a track must point at the same target chain, or one targets.csv row
        # cannot represent the track. Check rather than assume.
        for other in arms[1:]:
            oc = first_include_chain((other / "binder.yaml").read_text())
            if oc != chain:
                print(f"[warn] track {t}: {other.name} uses chain {oc}, not {chain}", file=sys.stderr)

        d = out_dir / f"t{t}"
        d.mkdir(parents=True, exist_ok=True)
        name = cif.stem
        with io.open(d / "construct.fasta", "w", newline="\n") as f:
            f.write(f">{name}_{chain}\n")
            for k in range(0, len(seq), 60):
                f.write(seq[k:k + 60] + "\n")
        rows.append({"track": t, "name": name, "target_fasta": str((d / "construct.fasta").as_posix()),
                     "msa_a3m": str((d / "target.a3m").as_posix()), "copies": 1})
        print(f"track {t}: {name} chain {chain}, {len(seq)} aa -> {d/'construct.fasta'}")

    if not rows:
        sys.exit("no targets built")
    with io.open(a.out, "w", newline="\n") as f:
        wr = csv.DictWriter(f, fieldnames=["track", "name", "target_fasta", "msa_a3m", "copies"],
                            lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nwrote {a.out} ({len(rows)} tracks)")
    print("copies=1 for every track: the binder.yaml files include exactly one target chain, so")
    print("the designs were made against a monomer. Only --copies-mode assembly would use copies.")


if __name__ == "__main__":
    main()
