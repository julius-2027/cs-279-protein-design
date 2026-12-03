#!/usr/bin/env python3
"""
esmfold2_ipsae_score.py - reproduce the Changjiang Cup 2026 open-team selection score.

Rules, section 5(2): "structures are predicted with ESMFold2 and scored with ipSAE, using
1 seed, 1 sample, and no template. MSA is used only for the target sequence, not for the
designed protein."  This script does exactly that for every design, and can additionally run
several seeds so you can see how much a score depends on the seed (the organizers use one
unknown seed, so prefer designs whose score is high on average, not on one lucky seed).

WHAT IS VERIFIED AND WHAT IS NOT
  * The ipSAE math is a vectorised re-implementation of Dunbrack's ipsae.py (v4) and is checked
    against that script by `selftest --reference-ipsae ipsae.py` (see below).
  * The ESMFold2 calls follow the public Biohub README / third-party usage notes, but I could not
    run ESMFold2 where this script was written. Run `inspect-model` first on your GPU node; if the
    result object differs, only the small `extract_*` helpers need adjusting.
  * Details the rules do not state (number of loops / sampling steps, ipSAE variant and cutoffs,
    how oligomeric targets are scored, how the target MSA is built) are command-line options with
    the defaults noted below. Ask the organizers, then set them to match.

SUBCOMMANDS
  selftest       check the ipSAE implementation (add --reference-ipsae to compare with Dunbrack's script)
  targets-init   build targets.csv from the output folder of prep_targets.py
  msa            fetch a target MSA from the ColabFold server (login node; needs internet)
  inspect-model  fold one tiny complex and print what the ESMFold2 result object contains
  score          fold + score every design (resumable, shardable)
  summarize      aggregate scores.csv over seeds and rank designs within each track

TYPICAL USE
  python esmfold2_ipsae_score.py selftest --reference-ipsae ipsae.py
  python esmfold2_ipsae_score.py targets-init --prep-dir targets_out --out targets.csv
  python esmfold2_ipsae_score.py msa --targets targets.csv                   # on a login node
  python esmfold2_ipsae_score.py inspect-model                               # on a GPU node
  python esmfold2_ipsae_score.py score --designs designs.csv --targets targets.csv \
         --out scores.csv --seeds 0 1 2 --shard 0/4
  python esmfold2_ipsae_score.py summarize --scores scores.csv --out summary.csv

designs.csv columns: track,design_id,sequence   (track = 1..7 or e.g. "Track 3")
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
DEFAULTS = dict(model="biohub/ESMFold2", loops=10, steps=68, samples=1, pae_cutoff=10.0)


# =========================================================================== ipSAE core
def _d0(L):
    """Scalar d0, identical to ipsae.py calc_d0 for proteins."""
    L = float(L)
    return max(1.0, 1.24 * (L - 15.0) ** (1.0 / 3.0) - 1.8) if L > 27 else 1.0


def _d0_array(L):
    """Array d0, identical to ipsae.py calc_d0_array for proteins."""
    L = np.maximum(26.0, np.asarray(L, dtype=float))
    return np.maximum(1.0, 1.24 * (L - 15.0) ** (1.0 / 3.0) - 1.8)


def ipsae_directional(pae, idx_from, idx_to, pae_cutoff=10.0):
    """ipSAE with residues of `idx_from` as the aligned chain and `idx_to` as the scored chain.

    pae[i, j] = expected error of residue j when aligned on residue i (AlphaFold convention).
    Returns the three ipSAE variants (d0res = the default 'ipSAE', d0chn, d0dom).
    """
    sub = pae[np.ix_(idx_from, idx_to)]
    valid = sub < pae_cutoff
    nv = valid.sum(axis=1)
    has = nv > 0
    denom = np.maximum(nv, 1)

    d0res = _d0_array(nv)
    by_res = np.where(has, ((1.0 / (1.0 + (sub / d0res[:, None]) ** 2)) * valid).sum(axis=1) / denom, 0.0)

    d0chn = _d0(len(idx_from) + len(idx_to))
    by_chn = np.where(has, ((1.0 / (1.0 + (sub / d0chn) ** 2)) * valid).sum(axis=1) / denom, 0.0)

    n0dom = int(has.sum() + valid.any(axis=0).sum())
    d0dom = _d0(n0dom)
    by_dom = np.where(has, ((1.0 / (1.0 + (sub / d0dom) ** 2)) * valid).sum(axis=1) / denom, 0.0)

    return {"ipsae": float(by_res.max()), "ipsae_d0chn": float(by_chn.max()),
            "ipsae_d0dom": float(by_dom.max()), "n_valid_pairs": int(nv.sum())}


def ipsae_pair(pae, idx_a, idx_b, pae_cutoff=10.0):
    """Both directions plus the 'max' (what ipsae.py reports as the pair's ipSAE)."""
    ab = ipsae_directional(pae, idx_a, idx_b, pae_cutoff)
    ba = ipsae_directional(pae, idx_b, idx_a, pae_cutoff)
    mx = {k: max(ab[k], ba[k]) for k in ("ipsae", "ipsae_d0chn", "ipsae_d0dom")}
    return ab, ba, mx


def score_binder(pae, chain_lengths, pae_cutoff=10.0, reduce="max"):
    """Score the LAST chain (the designed binder) against every other chain (the target).

    reduce: how to combine several target chains: 'max', 'min' or 'mean' of the pair scores.
    """
    pae = np.asarray(pae, dtype=float)
    if pae.shape[0] != sum(chain_lengths):
        raise ValueError(f"PAE is {pae.shape} but chain lengths sum to {sum(chain_lengths)}")
    bounds = np.cumsum([0] + list(chain_lengths))
    idx = [np.arange(bounds[i], bounds[i + 1]) for i in range(len(chain_lengths))]
    binder = idx[-1]
    agg = {"max": max, "min": min, "mean": lambda v: float(sum(v) / len(v))}[reduce]
    per_chain, keys = [], ("ipsae", "ipsae_d0chn", "ipsae_d0dom")
    b2t, t2b = [], []
    for k in range(len(chain_lengths) - 1):
        ab, ba, mx = ipsae_pair(pae, binder, idx[k], pae_cutoff)
        per_chain.append(mx)
        b2t.append(ab["ipsae"])
        t2b.append(ba["ipsae"])
    out = {k: agg([p[k] for p in per_chain]) for k in keys}
    out["ipsae_b2t"] = agg(b2t)
    out["ipsae_t2b"] = agg(t2b)
    out["per_chain_ipsae"] = [round(p["ipsae"], 4) for p in per_chain]
    return out


# ======================================================================= small utilities
def read_fasta_seq(path):
    return "".join(l.strip() for l in Path(path).read_text().splitlines() if l and not l.startswith(">"))


def parse_track(s):
    m = re.search(r"\d+", str(s))
    if not m or not 1 <= int(m.group()) <= 7:
        raise ValueError(f"cannot read a track number 1-7 from {s!r}")
    return int(m.group())


def read_designs(path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        need = {"track", "design_id", "sequence"}
        if not need <= set(rd.fieldnames or []):
            sys.exit(f"{path}: need columns {sorted(need)}, found {rd.fieldnames}")
        for r in rd:
            rows.append({"track": parse_track(r["track"]), "design_id": r["design_id"].strip(),
                         "sequence": re.sub(r"\s+", "", r["sequence"]).upper()})
    return rows


def read_targets(path):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t = parse_track(r["track"])
            out[t] = {"name": r.get("name", f"track{t}"), "fasta": r["target_fasta"],
                      "msa": (r.get("msa_a3m") or "").strip(), "copies": int(r.get("copies") or 1)}
    return out


def config_tag(a, use_msa_any):
    return (f"{Path(a.model).name}|L{a.loops}|S{a.steps}|n{a.samples}|cut{a.pae_cutoff:g}"
            f"|red-{a.reduce}|cp{a.copies}|msa{int(use_msa_any)}")


# ============================================================================ MSA helpers
def clean_a3m(text, query):
    """Make a ColabFold A3M safe for ESMFold2: strip NUL bytes, force row 0 to be the exact query,
    and drop rows whose aligned length differs from the query (a known source of load errors)."""
    text = text.replace("\x00", "")
    recs, name, seq = [], None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if name is not None:
                recs.append((name, "".join(seq)))
            name, seq = line.strip(), []
        elif name is not None:
            seq.append(line.strip())
    if name is not None:
        recs.append((name, "".join(seq)))
    kept = [(">query", query)]
    for n, s in (recs[1:] if recs else []):
        aligned = re.sub(r"[a-z]", "", s)
        if len(aligned) == len(query):
            kept.append((n, s))
    return "".join(f"{n}\n{s}\n" for n, s in kept), len(kept)


def fetch_colabfold_msa(seq, out_path, mode="env", poll=5, timeout=1800):
    """UNTESTED against the live server: ColabFold MMseqs2 API (same service colabfold uses)."""
    import io
    import tarfile
    import requests
    base = "https://api.colabfold.com"
    r = requests.post(f"{base}/ticket/msa", data={"q": f">101\n{seq}", "mode": mode}, timeout=60)
    r.raise_for_status()
    tid = r.json()["id"]
    t0 = time.time()
    while True:
        st = requests.get(f"{base}/ticket/{tid}", timeout=60).json().get("status")
        if st == "COMPLETE":
            break
        if st in ("ERROR", "UNKNOWN") or time.time() - t0 > timeout:
            raise RuntimeError(f"ColabFold MSA job {tid} ended with status {st}")
        time.sleep(poll)
    blob = requests.get(f"{base}/result/download/{tid}", timeout=300).content
    texts = []
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith(".a3m"):
                texts.append(tf.extractfile(m).read().decode(errors="ignore"))
    if not texts:
        raise RuntimeError("no .a3m in the ColabFold result")
    merged = texts[0]
    for extra in texts[1:]:       # append the non-query records of the other files
        merged += "\n" + "\n".join(extra.replace("\x00", "").splitlines()[2:])
    cleaned, n = clean_a3m(merged, seq)
    Path(out_path).write_text(cleaned)
    return n


# ============================================================================ ESMFold2
def _to_numpy(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


def extract_pae(res):
    """PAE (N x N, angstrom) from an ESMFold2 result object. Adjust here if inspect-model shows otherwise."""
    for name in ("pae", "predicted_aligned_error", "pae_matrix", "aligned_error"):
        v = getattr(res, name, None)
        if v is None and hasattr(res, "confidence"):
            v = getattr(res.confidence, name, None)
        if v is not None:
            a = _to_numpy(v)
            while a.ndim > 2:
                a = a[0]
            return a
    if hasattr(res, "get_pae"):
        a = _to_numpy(res.get_pae())
        while a.ndim > 2:
            a = a[0]
        return a
    raise AttributeError("no PAE found on the result; run `inspect-model` and edit extract_pae()")


def extract_scalar(res, *names):
    for n in names:
        v = getattr(res, n, None)
        if v is None and hasattr(res, "confidence"):
            v = getattr(res.confidence, n, None)
        if v is not None:
            try:
                return float(_to_numpy(v).reshape(-1)[0])
            except Exception:
                pass
    return float("nan")


def extract_plddt(res):
    v = getattr(res, "plddt", None)
    if v is None and hasattr(res, "confidence"):
        v = getattr(res.confidence, "plddt", None)
    if v is None:
        return None
    a = _to_numpy(v)
    while a.ndim > 1:
        a = a[0]
    return a


class ESMFold2Runner:
    def __init__(self, model_name, kernels="none", device="cuda"):
        import torch
        from esm.models.esmfold2 import (ESMFold2InputBuilder, ProteinInput, StructurePredictionInput)
        try:
            from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model as M
        except ImportError:
            from esm.models.esmfold2 import EsmFold2Model as M
        self.torch = torch
        self.ProteinInput, self.SPI = ProteinInput, StructurePredictionInput
        self.builder = ESMFold2InputBuilder()
        self.model = M.from_pretrained(model_name).to(device).eval()
        if kernels == "fused" and hasattr(self.model, "set_kernel_backend"):
            try:
                self.model.set_kernel_backend("fused")
            except Exception as e:
                print(f"[warn] fused kernels unavailable ({e}); continuing without", file=sys.stderr)
        self._msa_cache = {}

    def _msa(self, path):
        if not path:
            return None
        if path not in self._msa_cache:
            from esm.utils.msa.msa import MSA
            self._msa_cache[path] = MSA.from_a3m(path, max_sequences=2048)
        return self._msa_cache[path]

    def fold(self, target_seq, copies, binder_seq, msa_path, loops, steps, samples, seed):
        ids = [chr(ord("A") + i) for i in range(copies)]
        tgt = self.ProteinInput(id=ids if copies > 1 else ids[0], sequence=target_seq,
                                **({"msa": self._msa(msa_path)} if msa_path else {}))
        bnd = self.ProteinInput(id="Z", sequence=binder_seq)      # no MSA for the designed protein
        spi = self.SPI(sequences=[tgt, bnd])
        with self.torch.no_grad():
            results = self.builder.fold(self.model, spi, num_loops=loops, num_sampling_steps=steps,
                                        num_diffusion_samples=samples, seed=seed)
        res = results[0] if isinstance(results, (list, tuple)) else results
        lengths = [len(target_seq)] * copies + [len(binder_seq)]
        return res, lengths


class MockRunner:
    """Test-only stand-in (use --mock): deterministic fake PAE so the pipeline can be exercised anywhere."""
    def fold(self, target_seq, copies, binder_seq, msa_path, loops, steps, samples, seed):
        lengths = [len(target_seq)] * copies + [len(binder_seq)]
        n = sum(lengths)
        h = int(hashlib.sha1((binder_seq + str(seed)).encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(h)
        pae = np.full((n, n), 20.0)
        quality = 0.3 + 0.7 * (h % 1000) / 1000.0
        start = 0
        for L in lengths:
            pae[start:start + L, start:start + L] = 2.0
            start += L
        pae[-lengths[-1]:, :lengths[0]] = 20.0 - 16.0 * quality
        pae[:lengths[0], -lengths[-1]:] = 20.0 - 14.0 * quality
        pae += rng.normal(0, 0.5, pae.shape)
        res = type("R", (), {})()
        res.pae, res.iptm, res.ptm = np.clip(pae, 0.2, 31.75), quality, 0.8
        res.plddt = np.full(n, 70 + 20 * quality)
        res.complex = None
        return res, lengths


def build_runner(a):
    return MockRunner() if a.mock else ESMFold2Runner(a.model, kernels=a.kernels)


# =========================================================================== subcommands
def cmd_score(a):
    designs = read_designs(a.designs)
    targets = read_targets(a.targets)
    if a.tracks:
        keep = {parse_track(t) for t in a.tracks}
        designs = [d for d in designs if d["track"] in keep]
    k, n = (int(x) for x in a.shard.split("/"))
    designs = [d for i, d in enumerate(designs) if i % n == k]
    if a.limit:
        designs = designs[:a.limit]

    problems = []
    for d in designs:
        if d["track"] not in targets:
            problems.append(f"{d['design_id']}: no target defined for track {d['track']}")
        elif not set(d["sequence"]) <= STANDARD_AA or not d["sequence"]:
            problems.append(f"{d['design_id']}: sequence has non-standard characters")
    for p in problems[:20]:
        print("[skip]", p)
    designs = [d for d in designs if d["track"] in targets and d["sequence"] and set(d["sequence"]) <= STANDARD_AA]

    use_msa = any(targets[d["track"]]["msa"] and Path(targets[d["track"]]["msa"]).exists() for d in designs)
    a.copies = "assembly" if a.copies_mode == "assembly" else 1
    tag = config_tag(a, use_msa)
    print(f"{len(designs)} designs x {len(a.seeds)} seeds | config: {tag}")
    if a.dry_run:
        for d in designs[:5]:
            t = targets[d["track"]]
            print(" ", d["design_id"], "track", d["track"], "target", t["name"], "binder length", len(d["sequence"]),
                  "msa:", (t["msa"] if t["msa"] and Path(t["msa"]).exists() else "MISSING -> run the `msa` subcommand"))
        return

    out = Path(a.out)
    done = set()
    if out.exists():
        with open(out, newline="") as f:
            done = {(int(r["track"]), r["design_id"], int(r["seed"]), r["config"]) for r in csv.DictReader(f)}
    fields = ["track", "design_id", "seed", "ipsae", "ipsae_b2t", "ipsae_t2b", "ipsae_d0chn", "ipsae_d0dom",
              "iptm", "ptm", "plddt_binder", "binder_len", "per_chain_ipsae", "config", "seconds", "sequence"]
    new_file = not out.exists()
    runner = build_runner(a)
    fh = open(out, "a", newline="")
    wr = csv.DictWriter(fh, fieldnames=fields)
    if new_file:
        wr.writeheader()

    struct_dir = Path(a.save_structures) if a.save_structures else None
    if struct_dir:
        struct_dir.mkdir(parents=True, exist_ok=True)
    # CIRCUIT BREAKER. The except below is per-design on purpose - one bad design must not kill a
    # shard - but it also hides a dead GPU. Job 13516098_4 ran 54 minutes on an rtx_a4000, failed
    # all 33 designs it reached with the same CUSOLVER_STATUS_INTERNAL_ERROR (an out-of-memory
    # wearing a linalg costume), and wrote a zero-row CSV while looking healthy in squeue. If
    # nothing at all has succeeded after this many tries, the fault is the environment, not the
    # designs: give the slot back instead of burning the walltime.
    consec_fail, any_ok = 0, False
    for i, d in enumerate(designs, 1):
        t = targets[d["track"]]
        tseq = read_fasta_seq(t["fasta"])
        copies = t["copies"] if a.copies_mode == "assembly" else 1
        msa = t["msa"] if t["msa"] and Path(t["msa"]).exists() else ""
        if not msa and not a.mock:
            print(f"[warn] track {d['track']}: no target MSA file; predicting target single-sequence", file=sys.stderr)
        for seed in a.seeds:
            if (d["track"], d["design_id"], seed, tag) in done:
                continue
            t0 = time.time()
            try:
                res, lengths = runner.fold(tseq, copies, d["sequence"], msa, a.loops, a.steps, a.samples, seed)
                pae = extract_pae(res)
                if pae.max() <= 1.01:
                    print("[warn] PAE max <= 1: values may be normalised, not in angstrom", file=sys.stderr)
                sc = score_binder(pae, lengths, a.pae_cutoff, a.reduce)
                pl = extract_plddt(res)
                row = {"track": d["track"], "design_id": d["design_id"], "seed": seed,
                       "ipsae": round(sc["ipsae"], 5), "ipsae_b2t": round(sc["ipsae_b2t"], 5),
                       "ipsae_t2b": round(sc["ipsae_t2b"], 5), "ipsae_d0chn": round(sc["ipsae_d0chn"], 5),
                       "ipsae_d0dom": round(sc["ipsae_d0dom"], 5),
                       "iptm": round(extract_scalar(res, "iptm", "ipTM"), 4),
                       "ptm": round(extract_scalar(res, "ptm", "pTM"), 4),
                       "plddt_binder": round(float(pl[-len(d["sequence"]):].mean()), 3) if pl is not None else "",
                       "binder_len": len(d["sequence"]), "per_chain_ipsae": json.dumps(sc["per_chain_ipsae"]),
                       "config": tag, "seconds": round(time.time() - t0, 1), "sequence": d["sequence"]}
                if struct_dir and getattr(res, "complex", None) is not None:
                    (struct_dir / f"t{d['track']}_{d['design_id']}_s{seed}.cif").write_text(res.complex.to_mmcif())
            except Exception as e:     # keep going; record the failure
                print(f"[error] {d['design_id']} seed {seed}: {type(e).__name__}: {e}", file=sys.stderr)
                consec_fail += 1
                if a.give_up_after and not any_ok and consec_fail >= a.give_up_after:
                    fh.close()
                    sys.exit(f"[FATAL] {consec_fail} consecutive failures and no successful "
                             f"design: this is the node, not the designs. Last error above. "
                             f"Resubmit this shard on a different GPU.")
                continue
            consec_fail, any_ok = 0, True
            wr.writerow(row)
            fh.flush()
        if i % 10 == 0:
            print(f"  {i}/{len(designs)} designs done")
    fh.close()
    print("done ->", out)


def cmd_summarize(a):
    import statistics as st
    rows = list(csv.DictReader(open(a.scores, newline="")))
    groups = {}
    for r in rows:
        groups.setdefault((int(r["track"]), r["design_id"], r["config"]), []).append(r)
    out = []
    for (track, did, cfg), rs in groups.items():
        v = [float(r["ipsae"]) for r in rs]
        out.append({"track": track, "design_id": did, "n_seeds": len(v), "ipsae_mean": round(st.mean(v), 4),
                    "ipsae_std": round(st.pstdev(v), 4) if len(v) > 1 else 0.0, "ipsae_min": round(min(v), 4),
                    "ipsae_max": round(max(v), 4), "iptm_mean": round(st.mean(float(r["iptm"]) for r in rs), 4),
                    "plddt_binder_mean": round(st.mean(float(r["plddt_binder"]) for r in rs if r["plddt_binder"]), 2)
                    if any(r["plddt_binder"] for r in rs) else "",
                    "config": cfg, "sequence": rs[0]["sequence"]})
    key = {"mean": lambda r: r["ipsae_mean"], "min": lambda r: r["ipsae_min"],
           "robust": lambda r: r["ipsae_mean"] - r["ipsae_std"]}[a.rank_by]
    out.sort(key=lambda r: (r["track"], -key(r)))
    rank = {}
    for r in out:
        rank[r["track"]] = rank.get(r["track"], 0) + 1
        r["rank_in_track"] = rank[r["track"]]
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        wr.writeheader()
        wr.writerows(out)
    print(f"wrote {a.out} ({len(out)} designs, ranked by {a.rank_by})")
    for t in sorted({r["track"] for r in out}):
        top = [r for r in out if r["track"] == t][:3]
        print(f" track {t}: top ipsae_mean =", ", ".join(f"{r['design_id']}:{r['ipsae_mean']:.3f}" for r in top))


def cmd_targets_init(a):
    rows = []
    for info_path in sorted(Path(a.prep_dir).glob("*/info.json")):
        info = json.loads(info_path.read_text())
        d = info_path.parent
        olig = (info.get("oligomer") or "").lower()
        copies = {"dimer": 2, "trimer": 3, "tetramer": 4}.get(olig, 1)
        rows.append({"track": info["index"], "name": info["name"], "target_fasta": str(d / "construct.fasta"),
                     "msa_a3m": str(d / "target.a3m"), "copies": copies})
    if not rows:
        sys.exit(f"no */info.json under {a.prep_dir}")
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {a.out}:")
    for r in rows:
        print(f"  track {r['track']}: {r['name']}  copies(if scored as assembly)={r['copies']}")
    print("`copies` is only used with --copies-mode assembly. Ask the organizers how oligomers are scored.")


def cmd_msa(a):
    for t, r in sorted(read_targets(a.targets).items()):
        out = Path(r["msa"] or Path(r["fasta"]).with_name("target.a3m"))
        if out.exists() and not a.force:
            print(f"track {t}: {out} exists, skipping")
            continue
        seq = read_fasta_seq(r["fasta"])
        n = fetch_colabfold_msa(seq, out)
        print(f"track {t}: {r['name']} -> {out} ({n} sequences)")


def cmd_inspect(a):
    """Fold a tiny two-chain complex and describe the result object (to adapt extract_* helpers)."""
    runner = build_runner(a)
    t = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV"
    b = "EVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAA"
    res, lengths = runner.fold(t, 1, b, "", 3, 20, 1, 0)
    print("result type:", type(res))
    for name in sorted(n for n in dir(res) if not n.startswith("_")):
        try:
            v = getattr(res, name)
        except Exception:
            continue
        shape = getattr(_to_numpy(v) if hasattr(v, "shape") or hasattr(v, "detach") else None, "shape", None)
        print(f"  .{name:<28} {type(v).__name__:<18} {shape if shape is not None else ''}")
    pae = extract_pae(res)
    print("PAE shape:", pae.shape, "| expected", sum(lengths), "| min/max", float(pae.min()), float(pae.max()))
    print("ipSAE on this toy complex:", score_binder(pae, lengths)["ipsae"])


# ================================================================================ selftest
def _bruteforce_ipsae(pae, ia, ib, cutoff):
    best = 0.0
    for i in ia:
        js = [j for j in ib if pae[i, j] < cutoff]
        if not js:
            continue
        d0 = float(_d0_array(len(js)))
        best = max(best, sum(1.0 / (1.0 + (pae[i, j] / d0) ** 2) for j in js) / len(js))
    return best


def _write_synthetic_cif(path, lengths, rng):
    import gemmi
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(300, 300, 300, 90, 90, 90)
    model = gemmi.Model("1")
    for c, L in enumerate(lengths):
        cid = "ABCDEFGH"[c]
        ch = gemmi.Chain(cid)
        pos = rng.normal(0, 5, 3) + 40 * c
        for i in range(L):
            res = gemmi.Residue()
            res.name = "ALA"
            res.seqid = gemmi.SeqId(i + 1, " ")
            res.label_seq = i + 1
            res.subchain = cid
            res.entity_type = gemmi.EntityType.Polymer
            pos = pos + rng.normal(0, 1.5, 3)
            for nm, el, off in (("N", "N", (-1.2, 0, 0)), ("CA", "C", (0, 0, 0)), ("C", "C", (1.2, 0.3, 0)),
                                ("O", "O", (1.5, 1.4, 0)), ("CB", "C", (0, -1.0, 1.2))):
                at = gemmi.Atom()
                at.name, at.element, at.occ, at.b_iso = nm, gemmi.Element(el), 1.0, 20.0
                at.pos = gemmi.Position(*(pos + np.array(off)))
                res.add_atom(at)
            ch.add_residue(res)
        model.add_chain(ch)
    st.add_model(model)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))


def cmd_selftest(a):
    rng = np.random.default_rng(0)
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")

    # 1. vectorised == brute force
    L = [60, 35]
    pae = rng.uniform(1, 28, (95, 95))
    ia, ib = np.arange(60, 95), np.arange(0, 60)
    v = ipsae_directional(pae, ia, ib, 10.0)["ipsae"]
    bf = _bruteforce_ipsae(pae, ia, ib, 10.0)
    check("vectorised ipSAE equals brute-force loops", abs(v - bf) < 1e-9, f"({v:.6f} vs {bf:.6f})")

    # 2. behaviour: better interface PAE -> higher ipSAE; no confident pairs -> 0
    good, bad = np.full((95, 95), 25.0), np.full((95, 95), 25.0)
    good[60:, :60] = 3.0
    good[:60, 60:] = 3.0
    bad[60:, :60] = 12.0
    bad[:60, 60:] = 12.0
    s_good, s_bad = (score_binder(m, L)["ipsae"] for m in (good, bad))
    check("low interface PAE scores higher than high", s_good > s_bad, f"({s_good:.3f} > {s_bad:.3f})")
    check("no PAE below cutoff gives 0", score_binder(np.full((95, 95), 25.0), L)["ipsae"] == 0.0)

    # 3. chain-reduction logic for a 2-copy target
    pae3 = np.full((60 + 60 + 35, 60 + 60 + 35), 25.0)
    pae3[120:, :60] = 3.0     # binder contacts copy 1 only
    pae3[:60, 120:] = 3.0
    r = score_binder(pae3, [60, 60, 35], reduce="max")
    m = score_binder(pae3, [60, 60, 35], reduce="min")
    check("reduce=max sees the contacted copy, reduce=min the empty one", r["ipsae"] > 0.3 and m["ipsae"] == 0.0)

    # 4. MSA cleaning
    q = "ACDEFGHIK"
    raw = ">q\x00\nACDEFGHIK\n>h1\nACDEFGHIK\n>h2\nAcCDEFGHIKll\n>h3\nACDE\n"
    cleaned, n = clean_a3m(raw, q)
    check("a3m cleaning keeps full-length rows only", n == 3 and ">h3" not in cleaned, f"({n} rows)")

    # 5. optional: compare with Dunbrack's reference script
    if a.reference_ipsae:
        try:
            import gemmi  # noqa: F401  (needed to write the synthetic test structure)
        except ImportError:
            print("[skip] reference comparison needs `pip install gemmi`")
        else:
            for trial in range(3):
                lens = [int(rng.integers(40, 90)), int(rng.integers(30, 70))]
                n_tot = sum(lens)
                base = rng.uniform(3, 30, (n_tot, n_tot))
                base[:lens[0], :lens[0]] = 2.0
                base[lens[0]:, lens[0]:] = 2.0
                patch = rng.uniform(1, 9, (lens[1], 18))
                base[lens[0]:, :18] = patch
                base[:18, lens[0]:] = rng.uniform(1, 9, (18, lens[1]))
                while True:
                    work = Path(tempfile.mkdtemp(prefix="ipsaetest_"))
                    if "pae" not in str(work):
                        break
                _write_synthetic_cif(work / "model.cif", lens, rng)
                np.savez(work / "pae_model.npz", pae=base)
                subprocess.run([sys.executable, a.reference_ipsae, str(work / "pae_model.npz"),
                                str(work / "model.cif"), "10", "10"], check=True, capture_output=True)
                txt = [l for l in (work / "model_10_10.txt").read_text().splitlines() if l.strip()]
                hdr = txt[0].split()
                ref = {}
                for line in txt[1:]:
                    f = line.split()
                    if len(f) > 8 and f[4] in ("asym", "max"):
                        ref[(f[0], f[1], f[4])] = dict(zip(hdr[5:8], map(float, f[5:8])))
                ia, ib = np.arange(0, lens[0]), np.arange(lens[0], n_tot)
                ab, ba, mx = ipsae_pair(base, ib, ia, 10.0)       # binder (B) aligned -> A
                r_ba = ref[("B", "A", "asym")]
                r_ab = ref[("A", "B", "asym")]
                good = (abs(ab["ipsae"] - r_ba["ipSAE"]) < 1e-4 and abs(ba["ipsae"] - r_ab["ipSAE"]) < 1e-4
                        and abs(ab["ipsae_d0chn"] - r_ba["ipSAE_d0chn"]) < 1e-4
                        and abs(ab["ipsae_d0dom"] - r_ba["ipSAE_d0dom"]) < 1e-4)
                check(f"matches Dunbrack ipsae.py (trial {trial + 1})", good,
                      f"(mine B->A {ab['ipsae']:.5f} / ref {r_ba['ipSAE']:.5f}; "
                      f"A->B {ba['ipsae']:.5f} / ref {r_ab['ipSAE']:.5f})")
    else:
        print("[info] pass --reference-ipsae /path/to/ipsae.py (from github.com/DunbrackLab/IPSAE) to compare "
              "against the reference implementation")
    sys.exit(0 if ok else 1)


# ===================================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_model_args(p):
        p.add_argument("--model", default=DEFAULTS["model"], help="HF id (ESMFold2, not -Fast: Fast has no MSA mode)")
        p.add_argument("--kernels", choices=["none", "fused"], default="none")
        p.add_argument("--mock", action="store_true", help="test-only fake predictor")

    p = sub.add_parser("selftest")
    p.add_argument("--reference-ipsae")
    p.set_defaults(fn=cmd_selftest)

    p = sub.add_parser("targets-init")
    p.add_argument("--prep-dir", required=True)
    p.add_argument("--out", default="targets.csv")
    p.set_defaults(fn=cmd_targets_init)

    p = sub.add_parser("msa")
    p.add_argument("--targets", required=True)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_msa)

    p = sub.add_parser("inspect-model")
    add_model_args(p)
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("score")
    add_model_args(p)
    p.add_argument("--designs", required=True)
    p.add_argument("--targets", required=True)
    p.add_argument("--out", default="scores.csv")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="official scoring uses 1 seed; use several to see variance")
    p.add_argument("--loops", type=int, default=DEFAULTS["loops"], help="trunk recycles (organizers: unknown)")
    p.add_argument("--steps", type=int, default=DEFAULTS["steps"], help="diffusion sampling steps (organizers: unknown)")
    p.add_argument("--samples", type=int, default=DEFAULTS["samples"], help="rules say 1 sample")
    p.add_argument("--pae-cutoff", dest="pae_cutoff", type=float, default=DEFAULTS["pae_cutoff"])
    p.add_argument("--reduce", choices=["max", "min", "mean"], default="max", help="combine several target chains")
    p.add_argument("--copies-mode", choices=["single", "assembly"], default="single",
                   help="fold one target chain (default) or the full oligomer from targets.csv `copies`")
    p.add_argument("--tracks", nargs="*")
    p.add_argument("--shard", default="0/1", help="K/N: process every N-th design starting at K")
    p.add_argument("--give-up-after", type=int, default=5,
                   help="abort if this many designs fail in a row with none ever succeeding "
                        "(0 disables); catches a dead GPU instead of running out the walltime")
    p.add_argument("--limit", type=int)
    p.add_argument("--save-structures")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("summarize")
    p.add_argument("--scores", required=True)
    p.add_argument("--out", default="summary.csv")
    p.add_argument("--rank-by", choices=["mean", "min", "robust"], default="mean",
                   help="robust = mean - std over seeds")
    p.set_defaults(fn=cmd_summarize)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
