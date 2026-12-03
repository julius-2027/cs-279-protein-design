# De novo minibinders for IL-7Rα — CS279 final project

Code for the Changjiang Cup 2026 track-7 entry: 10,000 de novo minibinder designs against
IL-7Rα, scored under the competition's rules §5(2), filtered and ranked down to 20 submitted
sequences.

Every command below was actually run. Steps are in dependency order; later steps consume the
outputs of earlier ones. GPU requirements are marked.

---

## Layout

```
targets/              target preparation from UniProt + PDB (prep_targets.py)
binderdesign_3/       the version that produced the submission
  run/                  Slurm scripts, analysis, ranking, selection
  epitopes/             one binder.yaml per design arm
binderdesign_1/, _2/  earlier iterations, superseded
rescore_work/         working copy of the scripts used for the rescore stage on the cluster,
                      plus the ranking and selection CSVs
```

`binderdesign_1/` and `binderdesign_2/` are kept only to show how the pipeline evolved. Nothing
in the submission depends on them.

**Not in this archive:** BoltzGen itself (public, pinned below), the 10,000 designs' structural
output (`out/`, hundreds of MB), job logs, and downloaded PDB/CIF files. Everything here is
code plus the small CSVs needed to trace a submitted sequence back to its scores.

---

## Environment

Two environments, because ESMFold2 and BoltzGen have incompatible dependency pins.

```bash
conda create -n bgx_main python=3.12
conda activate bgx_main
git clone https://github.com/HannesStark/boltzgen && cd boltzgen
git checkout 6472b44        # the commit used for every result reported
pip install -e .
```

The ESMFold2 runtime (`esm==3.4.1.post1`) installs itself into an isolated interpreter the
first time it is needed, cached under `~/.cache/uv`. Resolving it imports `boltzgen`, which on
a slow filesystem can take several minutes with no output — that is normal, not a hang. The
path is stable, so it can be passed directly to skip the import:

```bash
grep -h '=== esm interpreter' ~/slurmlogs/bgx_rescore_*.out | sort -u
```

Model weights download from HuggingFace on first use: `boltzgen/boltzgen-1` (snapshot
`c1be29e1`) and `biohub/ESMFold2` (snapshot `69869f73`).

---

## 1. Target preparation — CPU

Downloads the UniProt sequence and reference structure for each of the 7 targets, keeps the
chains the brief names, drops waters/ligands/hydrogens/altlocs, aligns each chain to UniProt so
the PDB's author numbering never has to be trusted, and renumbers 1..N.

```bash
cd targets
python prep_targets.py targets.txt --out targets_out
```

Writes `targets_out/t7_il_7r/` with `target.cif`, `construct.fasta` (the full 219-residue
UniProt range), `residue_map.csv` (cif index ↔ UniProt position — needed later to translate
epitope numbering) and `info.json`.

For track 7 this reports 193 of 219 residues resolved, 99.5% identity to UniProt (one
mismatch, UniProt 66 `I`→`T`), zero internal gaps.

## 2. Epitope arms — CPU

Defines four design arms: three hand-picked epitopes transferred from known complexes, plus one
unconstrained arm.

```bash
cd binderdesign_3
python make_epitope_targets.py --prep-dir ../targets/targets_out --out epitopes --unconstrained
```

For each arm it counts partner heavy atoms within 5 Å on the reference complex, transfers those
positions onto `target.cif` by sequence alignment, drops interface residues within 18 Å of a
committee tag anchor, and narrows what remains to a paratope-sized patch (top 15 by contact
count, all within 15 Å of the highest-contact residue).

Writes `epitopes/<arm>/binder.yaml` and a human-readable `epitope_report.txt` per arm.

## 3. Design generation — **GPU**, ~29–47 s/design

The 7-step BoltzGen pipeline, 100 designs per array task, 100 tasks.

```bash
cd $SCRATCH/boltzgen
mkdir -p ~/slurmlogs
sbatch --array=1-100%25 binderdesign_3/run/t7_production.sbatch
```

Task index maps to arm and chunk via `ARMS`/`NCHUNK` in the script: tasks 1–35 `d1_distal`,
36–65 `free`, 66–90 `il7_site`, 91–100 `d2_distal`. Each task writes
`out/t7prod/<arm>/<chunk>/` and re-running is safe — a task whose
`final_ranked_designs/all_designs_metrics.csv` exists exits immediately.

## 4. Pool the per-chunk metrics — CPU

```bash
cd binderdesign_3
python run/analyze_t7.py --root $SCRATCH/boltzgen/out/t7prod --out run/t7_all
```

Writes `t7_all_designs.csv`: one row per design with BoltzGen's own screen scores and
self-consistency RMSDs, and prints per-arm score distributions and the ipSAE direction-convention
report.

> **Run this only after every chunk has finished.** Building it mid-run is what caused the
> submission to nearly miss 1,400 designs: the pooled table was a snapshot taken while the last
> 14 chunks were still going, and they were silently absent for days. Cross-check
> `designs ÷ 100` against the number of array tasks you submitted.

## 5. Official §5(2) construct and target MSA — CPU, network

BoltzGen scores against the *resolved* part of the structure; the brief defines the target by
UniProt accession and range. These differ by 26 residues for track 7, which measurably changes
the ranking, so the official construct is built separately.

```bash
cd binderdesign_3
python run/build_targets_official.py --out-dir targets_official --out targets_official.csv --tracks 7
python esmfold2_ipsae_score.py msa --targets targets_official.csv
```

The MSA step queries the ColabFold MMseqs2 API (1,032 sequences for the 219-residue construct)
and caches the A3M beside the construct FASTA. Run it on a login node, not in a job.

## 6. Rescore under rules §5(2) — **GPU**, ~11 s/design on an RTX PRO 6000

ESMFold2, 1 seed, 1 sample, no template, MSA on the target chain only. This is an independent
implementation, not BoltzGen's internal scoring, which disables the MSA.

```bash
cd ~/rescore_work      # holds the scripts, targets_official/, and the designs CSVs
DRYRUN=1 PER_SHARD=400 ./submit_rescore.sh rescore_designs.csv $HOME/rescore_v2
PER_SHARD=400 ./submit_rescore.sh rescore_designs.csv $HOME/rescore_v2
```

`submit_rescore.sh` sizes the shard count and walltime from one number so they cannot disagree,
splits the array across the three GPU models that can actually run ESMFold2, always passes
`TARGETS` explicitly, and refuses to write into a directory that already holds results.

Verify the construct as soon as the first shard starts — this is the check that catches a
silently wrong target:

```bash
grep -h '=== target track' ~/slurmlogs/bgx_rescore_*.out | sort -u
# want: t6 = 182 aa, t7 = 219 aa
```

The same command was run three times, into three directories, as coverage expanded:

```bash
# 1,094-design screen shortlist
PER_SHARD=400 ./submit_rescore.sh rescore_designs.csv $HOME/rescore_v2
# the 8,021 designs the screen had rejected
PER_SHARD=400 ./submit_rescore.sh rescore_expand.csv  $HOME/rescore_expand
# the 1,400 recovered in step 4's audit
PER_SHARD=200 ./submit_rescore.sh rescore_missing.csv $HOME/rescore_missing
```

`rescore_expand.csv` and `rescore_missing.csv` are emitted by `expand_shortlist.py` (below),
which writes out every design that has no §5(2) score yet.

## 7. Diagnostics — CPU

Neither is required to produce the submission; both are reported in the write-up.

```bash
# does the BoltzGen screen predict the official score well enough to filter on?
python expand_shortlist.py --designs t7_all_designs.csv --official ranked_all.csv \
    --emit rescore_missing.csv --n 0

# how much does the 193-aa vs 219-aa construct change the ranking?
python compare_rankings.py --a ranked.csv --b ranked_official.csv --top 20 \
    --label-a CIF --label-b OFFICIAL --emit-robust ranked_robust.csv
```

## 8. Master table — CPU

Joins the §5(2) scores onto BoltzGen's per-design metrics, one row per design.

```bash
cd ~/rescore_work
python build_master.py --metrics-root $SCRATCH/boltzgen/out/t7prod \
    --out master_t7.csv --preview 25
```

Prints coverage per column and refuses to proceed if the score files mix configurations.
Unscored designs get a **blank** `dmin_mean`, never a zero — ipSAE 0.0 is a real score meaning
no residue pair survived the PAE cutoff, and ~45% of designs genuinely score it.

`$SCRATCH` is set inside the Slurm scripts but not exported in the login shell, so pass
`--metrics-root` explicitly or let the script auto-discover it.

## 9. Selection — CPU

```bash
cd ~/rescore_work

# self-consistency gate: binder must refold within 2.5 A of its designed pose, target fixed
python - <<'PY'
import csv
rows = list(csv.DictReader(open('master_t7.csv', newline='')))
keep = [r for r in rows
        if r['dmin_mean'] and r['bb_target_aligned_rmsd_design']
        and float(r['bb_target_aligned_rmsd_design']) < 2.5]
keep.sort(key=lambda r: -float(r['dmin_mean']))
w = csv.DictWriter(open('master_gated.csv', 'w', newline=''),
                   fieldnames=list(rows[0]), lineterminator='\n')
w.writeheader(); w.writerows(keep)
print(len(keep), 'of', len(rows), 'designs pass the gate')
PY

# novelty against known IL-7Ra binders (references fetched once, see below)
head -301 master_gated.csv > novelty_in.csv
python novelty_check.py check --designs novelty_in.csv --refs refs \
    --out novelty_v2.csv --tracks 7

# pick 20: one per 80%-identity cluster, best ipSAE first, liabilities excluded
python select_candidates.py --ranked master_gated.csv --novelty novelty_v2.csv \
    --tracks 7 --consider 150 --pick 20 --out candidates.csv \
    --exclude-liabilities nonstandard,cys,odd-cys,hydrophobic-run,homopolymer,gravy,nglyc,deamid,isomer,lowcharge,pI,met-
```

The reference set for novelty is built once:

```bash
python novelty_check.py fetch-refs --prep-dir ../targets/targets_out --refs refs
```

`--exclude-liabilities` lists twelve flags; `cys` and `odd-cys` must both appear because the
match is by prefix and `odd-cys` does not start with `cys`. The set is the union of liabilities
relevant to *E. coli* and to mammalian expression, since the brief does not name the host.

`candidates.csv` keeps all 150 considered designs with `picked=yes` on the chosen 20, so the
decision stays auditable.

## 10. Submission file — CPU

```bash
python - <<'PY'
import csv
rows = [r for r in csv.DictReader(open('candidates.csv', newline='')) if r['picked'] == 'yes']
rows.sort(key=lambda r: -float(r['dmin']))
with open('submission_t7.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['name', 'sequence'])
    for i, r in enumerate(rows, 1):
        w.writerow(['%02d_%s' % (i, r['design_id'].replace(':', '_')), r['sequence']])
PY
```

Colons are stripped from the design IDs because they break spreadsheet importers; the rank
prefix keeps the file sorted by ipSAE while staying traceable to `candidates.csv`.

## 11. Figures — CPU

Scatter and ECDF plots come from the notebook in `rescore_work/`. Structure panels:

```bash
cd binderdesign_3
pymol run/view_t7_figure.py                                     # 12-panel figure set
T7FIG_CIFS=figure20/cifs T7FIG_PER_ARM=99 pymol run/view_t7_figure.py   # all 20 submitted
```

Arrow keys navigate, `↑` zooms the epitope, `F3` jumps to the arm's known complex. `save_all()`
writes PNGs; `T7FIG_SAVE=1 pymol -cq run/view_t7_figure.py` does it headless.

The script needs the design CIFs staged locally with `:` replaced by `-` in the filenames, since
Windows and DrvFs reject colons.

---

## Verifying the result

```bash
python esmfold2_ipsae_score.py selftest     # ipSAE implementation vs a brute-force reference
```

To trace any submitted sequence back to its evidence, join on `design_id`:
`submission_t7.csv` → `candidates.csv` → `master_t7.csv` → the per-shard score CSVs.

## Reported figures, and where they come from

| claim | source |
|---|---|
| 10,000 designs, all §5(2) scored | `build_master.py` coverage report |
| 2,485 pass the 2.5 Å self-consistency gate | step 9, gate script |
| 20 submitted, 56–90 aa, zero cysteines | `candidates.csv`, `picked=yes` |
| closest known binder 34%, closest natural partner 40% | `novelty_v2.csv`, `candidates.csv` |
| per-step seconds per design | parsed from `~/slurmlogs/bgx_t7_*.out` |
