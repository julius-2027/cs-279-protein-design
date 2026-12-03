# Track 7 (IL-7Rα, minibinder) — design method summary

Changjiang Cup 2026 Global AI Protein Design Challenge, §4(3) submission package item (2).

*Placeholders in square brackets must be filled in before submission.*

---

## 1. Summary

Twenty de novo minibinders against IL-7Rα (CD127) were produced with a two-stage pipeline: a
generative design-and-screen stage using BoltzGen, followed by an independent rescoring stage
that reproduces the selection score defined in rules §5(2) as closely as the published text
allows. Designs were then filtered for novelty, sequence diversity, and developability
liabilities. No experimental data were used at any point.

| | |
|---|---|
| Target | IL-7Rα (CD127), UniProt P16871-1, Glu21–Asp239 |
| Molecule type | minibinder, one chain, 40–100 aa |
| Designs generated | 10,000 |
| Designs rescored under §5(2) conditions | all 10,000 |
| Designs submitted | 20 |
| Experimental input | none |

## 2. Design generation

**Tool.** BoltzGen (main branch, `protein-anything` protocol), with SolubleMPNN for inverse
folding and ESMFold2 for structure-based scoring. All model weights are public and were used
without fine-tuning. No training data were added.

**Target preparation.** The target was taken from PDB `3DI3` chain B, the reference structure
named in the brief. The whole chain was used; nothing was cropped, on disk or in the design
specification. A cropped target makes refolding solve a different problem from the one the
assay measures.

**Epitope arms.** Four independent binding hypotheses were run in parallel rather than
committing to one site:

| arm | rationale |
|---|---|
| `il7_site` | the IL-7 binding interface, the site with the strongest literature support |
| `d1_distal` | membrane-distal face of domain D1 |
| `d2_distal` | membrane-distal face of domain D2 |
| `free` | no epitope constraint; BoltzGen chooses the site |

Running an unconstrained arm alongside three hypothesis-driven ones was deliberate: it tests
whether the epitope restraints help or merely restrict the search. **The restraints did not
win.** Normalising for each arm's own design count, the unconstrained arm had the highest
yield of any arm:

| arm | designs | selected | per 1,000 designs |
|---|---|---|---|
| `free` (unconstrained) | 3,000 | 8 | **2.7** |
| `il7_site` | 2,500 | 6 | 2.4 |
| `d1_distal` | 3,500 | 6 | 1.7 |
| `d2_distal` | 1,000 | 0 | 0 |

Normalisation is necessary because the arms were weighted rather than sampled evenly, so raw
per-arm counts differ by up to 3.5x and are not comparable. On the normalised figures the
unconstrained arm outperformed all three hypothesis-driven ones, and the `d2_distal` hypothesis
produced nothing selectable — see **Selection** for the independent evidence against that arm.

**Scale.** 10,000 designs in 100 chunks of 100, distributed over a Slurm cluster, allocated
across the arms as 35 / 30 / 25 / 10. All 100 chunks completed.

An earlier version of this document reported 8,600 designs. That figure was wrong, and the
error is worth recording because it is a failure mode of the pipeline rather than of the
method: the table that pools per-chunk results was built from a snapshot of the output tree
taken while the run was still going, and the fourteen chunks that finished after that moment
were never added. The designs existed on disk the whole time. They were found by auditing
planned against realised chunk counts, rescored, and three of them are in the submitted set.

## 3. Scoring under rules §5(2)

Rules §5(2) specifies: *structures predicted with ESMFold2 and scored with ipSAE, using 1 seed,
1 sample, and no template; MSA used only for the target sequence, not for the designed protein.*

BoltzGen's internal ESMFold2 scoring does not meet this specification — it hard-disables the MSA
for both chains and defaults to 5 samples. It was therefore used only as a **screen**, and the
shortlist was rescored with an independent implementation that matches §5(2).

**Screen.** BoltzGen's ESMFold2 step, reconfigured to 1 diffusion sample to match §5(2)'s "1
sample". The effect of this change was measured rather than assumed: over 300 designs, the
best of 5 samples exceeded the mean of 5 by a median of 0.0065 (p90 0.012, max 0.031), so
scoring 1 sample costs almost nothing while removing a selection bias not present in §5(2).

**The screen was validated, not assumed.** Using a screen that does not match §5(2) to choose
what to score under §5(2) risks discarding good designs before they are ever measured. Rather
than argue the point, the entire library was scored: **all 10,000 track-7 designs carry a
§5(2) score**, not only the shortlist the screen selected.

The screen was a good filter and not a sufficient one. Tracing the submitted 20 back to the
stage at which each design was first scored:

| first scored as part of | designs in the final 20 |
|---|---|
| the screen's shortlist | 13 |
| the full-library rescore of designs the screen had rejected | 4 |
| the fourteen chunks missing from the pooled table (see **Scale**) | 3 |

**Seven of the twenty — 35% of the submission — come from designs the screen would never have
sent for §5(2) scoring.** The shortlist was roughly 10% of the library and recovered about 9x
more good designs than chance, so it was genuinely enriching; it also missed a third of the
final set. Both statements are true and only the second is actionable, which is why the whole
library was scored.

**Rescoring.** Designs were rescored with a standalone implementation using:

- ESMFold2 (`biohub/ESMFold2`), 1 seed, 1 sample, no template
- an MSA attached to the target chain only; the designed chain is given depth 1
- target MSA from the ColabFold MMseqs2 API (1,032 sequences for the official construct)
- 20 trunk recycles, 200 diffusion steps
- ipSAE computed with a PAE cutoff of 10 Å

The ipSAE implementation is a vectorised reimplementation of Dunbrack's `ipsae.py` and is
checked against it by an automated self-test.

**Parameters §5(2) does not specify.** The rules do not state the number of recycles or
sampling steps, the ipSAE d0 variant, the PAE cutoff, or how the target MSA is built. Recycles
and steps were set to 20/200 to match the screening stage, so that the only difference between
screen and rescore is the MSA and the difference in score is attributable. The other choices are
recorded above.

These choices are not cosmetic. Scoring the same 434 designs against two target constructs that
differ only at disordered termini moved the ranking substantially (see **Target construct**
below). We therefore do not claim that our ipSAE values will reproduce exactly under the
committee's implementation, and the selection below is built to be robust to that rather than to
assume it away.

**Target construct.** Designs were generated against the resolved portion of `3DI3` chain B
(193 residues, Asp37 onward). The brief specifies the target as UniProt P16871-1 Glu21–Asp239
(219 residues) and states that reference structures are illustrative only. Final scoring was
therefore repeated against the full UniProt range, which adds 16 N-terminal and 10 C-terminal
residues and one position (UniProt 66, `T` in `3DI3`, `I` in P16871-1) outside every designed
epitope.

The two rankings were then compared directly on the 434 designs scored under both, and the
difference is larger than a length-normalisation argument would predict:

| | track 7 |
|---|---|
| top-20 overlap | 13 / 20 |
| Spearman rho | 0.864 |
| rank movement | median 24, p90 85, max 403 |
| score shift (official − CIF) | mean +0.010, sd 0.132 |

The mean shift is near zero but the spread is not: individual designs move by up to 0.43 ipSAE,
and some move to or from exactly 0.000, meaning no interface survived the PAE cutoff in one case
and did in the other. So this is not a monotone rescaling from the change in d0; adding 26
terminal residues and rebuilding the target MSA changes which complexes the model finds. Final
scores are reported against the official construct, and the selection below additionally
requires a design to score well under both.

## 4. Selection

**Ranking metric: direction-minimum ipSAE.** ipSAE is asymmetric — scoring from the binder's
frame and from the target's frame give different values — and §5(2) does not say which
direction is used. Because max ≥ min by construction, a design ranked on the minimum scores at
least that value under either convention, and `min(max, min) ≡ min`, so the minimum is robust to
the convention with no residual case. Ranking on the maximum instead would have changed 8 of the
top 20. This also matches BoltzGen's own selection metric, `esmfold2_ipsae_min`.

The gap between the two directions was used as a secondary quality signal: the submitted designs
have a median gap of 0.013 (range 0.0005 to 0.067), indicating that both chains are confidently
placed relative to each other rather than one chain carrying the score.

**Self-consistency gate.** Before ranking, every design had to refold into the complex it was
designed as. The criterion is the binder's backbone RMSD between the designed structure and the
Boltz-2 refold **with the target held fixed** (`bb_target_aligned_rmsd_design` < 2.5 Å), which
2,485 of 10,000 designs passed. The target-aligned form matters: superposing the whole complex
instead lets a correctly folded binder docked in the wrong place pass. One design scoring 0.864
had a whole-complex RMSD of 1.40 Å and a target-aligned RMSD of 2.85 Å — a docking error of
nearly 3 Å that the pooled measure concealed. ipSAE is computed on the model's own structure and
cannot detect this, so the gate is independent information rather than a second opinion on the
same number.

**Novelty and format (§4(1), §4(2)).** Every shortlisted design was checked for: length within
40–100 aa; the 20 standard amino acids only; no signal peptide, tag, Fc, or other fusion;
duplication within the submission; and sequence identity to known binders for this target.
Identity was computed under several plausible definitions of "identity" and "coverage" and
judged by the worst case. All 300 shortlisted designs passed, with the closest match to a known
binder at 34% identity. References were assembled from the PDB and SAbDab; the committee's
frozen reference set is authoritative.

**Native-ligand check.** Each design was aligned against the chains that partner IL-7Rα in
public structures, to confirm that no design is a restatement of IL-7 itself. The highest
identity observed was 40%.

**Diversity.** Designs were clustered by pairwise sequence identity and at most one design was
taken per cluster. Among the 150 top-ranked designs no two exceeded 80% identity, so all 150
were already independent families and the clustering step removed nothing. The submitted set has
pairwise identity of 0.12 minimum, 0.29 median, 0.46 maximum over its 190 pairs, and spans 3 of
the 4 epitope arms. Under §7(1)2 only a team's single best design enters the ranking, so the set
is deliberately spread across independent binding hypotheses rather than refining one.

**Developability.** Sequences were screened against twelve motif-level liabilities: any
cysteine, unpaired cysteine, non-standard residue, hydrophobic run of ≥6 residues, homopolymer
tract, positive GRAVY, N-linked glycosylation sequon, deamidation and isomerisation motifs, low
net charge, near-neutral isoelectric point, and a methionine-aminopeptidase-resistant start.
Because the expression host is not specified in the brief, the screen is the union of what
would matter in *E. coli* and in mammalian cells — cysteines because the *E. coli* cytoplasm is
reducing and a free thiol dimerises or scrambles, glycosylation sequons because a glycan in a
mammalian-expressed binder could sit in the interface.

Excluding on all twelve was affordable and so was done: it cost 0.018 ipSAE at the twentieth
pick, against a measured construct-to-construct standard deviation of 0.13 (see **Target
construct**), and left the arm spread unchanged. **All 20 submitted designs carry none of the
twelve flags.** None of these motifs was enriched among high-scoring designs — each flag class
had a lower mean ipSAE than unflagged designs — so the screen is not acting against the
ranking. It remains an advisory pre-synthesis screen, not a prediction of the §8 indicators.

**Disulfides (§4(1)).** No submitted design contains a cysteine.

## 5. What was not done

Stated so the method is not over-read:

- No experimental data of any kind were used, and no submitted sequence has a prior wet-lab
  result against this target.
- ipSAE is a prediction-confidence measure computed on ESMFold2's own structure. It is evidence
  of a self-consistent complex, not of affinity.
- Only one seed was scored, per §5(2). Seed-to-seed variation was bounded indirectly by the
  5-sample measurement in §3 rather than measured directly.
- Developability was screened by sequence motif only. No structural aggregation prediction,
  expression test, or stability calculation was performed.

## 6. Reproducibility

All design tools are public: BoltzGen, SolubleMPNN, ESMFold2, ColabFold MMseqs2, ANARCII,
Biopython. No model weights were trained or fine-tuned. The scoring, ranking, novelty and
selection scripts were written for this entry and can be released on request.

---

**Team:** [name] · **Track:** 7 (IL-7Rα, minibinder) · **Designs submitted:** 20
