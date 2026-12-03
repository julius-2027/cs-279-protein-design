# Production runbook

Deadline: **2026-11-30 07:59 PT** (2026-11-30 23:59:59 UTC+8). Registration closes with it.

The pilot is done: 28 arms x 100 designs, ~2,700 scored, 40 final per arm, ranked on the
**Boltz-2 proxy**. The competition ranks on **ESMFold2 ipSAE, 1 seed, 1 sample, no template**
(rules 5(2)). Everything below exists to close that gap and to spend the remaining GPU time
where it buys the most.

---

## 0. Triage, before anything is submitted (2 minutes, login node)

The whole plan branches on one question: **does the installed BoltzGen write
`source_context`?** ESMFold2 scoring needs that map, and `docs/esmfold2.md` is explicit that
folders generated without it must be regenerated or given hand-built sidecars. If the answer
is no, the 2,700 pilot designs can never be scored on the competition's metric, and neither
can anything generated tonight by the same binary.

```bash
source /fastscratch/$USER/boltzgen/env_beocat.sh
python -c "import importlib.metadata as m; print('boltzgen', m.version('boltzgen'))"
python -c "import boltzgen.task.esmfold2 as e; print('esmfold2 task present:', e.__file__)"
boltzgen run --help | grep -c esmfold2_scoring      # 0 = too old, upgrade before launching
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader   # need a CUDA 13 driver
df -h /fastscratch/$USER                            # ESMFold2 wants ~33 GB free
sinfo -N -o "%N %m %G" | sort -u -k2 | head         # what memory the nodes actually have
```

If `esmfold2_scoring` is absent, install the 0.3.2 checkout that is already on disk:

```bash
pip install -e /fastscratch/$USER/boltzgen/boltzgen_repo      # or wherever the repo landed
boltzgen run --help | grep -c esmfold2_scoring                # must now be >= 1
```

---

## 1. Read the pilot (login node, minutes, no GPU)

```bash
cd $BG_DIR/binderdesign_3

# measured seconds/design and peak VRAM per arm, from the logs
python -I run/calibrate_pilot.py "/fastscratch/$USER/boltzgen/logs/bg_pilot_*.out" \
    --out run/calibration.csv

# pool every design, print the per-arm quality table, write the novelty input
python -I run/collect_designs.py --root $BG_DIR/out/pilot --arms run/arms.tsv \
    --out run/designs_pilot

# novelty: PASS / NEAR / FAIL per design against the curated reference sets
python novelty_check.py check --designs run/designs_pilot_novelty_in.csv \
    --refs refs --out run/novelty_pilot.csv
```

`collect_designs.py` prints which column it ranked on. If it says
`NOTE: ranking on the Boltz-2 proxy`, every number in that table is a proxy for the number
that decides selection - useful for allocating the production budget, not for choosing the
final 20.

---

## 2. Size production against real throughput

```bash
python -I run/make_prod_plan.py --arms run/arms.tsv \
    --quality run/designs_pilot_by_arm.csv \
    --calibration run/calibration.csv \
    --track-designs 1=7000,2=7000,3=2000,4=1000,5=5000,6=10000,7=10000 \
    --chunk 150 --out run/prod_plan.tsv
```

Cost per design differs by **8x** between the cheapest arm and the TfR1 dimer, so a flat
10,000 per track spends most of the campaign on the most expensive target. The numbers above
buy 10,000 on the two cheap tracks and taper the rest; change them and re-run, the planner
prints the GPU-hours and the wall clock before anything is submitted.

`--track-designs` totals are per TRACK and are split between that track's arms in proportion
to pilot tail rate, with a floor of a third of an even share so no epitope is zeroed out.

---

## 3. Canary, then launch (do not skip the canary)

```bash
# ONE task of the cheapest tier. Read the log before submitting the rest.
sbatch --array=1-1 --gres=gpu:l40s:1 --mem=96G --time=06:00:00 \
    run/production_array.sbatch small

# then the lines make_prod_plan.py printed, one per tier
```

In parallel, two independent canaries answer the ESMFold2 questions. Both are cheap and
neither blocks the design array:

```bash
# A: can the EXISTING pilot designs be rescored? (answers the source_context question)
printf 'tier\ttask_id\tarm\ttrack\tkind\tprotocol\ttarget_res\tchunk\tnum_designs\tbudget\n' \
    > run/canary_plan.tsv
printf 'small\t1\tt6_tnfr1_crd2\t6\tVHH\tnanobody-anything\t127\t-\t100\t40\n' \
    >> run/canary_plan.tsv
MODE=rescore OUT_ROOT=$BG_DIR/out/pilot PLAN=$BG_DIR/binderdesign_3/run/canary_plan.tsv \
    sbatch --array=1-1 --gres=gpu:l40s:1 --mem=96G --time=04:00:00 \
    run/production_array.sbatch small

# B: what does ESMFold2 scoring cost per design on an L40S?
#    (4 designs, fresh, with scoring on - also forces the one-time ~33 GB runtime install)
printf 'tier\ttask_id\tarm\ttrack\tkind\tprotocol\ttarget_res\tchunk\tnum_designs\tbudget\n' \
    > run/canary_b.tsv
printf 'small\t1\tt6_tnfr1_crd2\t6\tVHH\tnanobody-anything\t127\tcanary\t4\t4\n' \
    >> run/canary_b.tsv
SCORE_ESMFOLD2=1 PLAN=$BG_DIR/binderdesign_3/run/canary_b.tsv \
    OUT_ROOT=$BG_DIR/out/canary \
    sbatch --array=1-1 --gres=gpu:l40s:1 --mem=96G --time=04:00:00 \
    run/production_array.sbatch small
```

Canary A failing with a message about missing source context is **the expected outcome if
the pilot ran on a pre-0.3.2 binary**, and it is worth knowing in an hour rather than on
Friday. Canary B's log gives the seconds per design that decides the rescoring funnel in
step 4.

---

## 4. Rescore on the competition's metric

ESMFold2 is 13-23 GiB of GPU memory and seconds-to-tens-of-seconds per design, so scoring
every design of a 50,000-design campaign is not the plan. Pre-rank on Boltz-2, then rescore
the top slice:

```bash
# all finished production chunks, scoring only - no new designs
MODE=rescore sbatch --array=1-N --gres=gpu:l40s:1 --mem=96G --time=08:00:00 \
    run/production_array.sbatch small
```

`ESM_SAMPLES` defaults to **1**, matching rules 5(2). BoltzGen's own default is 5 and it
reports the best of the five, which is both five times the cost and systematically
optimistic relative to the single draw the organisers will take. Raise it only to rank more
stably, knowing the number then is not the number they get.

The xl tier (TfR1, ~1,400 tokens) must rescore on the PRO 6000: the fused backend refuses
crops over 1,296 tokens, and memory grows with crop size.

---

## 5. Select and submit

```bash
python -I run/collect_designs.py --root $BG_DIR/out/production --arms run/arms.tsv \
    --out run/designs_prod
python novelty_check.py check --designs run/designs_prod_novelty_in.csv \
    --refs refs --out run/novelty_prod.csv
python -I run/select_final.py --metrics-root $BG_DIR/out/production --arms run/arms.tsv \
    --novelty run/novelty_prod.csv --out run/submission
```

Still outstanding and not automatable: the **method summary** required by rules 4(3).

---

## Why chunking

An arm is sharded across many array tasks instead of being one long job:

1. The analysis step's host memory grows with the designs in its output directory. The pilot
   asked for 100 designs in 48 GB and Slurm OOM-killed every small and xl arm, losing 1-7
   designs each. One job asking for 10,000 would not lose a few designs, it would lose the
   arm.
2. Wall-clock risk disappears. `--reuse` resumes a part-finished chunk and finished chunks
   are skipped, so resubmitting the same array after a timeout or preemption is always safe.
3. Chunks run concurrently - 69 chunks occupy 69 GPUs.

Sharding is only sound because BoltzGen does not seed the design pipeline: there is no
`--seed` and no `manual_seed` outside the filter step, so two processes on one spec draw
independent samples rather than redrawing the same ones.
