#!/bin/bash
#SBATCH --job-name=bgx_rescore
# NO --gres DIRECTIVE, ON PURPOSE - pass it at submit time. t6/t7_production.sbatch both
# hardcoded gpu:l40s:1 and queued for one GPU model; measured concurrency was 5.6 and 2.1
# against a cap of 25. ESMFold2 needs ~16 GB, so any of l40s / rtx_a6000 / rtx_pro_6000 fits.
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#
# ASK FOR WHAT IT USES. These were 8 CPUs / 64G / 8h, sized before anything was measured. A
# 137-design shard on an rtx_pro_6000 took 25 MINUTES (jobs 13515809_0-3, 2026-11-28), and the
# step is GPU-bound - the host does file I/O and a little numpy. The oversized ask cost queue
# position, not money: Slurm backfills a pending job into the gap ahead of a higher-priority
# reservation only if the job FITS in that gap, and an 8-hour request fits almost nothing, which
# is why an array whose real work is 25 minutes was being told 2026-11-29T05:57 with the GPUs
# sitting idle. 3h is a 7x margin over the measurement and still small enough to backfill.
#
# Overrunning is cheap here and undersizing is not: the output CSV is append-and-flush and
# cmd_score skips (track, design_id, seed, tag) keys it already holds, so a TIMEOUT loses only
# the design in flight and a resubmit resumes. Raise --time only if a slower card is requested.
#SBATCH --output=/homes/%u/slurmlogs/%x_%A_%a.out
# LOG TO $HOME, NOT /fastscratch. Slurm writes this file as the job runs; on a wedged
# filesystem that write can block the job itself. mkdir -p ~/slurmlogs before submitting -
# Slurm does not create the directory and the job fails outright if it is missing.
#
# Re-score the t6/t7 shortlist with esmfold2_ipsae_score.py under rules 5(2):
# target MSA, no binder MSA, 1 sample, no template.
#
#   sbatch --array=0-3 --gres=gpu:l40s:1         run/rescore_msa.sbatch
#   sbatch --array=4-7 --gres=gpu:rtx_pro_6000:1 run/rescore_msa.sbatch
#
# EACH SHARD WRITES ITS OWN CSV. cmd_score opens --out in append mode and flushes per row, so
# eight tasks pointed at one file on a shared filesystem would interleave rows. Per-shard files
# also make resume correct: cmd_score seeds its `done` set from its own --out, so resubmitting
# the identical array line skips exactly the (design, seed) pairs that shard already finished.
#
# PREREQUISITES, both of which fail loudly here if missing:
#   1) targets.csv with a fetched target.a3m per track. The MSA fetch needs internet, so it runs
#      on a LOGIN node, not here:
#        python esmfold2_ipsae_score.py targets-init --prep-dir targets/targets_out --out targets.csv
#        python esmfold2_ipsae_score.py msa --targets targets.csv
#      Without the a3m the script still runs, but prints "[warn] no target MSA file" and scores
#      the target single-sequence - i.e. it silently reproduces what BoltzGen already did.
#   2) An interpreter with esm==3.4.1.post1. bgx_main does NOT have it: BoltzGen provisions a
#      separate uv runtime for ESMFold2. Resolve it rather than hardcoding the cache hash:
#        conda activate bgx_main
#        python -c "from boltzgen.task.esmfold2.runtime import resolve_python; print(resolve_python())"
#
# LOOPS/STEPS ARE SET TO MATCH THE BOLTZGEN SCREEN, NOT THE SCRIPT DEFAULTS.
# The script defaults to loops=10 steps=68; BoltzGen's esmfold2_scoring uses 20/200
# (boltzgen/docs/esmfold2.md). Neither is specified by the rules - both are "organizers:
# unknown". Matching 20/200 means this rescore differs from the screen in the MSA ALONE, so the
# difference in score is attributable. Change both numbers together or the comparison is lost.

export SCRATCH=/fastscratch/$USER
# CACHES AND OUTPUTS LIVE IN $HOME, NOT /fastscratch. On 2026-11-27 /fastscratch degraded
# badly: BoltzGen's filtering step measured 28-34 s to copy ONE file (4264s, 3319s, 3333s for
# 100 files), and an ESMFold2 weight load took 26 min on wizard32. In the same session uv
# installed 115 packages - 6 GB including a 506 MB torch - into /homes/$USER/.cache in 32.6s.
# Home is the fast filesystem here and holds 200 GB. Each shard loads the model once and
# writes ~137 .cif files, so both costs are paid per shard and both move.
# UNCONDITIONAL, not ${HF_HOME:-...}: sbatch inherits the submitting shell's environment,
# and env_beocat.sh exports HF_HOME=$SCRATCH/hf_cache, which would silently win.
export HF_HOME=$HOME/hf_cache
export PYTHONUNBUFFERED=1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate bgx_main

# RUNS ENTIRELY OUT OF $HOME. /fastscratch was so degraded on 2026-11-27 that cd and ls took
# 30s-minutes, so nothing on the critical path may touch it. Everything this needs is small:
# rescore_designs.csv 140 KB, targets.csv a few lines, the two target .a3m 1.3 MB. Stage them
# into $WORK once and the only large read left is the model cache, which is in $HOME too.
#   mkdir -p ~/rescore_work && cd ~/rescore_work
#   cp -r /fastscratch/$USER/boltzgen/binderdesign_3/esmfold2_ipsae_score.py .
#   cp -r /fastscratch/$USER/boltzgen/binderdesign_3/targets.csv targets_msa .
#   cp /fastscratch/$USER/boltzgen/binderdesign_3/run/rescore_designs.csv .
WORK=${WORK:-$HOME/rescore_work}
cd "$WORK" || { echo "=== FAILED: no $WORK - stage the inputs first, see the header"; exit 1; }
echo "=== workdir $WORK"

NSHARD=${NSHARD:-8}
K=${SLURM_ARRAY_TASK_ID:?submit with --array=0-7}
SEEDS=${SEEDS:-0}
LOOPS=${LOOPS:-20}
STEPS=${STEPS:-200}
DESIGNS=${DESIGNS:-rescore_designs.csv}
TARGETS=${TARGETS:-targets.csv}
OUTDIR=${OUTDIR:-$HOME/rescore}
LIMIT=${LIMIT:-}

[ -f "$DESIGNS" ] || { echo "missing $DESIGNS in $WORK - stage it, see the header"; exit 1; }
[ -f "$TARGETS" ] || { echo "missing $TARGETS - run targets-init + msa on a login node"; exit 1; }

# Fail now, not after an hour of folding, if the target MSAs were never fetched.
python - "$TARGETS" <<'PY' || exit 1
import csv, sys
from pathlib import Path
bad = [r for r in csv.DictReader(open(sys.argv[1], newline=""))
       if not Path((r.get("msa_a3m") or "").strip() or "/nonexistent").exists()]
for r in bad:
    print(f"[fatal] track {r['track']}: no MSA at {r.get('msa_a3m')!r}")
if bad:
    print("run: python esmfold2_ipsae_score.py msa --targets", sys.argv[1], "(login node)")
    sys.exit(1)
print("target MSAs present for every track")
PY

# resolve_python() PRINTS PROGRESS TO STDOUT ("Checking the cached ESMFold2 runtime...",
# "Preparing the ESMFold2 runtime: downloading ~6 GB...", "ESMFold2 runtime ready: <path>")
# before printing the path, so $(...) captures the whole paragraph and every later call
# dies with "File name too long". Keep the last line only, then prove it is executable.
# $ESMPY can be set to skip resolve_python() entirely. Resolving it imports boltzgen, which
# lives on /fastscratch; when that filesystem is sick the import alone can take minutes. The
# interpreter is cached under $HOME/.cache/uv and its path is stable, so pass it directly:
#   ESMPY=$HOME/.cache/uv/archive-v0/8aixX4izWUhdY9cY/bin/python sbatch --export=ALL,ESMPY ...
if [ -z "${ESMPY:-}" ]; then
    ESMPY=$(python -c "from boltzgen.task.esmfold2.runtime import resolve_python; print(resolve_python(require_cuda=True))" | tail -1) || {
        echo "could not resolve the ESMFold2 runtime"; exit 1; }
fi
echo "=== esm interpreter: $ESMPY"
if [ ! -x "$ESMPY" ]; then
    echo "=== FAILED: resolved ESM interpreter is not executable: [$ESMPY]"
    exit 1
fi
"$ESMPY" -c "from importlib.metadata import version; print('esm', version('esm'))"

mkdir -p "$OUTDIR" "$OUTDIR/cif"
echo "=== shard $K/$NSHARD seeds=$SEEDS loops=$LOOPS steps=$STEPS"
# WHICH TARGET CONSTRUCT. config_tag() in the scoring script records model/loops/steps/samples/
# cutoff/reduce/copies/msa but NOT the target, so a scores CSV cannot tell you what it was folded
# against. Job 13516549 inherited the default TARGETS=targets.csv instead of targets_official.csv
# and appended CIF-construct rows into files that already held official-construct rows, with
# nothing in the data to distinguish them. Until the tag carries the construct, the log is the
# only record - print it, and print the target lengths, which differ by construct (t6 127 vs 182,
# t7 193 vs 219) and so identify it unambiguously.
echo "=== targets $TARGETS  ->  $OUTDIR"
python - "$TARGETS" <<'PY'
import csv, sys
from pathlib import Path
for r in csv.DictReader(open(sys.argv[1], newline="")):
    f = Path((r.get("target_fasta") or "").strip())
    n = sum(len(l.strip()) for l in f.read_text().splitlines()
            if l and not l.startswith(">")) if f.exists() else -1
    print("=== target track %s: %s = %d aa" % (r["track"], f, n))
PY
# GPU CAPABILITY GUARD. --gres=gpu:1 takes whatever is free, and Beocat has cards that cannot
# run this at all. Array 13509973 lost six of eight shards in 90 seconds: shard 1 OOMed on a
# 10.58 GiB card (ESMFold2 needs ~16 GB) and shards 3-7 died with "no kernel image is available
# for execution on the device" - the torch cu13 wheels ship no cubins for pre-Turing GPUs.
# Both are properties of the card, knowable before the model loads, so check and exit fast:
# a shard that aborts in 2s frees the slot, while one that dies after the load has burned it.
#
# 24000, NOT 16000. The 16 GB figure was ESMFold2's documented floor, not a measured headroom,
# and 13516098_4/5 landed on an rtx_a4000 (16,376 MiB) - over the threshold by 376 MiB. Both
# shards then failed EVERY design, 33/33 and 15/15, with
#   RuntimeError: cusolver error: CUSOLVER_STATUS_INTERNAL_ERROR, when calling cusolverDnCreate
# which reads like a broken library but is an out-of-memory: the handle allocates a workspace
# and there was nothing left after the 219-residue target at 20 recycles. cmd_score catches
# per-design exceptions and keeps going, so the job looked alive for 54 minutes and wrote a
# zero-row CSV. Every GPU this has ever scored on - L40S, A6000, RTX PRO 6000 - has >= 48 GB.
# 24000 keeps the a4000 out while admitting anything that has actually worked.
MIN_VRAM_MIB=${MIN_VRAM_MIB:-24000}
MIN_CC=${MIN_CC:-8.0}
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)
GPUNAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "=== gpu: $GPUNAME, ${VRAM} MiB, compute capability ${CC:-unknown}"
if [ -n "$VRAM" ] && [ "$VRAM" -lt "$MIN_VRAM_MIB" ] 2>/dev/null; then
    echo "=== ABORT: $GPUNAME has ${VRAM} MiB, need >= ${MIN_VRAM_MIB}"
    echo "=== resubmit this shard with --gres=gpu:l40s:1 / rtx_a6000:1 / rtx_pro_6000:1"
    exit 1
fi
if [ -n "$CC" ] && awk -v c="$CC" -v m="$MIN_CC" 'BEGIN{exit !(c+0 < m+0)}'; then
    echo "=== ABORT: $GPUNAME is compute capability $CC, this torch build needs >= $MIN_CC"
    echo "=== resubmit this shard with --gres=gpu:l40s:1 / rtx_a6000:1 / rtx_pro_6000:1"
    exit 1
fi

"$ESMPY" esmfold2_ipsae_score.py score \
    --designs "$DESIGNS" --targets "$TARGETS" \
    --out "$OUTDIR/scores_shard${K}.csv" \
    --shard "$K/$NSHARD" --seeds $SEEDS \
    --loops "$LOOPS" --steps "$STEPS" --samples 1 \
    --save-structures "$OUTDIR/cif" \
    ${LIMIT:+--limit $LIMIT}
rc=$?
date
OUTCSV="$OUTDIR/scores_shard${K}.csv"
if [ "$rc" -ne 0 ] || [ ! -s "$OUTCSV" ]; then
    echo "=== FAILED shard $K (rc=$rc, $OUTCSV missing or empty)"
    exit "${rc:-1}"
fi
echo "=== done shard $K: $(($(wc -l < "$OUTCSV") - 1)) rows"
