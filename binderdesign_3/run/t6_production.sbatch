#!/bin/bash
#SBATCH --job-name=bgx_t6
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=/fastscratch/%u/boltzgen/logs/%x_%A_%a.out
#
# 10,000 track-6 (TNFR1, VHH) designs with SolubleMPNN + ESMFold2, 100 chunks of 100.
#
#   VERIFY THE SAMPLE OVERRIDE FIRST - see "ESM_SAMPLES" below. One 4-design canary.
#   sbatch --array=1-100%25 run/t6_production.sbatch
#
# Shares are EVEN across the three arms. Unlike t7, there is no pilot signal to weight by:
# all three t6 arms scored ~0 in the BoltzIF/Boltz-2 pilot (best 0.07, 2 of 295 refolding
# under 2 A), so weighting would just amplify noise.
#
# ESM_SAMPLES: the rules (5(2)) score 1 sample; BoltzGen's default is 5 and it keeps the best
# ("sample_selection": "maximum_esmfold2_ipsae_min" in each score JSON). Measured on 300 t7
# designs, max-of-5 beats mean-of-5 by a median of only 0.0065 (p90 0.012, max 0.031), so 1
# sample costs almost nothing in score and saves ~4/5 of the scoring step - about 30% of total
# runtime.
#
# KEY NAME VERIFIED 2026-11-24 by a 4-design canary (job 13469960_1): the bare
# `--config esmfold2_scoring diffusion_samples=1` is accepted, no dotted path needed. The proof
# is in the scoring log - exactly one "ESMFold2 binder_N: sample 0, ..." line per binder, where
# the default prints sample 0 through sample 4. A silently ignored override, not a crash, was
# the failure mode to fear, so confirm this line in the log of any future run:
#
#   grep -c "sample 0," <log>      # should equal the design count, with no "sample 1," lines
#
# TIMING, measured on that canary with all caches warm from the t7 run (so no weight downloads):
# marginal cost per design is design 12.3s + inverse_folding 0.65s + folding 12.5s +
# esmfold2 ~4.6s + analysis 1.97s = ~32 s/design, over ~180s of fixed per-chunk setup. That puts
# a 100-design chunk near 3,400s (0.94 h) and the full 10,000 near 94 GPU-h - about 3.8 h of
# wall clock at --array %25. The fixed/marginal split is extrapolated from only 4 designs, so
# treat the first real chunk's step timings as the number that matters.

export SCRATCH=/fastscratch/$USER
export HF_HOME=$SCRATCH/hf_cache; export UV_CACHE_DIR=$SCRATCH/uv_cache
export PYTHONUNBUFFERED=1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate bgx_main

ARMS=(t6_tnfr1_crd2 t6_tnfr1_crd3 t6_tnfr1_free)
NCHUNK=(34 33 33)
DESIGNS=${DESIGNS:-100}
KERNELS=${KERNELS:-false}          # cuequivariance needs SM100f; the L40S is cc 8.9
ESM_SAMPLES=${ESM_SAMPLES:-1}
ESM_KEY=${ESM_KEY:-diffusion_samples}   # or options.diffusion_samples - see header
OUT_SUB=${OUT_SUB:-t6prod}

i=${SLURM_ARRAY_TASK_ID:?submit with --array=1-100}
for k in "${!ARMS[@]}"; do
    if [ "$i" -le "${NCHUNK[$k]}" ]; then ARM="${ARMS[$k]}"; CHUNK="c$i"; break; fi
    i=$(( i - NCHUNK[k] ))
done
if [ -z "${ARM:-}" ]; then echo "task $SLURM_ARRAY_TASK_ID is past the plan (1-100)"; exit 1; fi

cd $SCRATCH/boltzgen
OUT=out/$OUT_SUB/$ARM/$CHUNK
if [ -f "$OUT/final_ranked_designs/all_designs_metrics.csv" ]; then
    echo "already finished: $OUT"; exit 0
fi

ESM_ARGS=(--config esmfold2_scoring "$ESM_KEY=$ESM_SAMPLES")

echo "=== arm=$ARM chunk=$CHUNK designs=$DESIGNS kernels=$KERNELS samples=$ESM_SAMPLES out=$OUT"
echo "=== esm_args=${ESM_ARGS[*]}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; date

# BAD-NODE GUARD. Blacklist by HOST, not by driver version. An earlier version keyed on
# driver 610.57.04, which failed 77 of 103 attempts with "CUDA error: uncorrectable ECC error
# encountered" from cuDevicePrimaryCtxRetain. That correlation was an artifact: the t7 run on
# 2026-11-24 put 12 tasks on 610.57.04 and ALL succeeded. The real fault is one machine,
# warlock25, which went bad between Nov 24 and Nov 25 and then acted as a black hole - failing
# in seconds, freeing itself, and grabbing the next queued task, 53 times over. Blacklisting
# the driver would also throw away healthy nodes, which matters now that the usable pool is
# ~15 GPUs. Prefer --exclude=<nodes> at submit time; this guard is the detector of last resort.
BAD_NODES=${BAD_NODES:-warlock25}
HOST=$(hostname -s)
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
for b in $BAD_NODES; do
    if [ "$HOST" = "$b" ]; then
        echo "=== ABORT: $HOST is on the bad-node list (driver $DRV)"
        echo "=== resubmit with --exclude=$HOST"
        exit 1
    fi
done
echo "=== host $HOST driver $DRV: ok"

# The sampler must die with the job. The previous version trapped EXIT only, and bash does
# NOT run an EXIT trap when killed by an untrapped SIGTERM - which is exactly how Slurm ends a
# preempted or cancelled job. The subshell was then orphaned and kept polling nvidia-smi
# forever; if that call blocks on a sick GPU the process is unreapable and Slurm drains the
# node with "Kill task failed". warlock39 (8 L40S) was drained that way at 2026-11-26T21:07,
# minutes after two of these jobs were preempted on it. Trap the signals too, kill the whole
# process group of the sampler, and bound its lifetime as a backstop.
( end=$(( SECONDS + 86400 ))
  while [ "$SECONDS" -lt "$end" ]; do
      echo "[vram $(date +%T)] $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
      sleep 30
  done ) &
SAMPLER_PID=$!
stop_sampler() { kill "$SAMPLER_PID" 2>/dev/null; wait "$SAMPLER_PID" 2>/dev/null; }
trap 'stop_sampler; exit 143' TERM INT HUP
trap stop_sampler EXIT

boltzgen run binderdesign_3/epitopes/$ARM/binder.yaml --output "$OUT" \
    --protocol nanobody-anything --inverse_fold_model solublempnn \
    --num_designs "$DESIGNS" --budget "$DESIGNS" --use_kernels $KERNELS \
    "${ESM_ARGS[@]}" --reuse
rc=$?
date
# Without this the script printed "=== done" even when boltzgen had died: there is no set -e and
# the exit code was never read, so all 64 ECC failures logged as successes and a log audit had to
# fall back on whether the filtering step appeared.
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/final_ranked_designs/all_designs_metrics.csv" ]; then
    echo "=== FAILED $ARM $CHUNK (boltzgen rc=$rc, metrics csv missing)"
    exit "${rc:-1}"
fi
echo "=== done $ARM $CHUNK"
