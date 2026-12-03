#!/bin/bash
#SBATCH --job-name=bgx_probe
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/fastscratch/%u/boltzgen/logs/%x_t%A_%a.out
#
# New-pipeline probe for ONE track: 1,000 designs in 40 chunks of 25, arms taken from arms.tsv.
#
#   sbatch --array=1-20  --gres=gpu:l40s:1      --export=ALL,TRACK=5 run/probe.sbatch
#   sbatch --array=21-40 --gres=gpu:rtx_a6000:1 --export=ALL,TRACK=5 run/probe.sbatch
#   sbatch --array=1-20  --gres=gpu:l40s:1      --export=ALL,TRACK=3 run/probe.sbatch
#   sbatch --array=21-40 --gres=gpu:rtx_a6000:1 --export=ALL,TRACK=3 run/probe.sbatch
#
# NO --gres DIRECTIVE HERE, ON PURPOSE. t6_production.sbatch and t7_production.sbatch both
# hardcoded gpu:l40s:1, which queued for a single GPU model. Reconstructed from the output
# tree by run/gpu_concurrency.py, the two production runs averaged 5.6 and 2.1 concurrent GPUs
# against a requested cap of 25, and t6 finished only 36 of 100 chunks as a result. Pass --gres
# on the command line and split the array into DISJOINT ranges per model, so two jobs never
# race for the same chunk.
#
# --mem IS 64G, NOT 160G. The 160G came from the pilot OOM-killing analysis at 100 designs in
# 48G, but that cost scales with designs per chunk; at 25 it is a quarter of the load. The
# smaller ask is also what makes rtx_a6000 (48 GB VRAM, measured peak use 24,943 MiB) and other
# models schedulable at all - a 160G request is very likely why the earlier a6000 submission was
# rejected with "Requested node configuration is not available".
#
# 25 DESIGNS PER CHUNK is deliberately small. Per-chunk fixed cost is ~180 s, so at 25 designs
# the overhead is ~4% - cheap insurance, because the cost of these tracks is NOT measured. The
# per-token table I built from pilot num_tokens does not survive the measured data: t6 (249
# tokens) ran 0.88 h/100 and t7 (265 tokens) 1.31 h/100, a 1.5x time difference for a 1.06x size
# difference, because the gap is protocol and sample count rather than N^2. So t3/t5 could be
# anywhere from 2x to 10x t7. At 25 designs even a 10x surprise lands near 3.7 h, inside the
# walltime, and a starved or preempted chunk costs almost nothing.
#
# READ THE FIRST CHUNK'S STEP TIMINGS BEFORE TRUSTING ANY OF THE ABOVE:
#   grep -E "completed successfully in|^=== " <log>

export SCRATCH=/fastscratch/$USER
export HF_HOME=$SCRATCH/hf_cache; export UV_CACHE_DIR=$SCRATCH/uv_cache
export PYTHONUNBUFFERED=1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate bgx_main

cd $SCRATCH/boltzgen

TRACK=${TRACK:?set TRACK=1..7}
TOTAL=${TOTAL:-1000}
DESIGNS=${DESIGNS:-25}
KERNELS=${KERNELS:-false}          # cuequivariance needs SM100f; L40S/A6000 are cc 8.9/8.6
ESM_SAMPLES=${ESM_SAMPLES:-1}      # rules 5(2); best-of-5 inflation measured at 0.0065 median
ESM_KEY=${ESM_KEY:-diffusion_samples}
OUT_SUB=${OUT_SUB:-t${TRACK}probe}
TSV=${TSV:-binderdesign_3/run/arms.tsv}

# Arms and protocol come from arms.tsv so this script is track-agnostic.
mapfile -t ARMS < <(awk -F'\t' -v t="$TRACK" 'NR>1 && $2==t {print $1}' "$TSV")
PROTOCOL=$(awk -F'\t' -v t="$TRACK" 'NR>1 && $2==t {print $4; exit}' "$TSV")
[ ${#ARMS[@]} -gt 0 ] || { echo "no arms for track $TRACK in $TSV"; exit 1; }

# ARMS ARE INTERLEAVED ACROSS THE TASK INDEX, NOT BLOCKED. The production scripts assigned a
# contiguous task range per arm, and Slurm starts array tasks in order: with only 2-4 GPUs
# granted, t6's deliberate 34/33/33 split was realised as 32/3/1, so the per-arm comparison it
# was built to make could not be made. Round-robin (arm = (task-1) % narm) keeps every prefix of
# the array balanced, so whatever fraction actually runs is still a fair comparison.
NTOTAL=$(( (TOTAL + DESIGNS - 1) / DESIGNS ))
NARM=${#ARMS[@]}

i=${SLURM_ARRAY_TASK_ID:?submit with --array=1-$NTOTAL}
if [ "$i" -gt "$NTOTAL" ]; then
    echo "task $i is past the plan (1-$NTOTAL over ${NARM} arms: ${ARMS[*]})"; exit 1
fi
ARM="${ARMS[$(( (i - 1) % NARM ))]}"
CHUNK="c$(( (i - 1) / NARM + 1 ))"

OUT=out/$OUT_SUB/$ARM/$CHUNK
if [ -f "$OUT/final_ranked_designs/all_designs_metrics.csv" ]; then
    echo "already finished: $OUT"; exit 0
fi

ESM_ARGS=(--config esmfold2_scoring "$ESM_KEY=$ESM_SAMPLES")
echo "=== track=$TRACK protocol=$PROTOCOL arm=$ARM chunk=$CHUNK designs=$DESIGNS out=$OUT"
echo "=== plan: ${NTOTAL} chunks x ${DESIGNS} = $(( NTOTAL * DESIGNS )) designs, round-robin over ${NARM} arms"
echo "=== esm_args=${ESM_ARGS[*]} kernels=$KERNELS"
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
    --protocol "$PROTOCOL" --inverse_fold_model solublempnn \
    --num_designs "$DESIGNS" --budget "$DESIGNS" --use_kernels $KERNELS \
    "${ESM_ARGS[@]}" --reuse
rc=$?
date
if [ "$rc" -ne 0 ] || [ ! -f "$OUT/final_ranked_designs/all_designs_metrics.csv" ]; then
    echo "=== FAILED track $TRACK $ARM $CHUNK (boltzgen rc=$rc, metrics csv missing)"
    exit "${rc:-1}"
fi
echo "=== done track $TRACK $ARM $CHUNK"
