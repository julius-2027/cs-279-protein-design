#!/bin/bash
#SBATCH --job-name=bgx_t7
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=/fastscratch/%u/boltzgen/logs/%x_%A_%a.out
#
# 10,000 track-7 designs with SolubleMPNN + ESMFold2, sharded over 100 array tasks.
#
#   sbatch --array=1-100%25 run/t7_production.sbatch
#
# The %25 caps concurrency at 25 tasks; raise or drop it to match the GPUs you can hold.
# Resubmitting the identical line after a preemption or a timeout is always safe: a chunk
# whose metrics file exists is skipped, and --reuse resumes a part-finished one. On
# killable.q, expect to resubmit.
#
# Shares come from the pilot's structural hit rate (filter_rmsd<2A AND interface PAE<5A AND
# iptm>0.5), not from the ipSAE column: d1_distal 13/96, free 10/99, il7_site 7/97,
# d2_distal 1/97. d2_distal keeps a floor rather than being cut, in case its one hit was not
# luck. 35+30+25+10 = 100 chunks x 100 designs.
#
# Memory is 160G, not the smoke test's 128G: the pilot OOM-killed this tier's analysis step at
# 100 designs in 48G, and ESMFold2 adds ~27 GB of weights. If a chunk still OOMs, halve the
# designs per chunk (DESIGNS=50) and double the array range rather than asking for more.

export SCRATCH=/fastscratch/$USER
export HF_HOME=$SCRATCH/hf_cache; export UV_CACHE_DIR=$SCRATCH/uv_cache
export PYTHONUNBUFFERED=1          # without this the log stays empty for many minutes
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate bgx_main

ARMS=(t7_il7r_d1_distal t7_il7r_free t7_il7r_il7_site t7_il7r_d2_distal)
NCHUNK=(35 30 25 10)
DESIGNS=${DESIGNS:-100}
# KERNELS stays false: measured on an L40S, true and false finished within 1 SECOND of each
# other (1593s vs 1594s wall for 8 designs). cuequivariance's triangle_attention kernel needs
# the SM100f family - B200 (sm_100), B300 (sm_103), Rubin (sm_107) - and the L40S is compute
# capability 8.9, so it logs "FALLING BACK to the slow PyTorch reference path" and runs the
# same code either way. With kernels on, the design step was in fact 11% SLOWER (296s vs 267s)
# from Triton warm-up and a float32 bias cast. Only worth revisiting on a Blackwell card.
KERNELS=${KERNELS:-false}

i=${SLURM_ARRAY_TASK_ID:?submit with --array=1-100}
for k in "${!ARMS[@]}"; do
    if [ "$i" -le "${NCHUNK[$k]}" ]; then ARM="${ARMS[$k]}"; CHUNK="c$i"; break; fi
    i=$(( i - NCHUNK[k] ))
done
if [ -z "${ARM:-}" ]; then echo "task $SLURM_ARRAY_TASK_ID is past the plan (1-100)"; exit 1; fi

cd $SCRATCH/boltzgen
OUT=out/t7prod/$ARM/$CHUNK
if [ -f "$OUT/final_ranked_designs/all_designs_metrics.csv" ]; then
    echo "already finished: $OUT"; exit 0
fi

echo "=== arm=$ARM chunk=$CHUNK designs=$DESIGNS kernels=$KERNELS out=$OUT"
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

# Peak VRAM, sampled every 30s. This is the number that says whether the 24 GB cards
# (rtx_3090, l4) can run this at all: ESMFold2 + ESMC-6B are ~27 GB of weights on disk and
# both are moved to cuda:0. Grep the log afterwards with:
#   grep '^\[vram' <log> | sort -t, -k1 -n | tail -1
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
    --protocol protein-anything --inverse_fold_model solublempnn \
    --num_designs "$DESIGNS" --budget "$DESIGNS" --use_kernels $KERNELS --reuse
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
