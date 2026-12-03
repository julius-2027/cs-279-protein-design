#!/bin/bash
#SBATCH --job-name=bg_pilot
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48GB
#SBATCH --time=05:00:00
#SBATCH --constraint="GPU_SKU:L40S|GPU_SKU:H100_SXM5"
#SBATCH --output=/scratch/users/njulius/boltzgen/logs/%x_%A_%a.out
#
# Pilot: one array task per design arm. Each arm is one epitope (or one unconstrained
# exploration arm) and gets the SAME number of designs, so the results are comparable and
# the production budget can be allocated from what the pilot shows.
#
#   sbatch --array=1-15                             run/pilot_array.sbatch small
#   sbatch --array=1-13 --time=08:00:00 --mem=80GB  run/pilot_array.sbatch large
#
# THE GPU CONSTRAINT ABOVE IS LOAD-BEARING. Measured inventory of -p gpu (200 GPUs):
#
#   RTX_2080Ti  11GB   71      TITAN_Xp  12GB   32      L40S      48GB   32
#   RTX_3090    24GB   16      V100 x4   16-32  28      H100_SXM5 80GB   16
#   P100_PCIE   16GB    4
#
# There is NO A100 on this partition. Half of it is 11-12 GB Pascal/Turing cards that
# cannot hold the big arms at all: the TL1A arms are 492 target residues plus a binder,
# and refolding that needs well over 11 GB. They are also 4.5x slower than an A100, which
# would turn a 1-day pilot into most of a week, and they cannot run esmfold2_scoring
# (14-23 GiB) - the step that computes the competition's own metric.
#
# L40S and H100 are the only sane choices, and conveniently the least contested: at the
# time of writing all 8 L40S nodes and all 3 H100 nodes were idle or partly idle, against
# 2324 queued jobs mostly chasing the cheap cards. Allowing both gives 48 GPUs to land on.
#
#   pilot cost, 28 arms x 100 designs:   H100 39 GPU-h   L40S 97 GPU-h   2080Ti 290 GPU-h
#
# Walltimes above are sized for the SLOWER of the two (L40S): slowest small arm 3.0 h,
# slowest large arm 5.7 h, plus headroom. If you ever drop the constraint, raise them.
#
# To re-measure the inventory (do not use a fixed-width %f - GPU_SKU gets truncated away):
#
#   sinfo -p gpu -h -N -o "%G|%f" | awk -F'|' '
#     { match($2,/GPU_SKU:[^,]+/); sku=substr($2,RSTART,RLENGTH)
#       match($2,/GPU_MEM:[^,]+/); mem=substr($2,RSTART,RLENGTH)
#       print sku, mem, $1 }' | sort | uniq -c | sort -rn
#
# and to see what is free right now, which is what decides whether a tighter constraint
# costs more in queue wait than it saves in compute:
#
#   sinfo -p gpu -h -N -o "%t|%G|%f" | grep -E "^(idle|mix)" | awk -F'|' '
#     { match($3,/GPU_SKU:[^,]+/); print substr($3,RSTART,RLENGTH) }' | sort | uniq -c
#
# WALLTIME IS A SCHEDULING LEVER, NOT A SAFETY MARGIN. 2324 GPU jobs were queued against
# 200 GPUs, so queue wait dominates wall-clock and a short job backfills into gaps a long
# one cannot. Do not just ask for the 2-day maximum. The partition caps at 2 days, and
# mem/core caps at 32 GB, so --mem=80GB needs at least 3 cpus (we ask 8).
#
# If you have access to -p owners, it has far more nodes but is preemptible. An arm killed
# mid-run loses that arm's work, since the resume check below is per-arm, not per-design.
# With 28 short independent tasks that is usually still a win - resubmit and the finished
# arms are skipped.
#
# The tiers exist because target size drives both runtime and memory. "small" is 108-193
# selected residues; "large" is >=250 - the six 456-residue TNF trimer arms, the two
# 492-residue TL1A trimer arms, and the five TfR1 arms (276-380). Every arm includes every
# chain of its assembly, as the challenge brief specifies, and a cropped homo-oligomer
# takes the SAME residue range from each protomer, so the TNF, TL1A and TfR1 arms cost
# three, three and two times what their epitope alone would suggest. Regenerate the
# manifest after ANY change to the specs, and take the --array ranges from what it prints:
#   python run/make_arms.py
#
# Sizing: run/plan_gpu.py converts these into GPU-hours for a given GPU and design count.
# Note the targets are NOT cropped on disk - each spec selects its region with include:
# res_index against epitopes/_targets/<target>.cif, so that directory must be uploaded too.
#
# Resumable: an arm whose all_designs_metrics.csv already exists is skipped, so you can
# re-submit the array after a timeout without redoing finished work.

set -euo pipefail

TIER="${1:?usage: sbatch --array=1-N pilot_array.sbatch <small|large>}"
NUM_DESIGNS="${NUM_DESIGNS:-100}"
BUDGET="${BUDGET:-40}"

# SCORING: Boltz-2, NOT ESMFold2. The steps are listed explicitly rather than left to the
# protocol default, so this run behaves identically whether the sandbox has BoltzGen 0.3.1
# (where esmfold2_scoring does not exist) or 0.3.2 (where it does and would abort: its
# worker demands a CUDA 13 driver, and no GPU on this cluster has one).
#
# Ranking therefore comes from the Boltz-2 columns - design_to_target_ipsae and friends -
# which is a proxy for the organizers' ESMFold2+ipSAE score, not the same number.
# summarize_pilot.py and select_final.py both prefer esmfold2_* when present and fall back
# to these, so nothing downstream needs changing if ESMFold2 becomes available later.
#
# design_folding refolds the binder alone and only runs for protein-anything, so the step
# list differs by protocol and is built below, once PROTOCOL is read from the manifest.

unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME
source "$SCRATCH/boltzgen/env.sh"

# Where this repo's epitopes/ and run/ live on Sherlock. Override by exporting DESIGN_DIR.
DESIGN_DIR="${DESIGN_DIR:-$BG_DIR/binderdesign_1}"
OUT_ROOT="${OUT_ROOT:-$BG_DIR/out/pilot}"
MANIFEST="$DESIGN_DIR/run/arms.tsv"

# pick the SLURM_ARRAY_TASK_ID'th arm of this tier (skip the header row)
read -r ARM TRACK KIND PROTOCOL NRES _ < <(
    # tr -d, not an awk regex: against a CRLF manifest the last field is "small" plus
    # a stray CR, $6==tier never matches, and every task exits "no arm N in tier".
    tr -d '\r' < "$MANIFEST" \
      | awk -v tier="$TIER" -v k="$SLURM_ARRAY_TASK_ID" \
            'NR>1 && $6==tier { n++; if (n==k) { print; exit } }'
)
if [ -z "${ARM:-}" ]; then
    echo "no arm $SLURM_ARRAY_TASK_ID in tier $TIER - check your --array range against arms.tsv"
    exit 1
fi

YAML="$DESIGN_DIR/epitopes/$ARM/binder.yaml"
OUT="$OUT_ROOT/$ARM"

# see the SCORING note above: Boltz-2 only, no esmfold2_scoring
if [ "$PROTOCOL" = "protein-anything" ]; then
    STEPS="design inverse_folding design_folding folding analysis filtering"
else
    STEPS="design inverse_folding folding analysis filtering"
fi

echo "=== arm=$ARM track=$TRACK kind=$KIND protocol=$PROTOCOL target_res=$NRES"
echo "=== yaml=$YAML"
echo "=== out=$OUT"
echo "=== steps=$STEPS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
date

if [ -f "$OUT/all_designs_metrics.csv" ]; then
    echo "already finished, skipping"
    exit 0
fi

mkdir -p "$OUT"
cd "$DESIGN_DIR/epitopes/$ARM"   # paths inside a spec resolve relative to the spec file

# shellcheck disable=SC2086  # STEPS is a deliberate word-split list for --steps
bgx boltzgen run "$YAML" \
    --output "$OUT" \
    --protocol "$PROTOCOL" \
    --num_designs "$NUM_DESIGNS" \
    --budget "$BUDGET" \
    --steps $STEPS \
    --use_kernels false

date
echo "=== done $ARM"
