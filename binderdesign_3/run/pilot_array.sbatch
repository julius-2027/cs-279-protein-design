#!/bin/bash
#SBATCH --job-name=bg_pilot
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/fastscratch/%u/boltzgen/logs/%x_%A_%a.out
#
# BEOCAT. One array task per design arm, one arm per epitope, same number of designs each
# so the results are comparable and the production budget can be allocated from them.
#
# SUBMIT (take these lines from `python run/make_arms.py`, which prints them with the
# ranges and resources already filled in - do not copy them from anywhere else, the tier
# sizes changed when cropping was removed):
#
#   sbatch --array=1-7  --gres=gpu:l40s:1          --mem=48G --time=04:00:00  run/pilot_array.sbatch small
#   sbatch --array=1-16 --gres=gpu:l40s:1          --mem=64G --time=08:00:00  run/pilot_array.sbatch large
#   sbatch --array=1-5  --gres=gpu:rtx_pro_6000:1  --mem=96G --time=16:00:00  run/pilot_array.sbatch xl
#
# Run ONE task of a tier as a canary and read its log before submitting the rest.
#
# WHY THREE TIERS, AND WHY xl GETS A DIFFERENT CARD
# -------------------------------------------------
# Every target is now whole - nothing is cropped - so size is set by the biology:
#
#   small   7 arms   127-193 res    TNFR1, IL-7Ra
#   large  16 arms   384-609 res    EGFR, TNF trimer, GLP-1R, TL1A trimer
#   xl      5 arms       1278 res   TfR1, the full disulfide-linked homodimer
#
# Only the TfR1 arms need the 96 GB RTX PRO 6000; everything else fits an L40S (46 GB),
# of which Beocat has far more. Slurm cannot OR two --gres types in one request, which is
# why these are separate submissions rather than one array.
#
# MEASURED, not guessed: the full TfR1 dimer plus a nanobody is 1403 tokens and completed
# all five steps on Beocat - design 272 s, inverse_folding 11 s, folding 220 s, analysis
# 26 s, filtering 14 s for 2 designs. So it fits, and cropping the target to make it fit
# is NOT needed. Note that 271 s/design is mostly per-arm startup at n=2; see --calibrate
# in run/plan_gpu.py and re-measure with --num_designs 10 before sizing production.
#
# KILLABLE NODES
# --------------
# Beocat auto-marks jobs of <=168 h as killable, which lets them run on owned nodes but
# also lets the owner evict them; the job is then requeued. That is a good trade here
# because it multiplies the usable GPUs, and `--reuse` below means a requeued task picks
# up the designs it already finished instead of starting over. If the xl arms keep getting
# evicted mid-run, add --gres=killable:0 to that submission and accept the smaller pool.
#
# SCORING: Boltz-2, not ESMFold2
# ------------------------------
# Beocat's driver IS new enough for ESMFold2 (CUDA UMD 13.4 on both card types, where
# Sherlock had nothing above 12.x), so the competition's own metric is reachable here -
# but it needs a separate ~33 GB runtime and its own install, so it is deliberately NOT in
# this pilot. The steps are listed explicitly below so the run cannot wander into
# esmfold2_scoring and abort or silently change what is ranked.
#
# Ranking therefore uses the Boltz-2 columns, a proxy for the organizers' ESMFold2+ipSAE.
# summarize_pilot.py and select_final.py prefer esmfold2_* when present and fall back to
# these, so adding ESMFold2 later is a rescoring job, not a redesign.
#
# Resumable twice over: an arm whose all_designs_metrics.csv exists is skipped entirely,
# and --reuse resumes a part-finished arm.

set -euo pipefail

TIER="${1:?usage: sbatch --array=1-N pilot_array.sbatch <small|large|xl>}"
NUM_DESIGNS="${NUM_DESIGNS:-100}"
BUDGET="${BUDGET:-40}"

source "/fastscratch/$USER/boltzgen/env_beocat.sh"

DESIGN_DIR="${DESIGN_DIR:-$BG_DIR/binderdesign_3}"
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
    echo "no arm $SLURM_ARRAY_TASK_ID in tier $TIER - check your --array range against"
    echo 'what `python run/make_arms.py` prints.'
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

echo "=== arm=$ARM track=$TRACK kind=$KIND protocol=$PROTOCOL target_res=$NRES tier=$TIER"
echo "=== yaml=$YAML"
echo "=== out=$OUT"
echo "=== steps=$STEPS"
# Record these: they are globals for the whole submission, overridable from the
# environment (NUM_DESIGNS=10 sbatch ...), so without this line nothing on disk says how
# many designs a given arm was actually asked for - which makes yields incomparable.
echo "=== num_designs=$NUM_DESIGNS budget=$BUDGET"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
date

# <output>/final_ranked_designs, not <output>: the filter step sets
# `self.outdir = outdir / "final_ranked_designs"`. This test used to name the wrong path, so
# the guard never fired and only --reuse stopped a resubmitted array redoing finished arms.
if [ -f "$OUT/final_ranked_designs/all_designs_metrics.csv" ]; then
    echo "already finished, skipping"
    exit 0
fi

# Log GPU memory every 30 s. The xl arms are the largest complexes this campaign folds,
# and the peak here is what decides whether production can use more designs per task or
# a smaller card. Killed with the job.
( while true; do
      echo "[vram $(date +%T)] $(nvidia-smi --query-gpu=memory.used,memory.total \
            --format=csv,noheader)"
      sleep 30
  done ) &
VRAM_LOGGER=$!
trap 'kill $VRAM_LOGGER 2>/dev/null || true' EXIT

mkdir -p "$OUT"
cd "$DESIGN_DIR/epitopes/$ARM"   # paths inside a spec resolve relative to the spec file

# shellcheck disable=SC2086  # STEPS is a deliberate word-split list for --steps
bgx boltzgen run "$YAML" \
    --output "$OUT" \
    --protocol "$PROTOCOL" \
    --num_designs "$NUM_DESIGNS" \
    --budget "$BUDGET" \
    --steps $STEPS \
    --reuse \
    --use_kernels false

date
echo "=== done $ARM"
# the [vram ...] lines are already in this log; find the peak with
#   grep '\[vram' <this log> | awk '{print $3}' | sort -n | tail -1
