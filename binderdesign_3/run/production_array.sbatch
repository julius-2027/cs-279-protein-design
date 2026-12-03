#!/bin/bash
#SBATCH --job-name=bg_prod
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --output=/fastscratch/%u/boltzgen/logs/%x_%A_%a.out
#
# BEOCAT production. One array task per CHUNK of designs, many chunks per arm.
#
# SUBMIT the lines printed by `python run/make_prod_plan.py` - they carry the array range,
# the card and the memory for each tier. Do not copy them from here; the ranges change
# every time the plan does.
#
# WHAT IS DIFFERENT FROM pilot_array.sbatch
# -----------------------------------------
# 1. Chunked. The task list is run/prod_plan.tsv, one row per (arm, chunk), and each chunk
#    writes to its own output directory $OUT_ROOT/<arm>/<chunk>. The pilot's one-job-per-arm
#    shape does not scale: the analysis step's host memory grows with the designs in its
#    output directory, and 100 designs in 48 GB already got OOM-killed on every small and
#    xl arm. Chunking bounds that, bounds wall clock, and puts dozens of GPUs on one arm.
#    Chunks are independent samples - BoltzGen has no --seed and does not seed the design
#    pipeline, so separate processes on one spec do not redraw the same designs.
# 2. Memory raised per tier. See TIER_RESOURCES in make_prod_plan.py. If a chunk still gets
#    OOM-killed in analysis, halve --chunk rather than doubling the request.
# 3. ESMFold2 is OPTIONAL and off by default. Set SCORE_ESMFOLD2=1 to add the
#    esmfold2_scoring step, which computes the competition's own metric (rules 5(2)) instead
#    of the Boltz-2 proxy. Read the block below before you do.
#
# ESMFold2: WHY IT IS NOT ON BY DEFAULT, AND WHAT IT NEEDS
# --------------------------------------------------------
#   * It needs boltzgen >= 0.3.2 AND a CUDA 13 driver AND a one-time ~33 GB download
#     (27 GB ESM weights + 6 GB isolated runtime). Beocat's driver qualifies; Sherlock's
#     did not. Prove all three with ONE short canary task before any array uses it.
#   * Peak GPU memory is 13-23 GiB at 150-550 tokens on the published H200 figures, and it
#     grows with crop size. An L40S (46 GB) covers the small and large tiers; the xl tier
#     (TfR1, ~1400 tokens) must use the PRO 6000, and the fused backend refuses crops over
#     1,296 tokens outright.
#   * It CANNOT score the existing pilot designs. ESMFold2 scoring needs the `source_context`
#     map that newer BoltzGen writes into each design's metadata NPZ; folders generated
#     without it must be regenerated or given hand-built sidecars
#     (docs/esmfold2.md, "Spatial crops and existing output folders"). Check whether the
#     pilot run already has it before assuming either.
#   * The organisers score with 1 seed and 1 sample. BoltzGen defaults to 5 samples and
#     reports the best of them, which is both ~5x the cost and systematically optimistic.
#     ESM_SAMPLES below matches the rules; raise it only to rank designs more stably,
#     knowing the number then is not the number they will get.
#
# Resumable twice over: a chunk whose all_designs_metrics.csv exists is skipped entirely,
# and --reuse resumes a part-finished chunk. Resubmitting the same array after a timeout or
# a preemption is always safe and never redoes finished work.

set -euo pipefail

TIER="${1:?usage: sbatch --array=1-N production_array.sbatch <small|large|xl>}"

source "/fastscratch/$USER/boltzgen/env_beocat.sh"

DESIGN_DIR="${DESIGN_DIR:-$BG_DIR/binderdesign_3}"
OUT_ROOT="${OUT_ROOT:-$BG_DIR/out/production}"
PLAN="${PLAN:-$DESIGN_DIR/run/prod_plan.tsv}"
SCORE_ESMFOLD2="${SCORE_ESMFOLD2:-0}"
ESM_SAMPLES="${ESM_SAMPLES:-1}"          # rules 5(2): 1 seed, 1 sample, no template
ESM_SEED="${ESM_SEED:-0}"
# MODE=design  generate designs and score them with whatever SCORE_ESMFOLD2 says (default)
# MODE=rescore add ESMFold2 scores to chunks that already finished, generating nothing.
#              Runs only `esmfold2_scoring analysis filtering`, so the diffusion and
#              refolding are reused from disk and the cost is the scoring pass alone. This
#              is the mode that converts a Boltz-2-ranked campaign into a
#              competition-ranked one, and the reason the design chunks do not have to wait
#              for the ESMFold2 runtime to be proven working.
MODE="${MODE:-design}"
if [ "$MODE" = "rescore" ]; then
    SCORE_ESMFOLD2=1
fi

# Pick this tier's SLURM_ARRAY_TASK_ID'th row. tr -d '\r' first: a CRLF plan file makes the
# last field "small\r", $1==tier never matches, and every task exits with "no task N".
read -r P_TIER P_ID ARM TRACK KIND PROTOCOL NRES CHUNK NUM_DESIGNS BUDGET _ < <(
    tr -d '\r' < "$PLAN" \
      | awk -v tier="$TIER" -v k="$SLURM_ARRAY_TASK_ID" \
            'NR>1 && $1==tier && $2==k { print; exit }'
)
if [ -z "${ARM:-}" ]; then
    echo "no task $SLURM_ARRAY_TASK_ID in tier $TIER of $PLAN"
    echo 'check your --array range against what `python run/make_prod_plan.py` printed.'
    exit 1
fi

YAML="$DESIGN_DIR/epitopes/$ARM/binder.yaml"
# chunk "-" means the arm is NOT chunked and its outputs sit directly in <root>/<arm>.
# That is the pilot's layout, and it is how MODE=rescore reaches the pilot's existing
# designs without moving anything: OUT_ROOT=$BG_DIR/out/pilot with chunk "-" in the plan.
if [ "$CHUNK" = "-" ]; then OUT="$OUT_ROOT/$ARM"; else OUT="$OUT_ROOT/$ARM/$CHUNK"; fi

if [ "$PROTOCOL" = "protein-anything" ]; then
    STEPS="design inverse_folding design_folding folding analysis filtering"
else
    STEPS="design inverse_folding folding analysis filtering"
fi
ESM_ARGS=()
if [ "$SCORE_ESMFOLD2" = "1" ]; then
    # esmfold2_scoring slots in before analysis, which is what consumes its columns.
    STEPS="${STEPS/analysis/esmfold2_scoring analysis}"
    ESM_ARGS=(--config esmfold2_scoring "diffusion_samples=$ESM_SAMPLES" "seed=$ESM_SEED")
fi
if [ "$MODE" = "rescore" ]; then
    STEPS="esmfold2_scoring analysis filtering"
fi

echo "=== arm=$ARM track=$TRACK kind=$KIND protocol=$PROTOCOL target_res=$NRES tier=$TIER"
echo "=== chunk=$CHUNK yaml=$YAML"
echo "=== out=$OUT"
echo "=== steps=$STEPS"
echo "=== num_designs=$NUM_DESIGNS budget=$BUDGET"
echo "=== esmfold2=$SCORE_ESMFOLD2 samples=$ESM_SAMPLES seed=$ESM_SEED"
boltzgen --version 2>/dev/null || python -c "import boltzgen,sys; \
    print('boltzgen', getattr(boltzgen,'__version__','?'))" || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
date

# The filter step writes its outputs to <output>/final_ranked_designs, NOT to <output>
# (filter.py: `self.outdir = outdir / "final_ranked_designs"`). pilot_array.sbatch tested
# "$OUT/all_designs_metrics.csv", which never exists, so its "already finished" guard was
# dead code for the whole pilot - only --reuse stopped a resubmitted array from redoing
# finished work. In rescore mode the same wrong path is worse than dead: the test below
# would find no file, print "nothing to rescore" and exit 0 on every task, so a whole
# rescore array would succeed without scoring anything.
METRICS="$OUT/final_ranked_designs/all_designs_metrics.csv"

if [ "$MODE" = "rescore" ]; then
    # The opposite condition: a chunk with no metrics has nothing to rescore, and a chunk
    # that already carries an esmfold2 column is done. Checking the header costs nothing and
    # stops a resubmitted rescore array from paying for the scoring pass twice.
    if [ ! -f "$METRICS" ]; then
        echo "nothing to rescore: no $METRICS"
        exit 0
    fi
    if head -1 "$METRICS" | grep -q esmfold2; then
        echo "already has esmfold2 columns, skipping"
        exit 0
    fi
elif [ -f "$METRICS" ]; then
    echo "already finished, skipping"
    exit 0
fi

# Peak VRAM per chunk. With ESMFold2 on, this is the number that says whether the tier is on
# the right card: the scoring worker's peak is independent of, and usually above, design.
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
    "${ESM_ARGS[@]}" \
    --reuse \
    --use_kernels false

date
echo "=== done $ARM $CHUNK"
