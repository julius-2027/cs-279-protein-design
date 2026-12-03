#!/bin/bash
# submit_rescore.sh - launch a rules-5(2) rescore of an arbitrary designs CSV, sized and split
# so it actually runs instead of sitting in the queue.
#
#   ./submit_rescore.sh rescore_expand.csv $HOME/rescore_expand
#   PER_SHARD=300 ./submit_rescore.sh rescore_expand.csv $HOME/rescore_expand
#   DRYRUN=1 ./submit_rescore.sh rescore_expand.csv $HOME/rescore_expand    # print, do not submit
#
# EVERY FAILURE THIS EXISTS TO PREVENT WAS A REAL ONE, on 2026-11-28:
#
#  1. TARGETS not exported. `sbatch --array=4-7 ... rescore_msa.sbatch` inherits the submitting
#     shell, and TARGETS defaults to targets.csv - the 193-residue CIF construct, not the
#     219-residue UniProt construct the brief specifies. Job 13516549 scored four shards against
#     the wrong target and nothing in the output CSV recorded which one it used, because
#     config_tag() does not include the construct. Here TARGETS is always passed explicitly.
#
#  2. A GPU that cannot run the job. --gres=gpu:1 drew an rtx_a4000 (16,376 MiB). Every design
#     failed with CUSOLVER_STATUS_INTERNAL_ERROR - an out-of-memory wearing a linalg costume -
#     for 54 minutes, writing a zero-row CSV while looking healthy in squeue. Of ~110 GPUs on
#     this cluster only ~15 can run this: 1080 Ti and gp100 are compute capability 6.x (the
#     torch cu13 wheels ship no cubins), 2080 Ti is 7.5, a4000/a4500 are 16/20 GB, and l4/3090
#     are exactly 24 GB which is the same trap with less margin. Only the three models below
#     are ever requested.
#
#  3. NSHARD not matching --array. The script shards with --shard K/NSHARD; if NSHARD is 8 and
#     the array is 0-19, twelve tasks re-score shard indices that do not exist and silently do
#     nothing useful. Both are computed here from one number.
#
#  4. An 8-hour walltime on 25 minutes of work. Slurm backfills a pending job into the gap ahead
#     of a higher-priority reservation only if it FITS; an 8h ask fits almost nothing, which is
#     why an array whose real work was 25 minutes was quoted a start time 9 hours out with the
#     GPUs idle. Walltime here is derived from the measured rate plus a 3x margin.
#
# MEASURED RATE: 137 designs in ~25 min on an rtx_pro_6000 = ~11 s/design. L40S and A6000 are
# slower; the 3x margin covers them. Overrunning is cheap anyway - the output CSV is
# append-and-flush and cmd_score skips (track, design_id, seed, tag) keys it already holds, so a
# TIMEOUT loses only the design in flight and resubmitting the same command resumes.

set -u

DESIGNS=${1:?usage: submit_rescore.sh DESIGNS.csv OUTDIR}
OUTDIR=${2:?usage: submit_rescore.sh DESIGNS.csv OUTDIR}
PER_SHARD=${PER_SHARD:-400}
TARGETS=${TARGETS:-targets_official.csv}
SEEDS=${SEEDS:-0}
SBATCH_SCRIPT=${SBATCH_SCRIPT:-rescore_msa.sbatch}
EXCLUDE=${EXCLUDE:-warlock25,warlock39,dwarf38}
SEC_PER_DESIGN=${SEC_PER_DESIGN:-11}
MARGIN=${MARGIN:-3}

for f in "$DESIGNS" "$TARGETS" "$SBATCH_SCRIPT"; do
    [ -f "$f" ] || { echo "missing: $f  (run this from the directory holding them)"; exit 1; }
done

NDESIGN=$(( $(wc -l < "$DESIGNS") - 1 ))
[ "$NDESIGN" -gt 0 ] || { echo "$DESIGNS has no data rows"; exit 1; }
NSEED=$(echo $SEEDS | wc -w)

NSHARD=$(( (NDESIGN + PER_SHARD - 1) / PER_SHARD ))
[ "$NSHARD" -lt 1 ] && NSHARD=1
PERSHARD_ACTUAL=$(( (NDESIGN + NSHARD - 1) / NSHARD ))

# Walltime from the measurement, floored at 1h (model load is ~2 min and worth a margin).
SECS=$(( PERSHARD_ACTUAL * NSEED * SEC_PER_DESIGN * MARGIN ))
HOURS=$(( (SECS + 3599) / 3600 ))
[ "$HOURS" -lt 1 ] && HOURS=1
CAPPED=0
if [ "$HOURS" -gt 12 ]; then          # beyond this, use more shards instead of a longer wall
    CAPPED=$HOURS
    HOURS=12
fi
WALL=$(printf "%02d:00:00" "$HOURS")

# Split the shard range across the three usable models, roughly in proportion to how many of
# each exist and are reachable: rtx_pro_6000 x8, l40s x5 usable, rtx_a6000 x2. Disjoint ranges
# mean the three arrays never contend for the same card and all three can run at once; a single
# array pinned to one model is what produced the multi-day start estimates.
#   model                  partition(s)              weight
MODELS=("rtx_pro_6000" "l40s" "rtx_a6000")
PARTS=("batch.q,killable.q" "batch.q,killable.q" "killable.q")
WEIGHT=(8 5 2)
TOTW=15

echo "designs      : $NDESIGN from $DESIGNS"
echo "targets      : $TARGETS"
echo "outdir       : $OUTDIR"
echo "seeds        : $SEEDS  ($NSEED per design)"
echo "shards       : $NSHARD x ~$PERSHARD_ACTUAL designs"
echo "walltime     : $WALL  (${SEC_PER_DESIGN}s/design x ${MARGIN}x margin)"
echo "gpu-hours    : ~$(( NDESIGN * NSEED * SEC_PER_DESIGN / 3600 )) total"
if [ "$CAPPED" -gt 0 ]; then
    echo
    echo "[warn] a shard needs ~${CAPPED}h at the measured rate but walltime is capped at 12h."
    echo "       Shards will hit TIMEOUT part-way. That is recoverable - the output CSV is"
    echo "       append-and-flush and a rerun of this exact command resumes - but you will have"
    echo "       to run it more than once. To finish in one pass use smaller shards, e.g."
    echo "       PER_SHARD=$(( PER_SHARD * 12 / CAPPED )) $0 $DESIGNS $OUTDIR"
fi
echo

# REFUSE TO WRITE INTO AN EXISTING RESULTS DIRECTORY. cmd_score APPENDS, and it skips
# (track, design_id, seed, tag) keys already present - so pointing a new run at an old OUTDIR
# does not overwrite, it silently interleaves. On 2026-11-28 that produced files holding rows
# from two different target constructs with nothing in the data to tell them apart, because
# config_tag() does not record the construct. The result looked like a finished run and was not.
# Nothing here ever deletes: this stops, and you choose the directory.
if [ -e "$OUTDIR" ] && ls "$OUTDIR"/scores_shard*.csv >/dev/null 2>&1; then
    n=$(ls "$OUTDIR"/scores_shard*.csv 2>/dev/null | wc -l)
    if [ "${RESUME:-0}" != "1" ]; then
        echo "REFUSING: $OUTDIR already holds $n scores_shard*.csv file(s)."
        echo
        echo "  A new run would APPEND to them and skip designs they already contain, mixing"
        echo "  configurations in one file. Nothing has been submitted and nothing deleted."
        echo
        echo "  To score into a fresh directory:   $0 $DESIGNS ${OUTDIR}_2"
        echo "  To genuinely resume THIS run with the SAME targets and designs:"
        echo "      RESUME=1 $0 $DESIGNS $OUTDIR"
        exit 1
    fi
    echo "[resume] $OUTDIR holds $n shard file(s); already-scored designs will be skipped."
    echo "[resume] this is only correct if TARGETS and DESIGNS match the original run."
fi

mkdir -p "$OUTDIR"

# Floor each model's share, then give the rounding remainder to MODELS[0] - the rtx_pro_6000,
# which is both the fastest card measured and the most plentiful, and unlike rtx_a6000 is
# reachable from batch.q. An earlier version handed the remainder to the LAST model, which sent
# every job of fewer than ~3 shards to the two killable-only A6000s: the scarcest hardware and
# the worst queue position, for the smallest jobs.
COUNT=()
assigned=0
for i in "${!MODELS[@]}"; do
    c=$(( NSHARD * WEIGHT[i] / TOTW ))
    COUNT[i]=$c
    assigned=$(( assigned + c ))
done
COUNT[0]=$(( COUNT[0] + NSHARD - assigned ))

start=0
for i in "${!MODELS[@]}"; do
    count=${COUNT[i]}
    [ "$count" -lt 1 ] && continue
    [ "$start" -ge "$NSHARD" ] && break
    end=$(( start + count - 1 ))
    [ "$end" -ge "$NSHARD" ] && end=$(( NSHARD - 1 ))

    cmd=(sbatch
         --array="${start}-${end}"
         --gres="gpu:${MODELS[i]}:1"
         --partition="${PARTS[i]}"
         --time="$WALL"
         --requeue
         --exclude="$EXCLUDE"
         --export="ALL,TARGETS=$TARGETS,DESIGNS=$DESIGNS,OUTDIR=$OUTDIR,NSHARD=$NSHARD,SEEDS=$SEEDS"
         "$SBATCH_SCRIPT")

    echo "shards ${start}-${end} on ${MODELS[i]}:"
    printf '  %q' "${cmd[@]}"; echo
    if [ "${DRYRUN:-0}" != "1" ]; then
        "${cmd[@]}"
    fi
    start=$(( end + 1 ))
done

if [ "${DRYRUN:-0}" = "1" ]; then
    echo; echo "DRYRUN=1, nothing submitted."
else
    echo
    echo "watch:    squeue -u \$USER"
    echo "verify:   grep -h '=== target track' ~/slurmlogs/bgx_rescore_*_*.out | sort -u"
    echo "          (want t6 = 182 aa and t7 = 219 aa; anything else, scancel at once)"
    echo "collect:  python rank_rescored.py --scores '$OUTDIR/scores_shard*.csv' --out ranked_expand.csv"
fi
