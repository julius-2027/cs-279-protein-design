#!/bin/bash
#SBATCH --job-name=bgx_inspect
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/homes/%u/slurmlogs/%x_%j.out
# LOG TO $HOME, NOT /fastscratch. Slurm writes this file as the job runs; on a wedged
# filesystem that write can block the job itself. mkdir -p ~/slurmlogs before submitting -
# Slurm does not create the directory and the job fails outright if it is missing.
#
# Validate esmfold2_ipsae_score.py against the real ESMFold2 before committing GPU-hours to the
# 1,094-design rescore, and measure the per-design rate so the shard count is arithmetic.
#
#   sbatch --gres=gpu:l40s:1 run/inspect_esm.sbatch
#   sbatch --gres=gpu:rtx_pro_6000:1 run/inspect_esm.sbatch     # compare, the pro_6000s were 4x slow
#
# WHY THIS RUNS AT ALL: esmfold2_ipsae_score.py calls self.builder.fold(...). BoltzGen's own
# worker never uses that method - it calls builder.prepare_input() instead - so the fold() path
# has never been exercised here. If it does not exist, or the result object differs, only the
# small extract_* helpers need changing, but we need to know NOW and not eight hours in.
#
# N is deliberately tiny. Two 4-design canaries today were each extrapolated into a wrong plan
# (fixed/marginal split, then PTX JIT), so this one reports BOTH a total and a marginal rate and
# the marginal is the only number used to size the array.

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

N=${N:-6}
LOOPS=${LOOPS:-20}
STEPS=${STEPS:-200}
OUTDIR=${OUTDIR:-$HOME/rescore_canary}
# DESIGNS must be defined HERE too. The shared edit that moved both scripts into $WORK
# swapped the hardcoded run/rescore_designs.csv for "$DESIGNS", but only rescore_msa.sbatch
# declared the variable; here it expanded to empty and awk read stdin, producing a header-only
# canary.csv and "need columns [...], found None".
DESIGNS=${DESIGNS:-rescore_designs.csv}
[ -s "$DESIGNS" ] || { echo "=== FAILED: no $DESIGNS in $WORK"; exit 1; }
TARGETS=${TARGETS:-targets.csv}

# CHECK EVERY INPUT BEFORE THE MODEL LOADS. Two runs died after selftest and inspect-model
# had already passed - once on an undefined $DESIGNS, once on a missing targets.csv - each
# costing a full queue wait plus a weight load to learn that a 140 KB file was absent.
miss=0
for f in "$DESIGNS" "$TARGETS" esmfold2_ipsae_score.py; do
    [ -s "$f" ] || { echo "=== MISSING: $WORK/$f"; miss=1; }
done
while IFS=, read -r trk name fasta a3m copies; do
    case "$trk" in track|"") continue;; esac
    [ -s "$a3m" ] || { echo "=== MISSING target MSA for track $trk: $WORK/$a3m"; miss=1; }
done < "$TARGETS" 2>/dev/null
[ "$miss" -eq 0 ] || { echo "=== FAILED: stage the missing files into $WORK and resubmit"; exit 1; }
echo "=== inputs ok: $(($(wc -l < "$DESIGNS") - 1)) designs, targets $(tail -n +2 "$TARGETS" | wc -l)"

BAD_NODES=${BAD_NODES:-warlock25}
HOST=$(hostname -s)
for b in $BAD_NODES; do
    [ "$HOST" = "$b" ] && { echo "=== ABORT: $HOST is on the bad-node list"; exit 1; }
done
# GPU CAPABILITY GUARD. --gres=gpu:1 takes whatever is free, and Beocat has cards that cannot
# run this at all. Array 13509973 lost six of eight shards in 90 seconds: shard 1 OOMed on a
# 10.58 GiB card (ESMFold2 needs ~16 GB) and shards 3-7 died with "no kernel image is available
# for execution on the device" - the torch cu13 wheels ship no cubins for pre-Turing GPUs.
# Both are properties of the card, knowable before the model loads, so check and exit fast:
# a shard that aborts in 2s frees the slot, while one that dies after the load has burned it.
MIN_VRAM_MIB=${MIN_VRAM_MIB:-16000}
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
echo "=== host $HOST"; date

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
        echo "=== FAILED: could not resolve the ESMFold2 runtime"; exit 1; }
fi
echo "=== esm interpreter: $ESMPY"
if [ ! -x "$ESMPY" ]; then
    echo "=== FAILED: resolved ESM interpreter is not executable: [$ESMPY]"
    exit 1
fi
"$ESMPY" -c "from importlib.metadata import version; print('esm', version('esm'))"

# 1. ipSAE math, no GPU needed, catches a broken checkout before anything expensive.
echo; echo "######## selftest"
"$ESMPY" esmfold2_ipsae_score.py selftest || { echo "=== FAILED selftest"; exit 1; }

# 2. Does builder.fold() exist, and what does it return?
echo; echo "######## inspect-model"
"$ESMPY" esmfold2_ipsae_score.py inspect-model || { echo "=== FAILED inspect-model"; exit 1; }

# 3. Timed slice at the REAL settings, on real designs from both tracks.
mkdir -p "$OUTDIR"
head -1 "$DESIGNS" > "$OUTDIR/canary.csv"
awk -F, 'NR>1 && $1==6' "$DESIGNS" | head -$(( N / 2 )) >> "$OUTDIR/canary.csv"
awk -F, 'NR>1 && $1==7' "$DESIGNS" | head -$(( N / 2 )) >> "$OUTDIR/canary.csv"
echo; echo "######## timed score: $(($(wc -l < "$OUTDIR/canary.csv") - 1)) designs, loops=$LOOPS steps=$STEPS"

t0=$SECONDS
"$ESMPY" esmfold2_ipsae_score.py score \
    --designs "$OUTDIR/canary.csv" --targets "$TARGETS" \
    --out "$OUTDIR/scores.csv" --seeds 0 \
    --loops "$LOOPS" --steps "$STEPS" --samples 1 \
    --save-structures "$OUTDIR/cif"
rc=$?
el=$(( SECONDS - t0 ))
date

n=$(( $(wc -l < "$OUTDIR/scores.csv" 2>/dev/null || echo 1) - 1 ))
if [ "$rc" -ne 0 ] || [ "$n" -lt 1 ]; then
    echo "=== FAILED score (rc=$rc, $n rows)"; exit "${rc:-1}"
fi
echo "=== ${el}s wall for $n designs = $(( el / n )) s/design INCLUDING model load"
echo "=== size the array on the per-design time printed by the script itself, not on this"
echo "=== done"
