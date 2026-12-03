#!/bin/bash
# preflight.sh - run on a Sherlock LOGIN NODE after rsync, before submitting anything.
#
# Everything here is free: no GPU, no queue. It checks the things that would otherwise
# fail 28 array tasks at once, three hours into a queue wait.
#
#   bash run/preflight.sh
#
set -uo pipefail

# Same two lines as check_all.sh, so this can be run from anywhere. Guarded only so the
# file/manifest checks still work off-cluster; `set +u` around the source because env.sh
# is not written to survive `set -u`.
if [ -n "${SCRATCH:-}" ] && [ -f "$SCRATCH/boltzgen/env.sh" ]; then
    set +u; source "$SCRATCH/boltzgen/env.sh"; set -u
    cd "$SCRATCH/boltzgen/binderdesign_1" || exit 1
else
    cd "$(dirname "$0")/.." || exit 1
fi
fail=0
note() { printf '  %-6s %s\n' "$1" "$2"; [ "$1" = "FAIL" ] && fail=$((fail+1)); return 0; }

echo "=== 1. files present ==="
for d in epitopes epitopes/_targets scaffolds run; do
    [ -d "$d" ] && note ok "$d/" || note FAIL "$d/ MISSING"
done
n_arms=$(find epitopes -name binder.yaml | wc -l)
n_tgt=$(find epitopes/_targets -name '*.cif' 2>/dev/null | wc -l)
n_scaf=$(find scaffolds -name '*.yaml' 2>/dev/null | wc -l)
note info "$n_arms binder.yaml, $n_tgt target CIFs, $n_scaf scaffolds"
[ "$n_arms" -eq 28 ] || note FAIL "expected 28 arms, found $n_arms"
[ "$n_tgt" -eq 7 ] || note FAIL "expected 7 target CIFs, found $n_tgt"

echo
echo "=== 2. manifest matches the specs ==="
if [ -f run/arms.tsv ]; then
    n_man=$(( $(wc -l < run/arms.tsv) - 1 ))
    note info "arms.tsv lists $n_man arms"
    [ "$n_man" -eq "$n_arms" ] || note FAIL "arms.tsv ($n_man) != binder.yaml count ($n_arms)"
    if [ "$(tr -cd '\r' < run/arms.tsv | wc -c)" -gt 0 ]; then
        note FAIL "arms.tsv has CRLF endings - the sbatch would select no arm. Fix: sed -i 's/\r$//' run/arms.tsv"
    fi
    for tier in small large; do
        n=$(tr -d '\r' < run/arms.tsv | awk -F'\t' -v t="$tier" 'NR>1 && $6==t' | wc -l)
        note info "tier $tier: $n arms   ->   sbatch --array=1-$n ... run/pilot_array.sbatch $tier"
    done
    # every manifest arm must have a spec on disk
    while IFS=$'\t' read -r arm _; do
        [ -f "epitopes/$arm/binder.yaml" ] || note FAIL "arms.tsv names $arm but epitopes/$arm/binder.yaml is missing"
    done < <(tail -n +2 run/arms.tsv)
else
    note FAIL "run/arms.tsv missing - run: python run/make_arms.py"
fi

echo
echo "=== 3. static spec verification ==="
if command -v bgx >/dev/null 2>&1; then
    bgx python run/verify_specs.py >/tmp/pf_verify.$$ 2>&1
else
    python run/verify_specs.py >/tmp/pf_verify.$$ 2>&1
fi
if grep -q "^0 arm(s) with problems" /tmp/pf_verify.$$; then
    note ok "all specs verify"
else
    note FAIL "verify_specs reported problems:"
    grep "!!" /tmp/pf_verify.$$ | head -20
fi
rm -f /tmp/pf_verify.$$

echo
echo "=== 4. environment ==="
if [ -n "${SCRATCH:-}" ]; then note ok "SCRATCH=$SCRATCH"; else note FAIL "SCRATCH unset - are you on Sherlock?"; fi
if [ -n "${SCRATCH:-}" ] && [ -f "$SCRATCH/boltzgen/env.sh" ]; then
    note ok "env.sh found"
    # shellcheck disable=SC1091
    source "$SCRATCH/boltzgen/env.sh" 2>/dev/null
    [ -n "${BG_DIR:-}" ] && note ok "BG_DIR=$BG_DIR" \
        || note FAIL "env.sh does not set BG_DIR, which pilot_array.sbatch needs"
    if [ -n "${BG_DIR:-}" ]; then
        here=$(pwd -P)
        want=$(cd "$BG_DIR/binderdesign_1" 2>/dev/null && pwd -P)
        [ "$here" = "$want" ] && note ok "this checkout IS \$BG_DIR/binderdesign_1" \
            || note FAIL "pilot expects \$BG_DIR/binderdesign_1 = $want, but you are in $here"
    fi
    command -v bgx >/dev/null 2>&1 && note ok "bgx on PATH" || note FAIL "bgx not on PATH after sourcing env.sh"
else
    note FAIL "${SCRATCH:-<unset>}/boltzgen/env.sh not found"
fi
if [ -n "${SCRATCH:-}" ]; then
    mkdir -p "$SCRATCH/boltzgen/logs" && note ok "log dir $SCRATCH/boltzgen/logs"
fi

echo
echo "=== 5. GPU partition ==="
sinfo -p gpu -h -N -o "%t|%G|%f" 2>/dev/null | grep -E "^(idle|mix)" | awk -F'|' '
  { match($3,/GPU_SKU:[^,]+/); print "  free now: " substr($3,RSTART,RLENGTH) }' | sort | uniq -c \
  || note info "sinfo unavailable"

echo
if [ "$fail" -eq 0 ]; then
    cat <<'EOF'
=== READY ===
Submit, smallest tier first so a mistake is cheap:

  cd $BG_DIR/binderdesign_1
  sbatch --array=1-15                             run/pilot_array.sbatch small
  sbatch --array=1-13 --time=08:00:00 --mem=80GB  run/pilot_array.sbatch large

Watch one task before trusting the rest:
  squeue -u $USER
  tail -f $SCRATCH/boltzgen/logs/bg_pilot_*_1.out

When they finish:
  python run/summarize_pilot.py --pilot-root $BG_DIR/out/pilot --out run/pilot_summary.csv
EOF
else
    echo "=== $fail PROBLEM(S) - fix before submitting ==="
    exit 1
fi
