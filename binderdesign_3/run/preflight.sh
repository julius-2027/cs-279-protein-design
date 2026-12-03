#!/bin/bash
# preflight.sh - run on a Beocat LOGIN NODE after rsync, before submitting anything.
#
#   bash run/preflight.sh
#
# Everything here is free: no GPU, no queue. It checks the things that would otherwise
# fail every array task at once, after they had already waited in the queue.
#
# It does NOT run `boltzgen check` - that is run/check_all.sh, which is slower and worth
# doing once after any change to the specs.

set -uo pipefail

fail=0
note() { printf '  %-6s %s\n' "$1" "$2"; [ "$1" = "FAIL" ] && fail=$((fail + 1)); return 0; }

: "${USER:=$(id -un 2>/dev/null || echo unknown)}"
ENVFILE="/fastscratch/$USER/boltzgen/env_beocat.sh"
if [ -f "$ENVFILE" ]; then
    set +u; source "$ENVFILE"; set -u          # env files are not written for `set -u`
    cd "$BG_DIR/binderdesign_3" 2>/dev/null || cd "$(dirname "$0")/.."
else
    cd "$(dirname "$0")/.." || exit 1
fi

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
    while IFS=$'\t' read -r arm _; do
        [ -f "epitopes/$arm/binder.yaml" ] || note FAIL "arms.tsv names $arm but its binder.yaml is missing"
    done < <(tr -d '\r' < run/arms.tsv | tail -n +2)
else
    note FAIL "run/arms.tsv missing - run: python run/make_arms.py"
fi

echo
echo "=== 3. static spec verification ==="
python run/verify_specs.py > /tmp/pf_verify.$$ 2>&1
if grep -q "^0 arm(s) with problems" /tmp/pf_verify.$$; then
    note ok "all specs verify"
else
    note FAIL "verify_specs reported problems:"
    grep "!!" /tmp/pf_verify.$$ | head -20
fi
rm -f /tmp/pf_verify.$$

echo
echo "=== 4. whole targets (the point of binderdesign_3) ==="
n_partial=$(grep -l "PARTIAL TARGET" epitopes/*/binder.yaml 2>/dev/null | wc -l)
if [ "$n_partial" -eq 0 ]; then
    note ok "every arm includes its whole target - nothing cropped"
else
    note FAIL "$n_partial arm(s) still crop the target; re-run make_epitope_targets.py"
fi

echo
echo "=== 5. environment ==="
if [ -f "$ENVFILE" ]; then
    note ok "env_beocat.sh found"
    [ -n "${BG_DIR:-}" ] && note ok "BG_DIR=$BG_DIR" \
        || note FAIL "env_beocat.sh does not set BG_DIR, which pilot_array.sbatch needs"
    here=$(pwd -P); want=$(cd "$BG_DIR/binderdesign_3" 2>/dev/null && pwd -P)
    [ "$here" = "${want:-}" ] && note ok "this checkout IS \$BG_DIR/binderdesign_3" \
        || note FAIL "pilot expects \$BG_DIR/binderdesign_3 ($want), you are in $here"
    command -v bgx >/dev/null 2>&1 && note ok "bgx available" || note FAIL "bgx not defined"
    command -v boltzgen >/dev/null 2>&1 \
        && note ok "boltzgen $(boltzgen --version 2>/dev/null | head -1)" \
        || note FAIL "boltzgen not on PATH - is the bgx conda env active?"
    note info "HF_HOME=${HF_HOME:-<unset>}"
else
    note FAIL "$ENVFILE not found - copy it: cp run/env_beocat.sh $ENVFILE"
fi
if [ -d /fastscratch ]; then
    mkdir -p "/fastscratch/$USER/boltzgen/logs" \
        && note ok "log dir /fastscratch/$USER/boltzgen/logs"
fi

echo
echo "=== 6. GPUs free right now (informational) ==="
# Hard timeout: this is a nicety, and `sinfo -N` over every node on the cluster will hang
# indefinitely when slurmctld is loaded. Never let it block the checks that matter.
if ! command -v sinfo >/dev/null 2>&1; then
    note info "sinfo not found - skipping"
else
    free=$(timeout 15 sinfo -h -N -o "%t|%G" 2>/dev/null \
             | grep -E "^(idle|mix)" \
             | grep -oE "(l40s|rtx_pro_6000|rtx_a6000):[0-9]+" | sort | uniq -c)
    if [ -n "$free" ]; then
        echo "$free" | sed 's/^/  /'
    else
        note info "sinfo timed out or reported no free L40S / PRO 6000 - not a blocker;"
        note info "check by hand later with: sinfo -p batch.q,killable.q -o '%P %t %G %N'"
    fi
fi

echo
if [ "$fail" -eq 0 ]; then
    echo "=== READY ==="
    echo "Submit ONE canary per tier first and read its log before the rest."
    echo "Exact lines (ranges and resources) come from:"
    echo "    python run/make_arms.py"
    echo
    python run/make_arms.py 2>/dev/null | grep -E "^(small|large|xl) "
    echo
    echo "Watch:   squeue --me"
    echo "         tail -f /fastscratch/$USER/boltzgen/logs/bg_pilot_*.out"
    echo "Then:    python run/summarize_pilot.py --pilot-root \$BG_DIR/out/pilot \\"
    echo "             --arms run/arms.tsv --out run/pilot_summary.csv"
else
    echo "=== $fail PROBLEM(S) - fix before submitting ==="
    exit 1
fi
