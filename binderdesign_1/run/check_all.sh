#!/bin/bash
# check_all.sh - validate every design spec on a LOGIN NODE before spending any GPU time.
#
# Two stages, cheapest first.
#
# 1. verify_specs.py (pure python, no boltzgen): the target CIF exists and is numbered 1..N
#    per chain with label_seq_id == auth_seq_id, every include: res_index exists in that
#    file, every binding: residue is inside the include: selection, and the entity shape
#    matches the arm's protocol.
#
# 2. `boltzgen check`: parses the YAML and writes a .cif with the design and binding
#    annotations in the B-factor column.
#
# SETTLED: binding: is read in target.cif numbering, exactly like include:. It is NOT
# renumbered inside the include: selection. In boltzgen/data/parse/schema.py, include,
# exclude, design, not_design and binding_types all resolve res_index against
#     c_start = structure.chains[name]["res_idx"]
# which is the chain's offset in the whole parsed file and is independent of include_mask
# (applied later). So a cropped arm's binding: residues mean what they say.
#
# The invariant that makes this safe: parse_range computes c_start + index - 1, so an index
# is the Nth RESIDUE OF THE CHAIN, not auth_seq_id. Those are the same number only because
# target.cif is numbered 1..N per chain with no gaps. Stage 1 checks that on every file; if
# it ever fails, every index in every spec is wrong.
#
# AFTER IT RUNS, it is still worth one look: open run/checked/<arm>.cif for a CROPPED arm
# (t4_tfr1_apical, 380 of 1278 residues) in https://molstar.org/viewer/, colour by
# B-factor, and confirm the highlighted residues are the intended surface patch. Cross-
# check against the "hotspots:" comment in that arm's binder.yaml and against selection.csv.
# This no longer gates the pilot - it catches a wrong epitope, not a wrong numbering.
#
# usage:  bash run/check_all.sh

set -u
source $SCRATCH/boltzgen/env.sh
cd $SCRATCH/boltzgen/binderdesign_1

echo "=== stage 1: static spec verification ==="
bgx python run/verify_specs.py || {
    echo "static verification FAILED - fix the specs before running boltzgen check"
    exit 1
}

echo
echo "=== stage 2: boltzgen check ==="
mkdir -p run/checked
pass=0; fail=0
for y in epitopes/*/binder.yaml; do
    arm=$(basename "$(dirname "$y")")
    if bgx boltzgen check "$y" --output "run/checked/$arm" > "run/checked/$arm.log" 2>&1; then
        echo "  OK    $arm"
        pass=$((pass+1))
    else
        echo "  FAIL  $arm   (see run/checked/$arm.log)"
        tail -5 "run/checked/$arm.log" | sed 's/^/          /'
        fail=$((fail+1))
    fi
done
echo
echo "$pass passed, $fail failed"
echo
echo "NOW LOOK AT THE STRUCTURES. Start with t4_tfr1_apical (cropped) and compare against"
echo "t6_tnfr1_tnf (uncropped control). See the header of this script for why."
[ "$fail" -eq 0 ] || exit 1
