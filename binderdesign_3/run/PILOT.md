# Running the pilot

28 arms x 100 designs, scored with **Boltz-2** (not ESMFold2 — see "Scoring" below).

## 1. rsync from the laptop

From the directory *above* `binderdesign_1`:

```bash
rsync -avz --delete \
  --exclude 'refstruct/' --exclude '__pycache__/' --exclude '*.pyc' \
  --exclude 'run/checked/' --exclude 'discovery/' --exclude '*~' \
  binderdesign_1/ njulius@login.sherlock.stanford.edu:/scratch/users/njulius/boltzgen/binderdesign_1/
```

16 MB. `refstruct/` is 248 MB of reference PDB structures used only to *build* the specs —
the specs are already built, and nothing at run time reads it. `refs/` is small and comes
along because the novelty check needs it after the pilot.

The destination must be `$BG_DIR/binderdesign_1`, because that is where
`pilot_array.sbatch` looks. Preflight checks this.

**`--delete` overwrites edits made on Sherlock.** Make changes locally and re-sync, or
drop `--delete` and accept that removed files linger. The `source env.sh` + `cd` lines
added to `check_all.sh` and `preflight.sh` are already in the local copies.

**Line endings.** Every shell, sbatch and data file in this tree is LF. If you ever edit
one on Windows and it comes back CRLF, `bash` fails with `$'\r': command not found` and
Slurm fails the same way. `arms.tsv` is the quiet one: the sbatch selects its arm with
`awk '$6==tier'`, and against CRLF the last field is `small\r`, so no arm ever matches and
all 28 tasks exit after their queue wait. Both readers now pipe through `tr -d`, preflight
checks for it, and `make_arms.py` writes `lineterminator="\n"` — csv defaults to `\r\n` on
every platform, so that one was a latent bug regardless of Windows. To fix by hand:
`sed -i 's/\r$//' run/*.sh run/*.sbatch run/arms.tsv`

## 2. preflight on the login node

```bash
ssh njulius@login.sherlock.stanford.edu
cd /scratch/users/njulius/boltzgen/binderdesign_1
bash run/preflight.sh
```

Free, no queue. It checks the 28 specs are present and verify, the manifest matches them,
`env.sh` sets `BG_DIR`, `bgx` is on PATH, and prints which GPUs are free right now. It
prints the exact sbatch lines when it passes. **Do not submit until it does.**

Optionally also run `bash run/check_all.sh`, which adds `boltzgen check` on every arm.
Slower (it parses each spec through BoltzGen) but it is the last thing that can catch a
spec BoltzGen dislikes before you spend queue time.

## 3. submit

```bash
sbatch --array=1-15                             run/pilot_array.sbatch small
sbatch --array=1-13 --time=08:00:00 --mem=80GB  run/pilot_array.sbatch large
```

Submit `small` first and let one task get through before submitting `large`: if something
is wrong with the environment it is better to learn it on a 1.5 h arm than a 5.7 h one.

The script pins `--constraint="GPU_SKU:L40S|GPU_SKU:H100_SXM5"`. That is deliberate: half
of `-p gpu` is 11-12 GB cards that cannot hold the 492-residue TL1A arms, and they are
4.5x slower. L40S and H100 are also, conveniently, the least contested cards on the
partition. 48 GPUs to land on.

Expected cost: **97 GPU-hours on L40S, 39 on H100** for all 28 arms.

## 4. watch

```bash
squeue -u $USER
tail -f $SCRATCH/boltzgen/logs/bg_pilot_*_1.out
```

Each task prints its arm, protocol, step list, the GPU it got and the driver version
before starting. An arm whose `all_designs_metrics.csv` already exists is skipped, so if
tasks time out you can resubmit the same array and only the unfinished arms rerun.

## 5. summarize

```bash
python run/summarize_pilot.py --pilot-root $BG_DIR/out/pilot \
    --arms run/arms.tsv --total-per-track 3000 --out run/pilot_summary.csv
```

Ranks arms by how many designs clear the ipSAE cut (tail, not median — you submit 20
sequences, so the right tail is what matters), applies the competition compliance gate
first, and proposes a production split. **Check `compliant_frac` before trusting any
share**: an arm whose designs are mostly rejected on length is a scaffold problem, not a
verdict on the epitope.

## Scoring: Boltz-2, not ESMFold2

The competition screens open-team entries with ESMFold2 + ipSAE, 1 seed, 1 sample, no
template (rules 5(2)). BoltzGen 0.3.2 can compute exactly that — but its ESMFold2 worker
runs in an isolated runtime pinned to CUDA 13 (`cuda-toolkit==13.0.2`), and no GPU on this
cluster has a driver new enough. So the pilot ranks on the Boltz-2 columns
(`design_to_target_ipsae` and friends), which are a proxy for the organizers' score, not
the same number.

`pilot_array.sbatch` therefore passes `--steps` explicitly rather than relying on the
protocol default, so the run behaves the same whether the sandbox has 0.3.1 (no
`esmfold2_scoring` step) or 0.3.2 (where it would abort on the driver check).

Nothing downstream is hardcoded to this choice: `summarize_pilot.py` and
`select_final.py` both prefer `esmfold2_*` columns when present and fall back to the
Boltz-2 ones. If ESMFold2 becomes reachable later — a driver upgrade, or building the
runtime against CUDA 12, which the code permits because its probe checks only that *some*
CUDA op runs — rescoring the survivors is a separate, much cheaper job than redesigning.

## What this does not cover

- Novelty gating (`novelty_check.py`) — run after the pilot, before selection.
- `select_final.py` — picks the 20 per track; needs the novelty report.
- The method summary required by rules 4(3).
