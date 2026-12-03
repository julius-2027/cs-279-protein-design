# env_beocat.sh - sourced by every batch job. Copy to /fastscratch/$USER/boltzgen/
#
#   cp run/env_beocat.sh /fastscratch/$USER/boltzgen/env_beocat.sh
#
# A batch job gets none of your interactive shell set-up, so everything the pipeline needs
# is recorded here. This replaces the Sherlock env.sh, which activated an apptainer
# sandbox; Beocat runs Rocky 9.9 with glibc 2.34, new enough for ordinary PyTorch wheels,
# so there is no container and `bgx` is just a pass-through.

export SCRATCH="/fastscratch/$USER"
export BG_DIR="$SCRATCH/boltzgen"

# Weights go on fastscratch, not in $HOME. Two reasons: $HOME is near its 1 TB quota, and
# every array task shares this one cache instead of each downloading ~6 GB.
# fastscratch may be purged after 30 days, so copy finished results back to $HOME.
export HF_HOME="$SCRATCH/hf_cache"
export BOLTZ_CACHE="$SCRATCH/boltz_cache"
mkdir -p "$HF_HOME" "$BOLTZ_CACHE" "$BG_DIR/logs"

# ---------------------------------------------------------------- the conda environment
#
# We put the env's bin on PATH instead of calling `conda activate`, deliberately.
#
# `conda activate` is a SHELL FUNCTION defined by conda's init hook. Slurm copies the
# submitting shell's environment VARIABLES into the job (--export=ALL by default) but not
# its functions, so inside a batch job CONDA_EXE and CONDA_PREFIX look set while `conda`
# resolves to the bare executable - which answers "Run 'conda init' before 'conda
# activate'" and exits non-zero. An earlier version of this file only sourced conda.sh
# when CONDA_EXE was unset, so the inherited variable suppressed exactly the fix that was
# needed, and every array task died on the first line.
#
# Putting $BGX_ENV/bin first achieves what activation achieves here - the right python,
# the right boltzgen - with no hook, no functions, and no interaction with `set -eu` in
# the caller. Override BGX_ENV if the environment lives elsewhere.
export BGX_ENV="${BGX_ENV:-$HOME/miniconda3/envs/bgx}"
if [ ! -x "$BGX_ENV/bin/python" ]; then
    echo "env_beocat.sh: no python at $BGX_ENV/bin - set BGX_ENV to your conda env" >&2
    echo "               (conda env list, then export BGX_ENV=/path/to/envs/bgx)" >&2
    return 1 2>/dev/null || exit 1
fi
export PATH="$BGX_ENV/bin:$PATH"
export CONDA_PREFIX="$BGX_ENV"

# On Sherlock bgx ran the command inside the apptainer sandbox. Here it runs it directly.
# Keeping the name means pilot_array.sbatch is identical on both clusters.
bgx() { "$@"; }
