#!/bin/bash
#SBATCH --job-name=bgx_k
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/fastscratch/%u/boltzgen/logs/%x_%j.out
#
# Does --use_kernels true work on t7, and is it faster? Submit BOTH:
#   sbatch --export=ALL,KERNELS=true  run/t7_kernels_canary.sbatch
#   sbatch --export=ALL,KERNELS=false run/t7_kernels_canary.sbatch
# Compare the two logs' total elapsed time. 8 designs each, ~15 min.

export SCRATCH=/fastscratch/$USER
export HF_HOME=$SCRATCH/hf_cache; export UV_CACHE_DIR=$SCRATCH/uv_cache
export PYTHONUNBUFFERED=1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate bgx_main
KERNELS=${KERNELS:-true}
cd $SCRATCH/boltzgen
echo "=== kernels=$KERNELS"; date
boltzgen run binderdesign_3/epitopes/t7_il7r_d1_distal/binder.yaml \
    --output out/canary_k$KERNELS \
    --protocol protein-anything --inverse_fold_model solublempnn \
    --num_designs 8 --budget 8 --use_kernels $KERNELS
date; echo "=== done kernels=$KERNELS"
