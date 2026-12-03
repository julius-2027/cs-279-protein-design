#!/bin/bash
#SBATCH --job-name=bgx_rescore
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=/fastscratch/%u/boltzgen/logs/%x_%j.out

ARM=${ARM:-t7_il7r_d1_distal}; PROTOCOL=${PROTOCOL:-protein-anything}
R=/fastscratch/$USER/boltzgen
export HF_HOME=/fastscratch/$USER/hf_cache UV_CACHE_DIR=/fastscratch/$USER/uv_cache
export PATH=$HOME/miniconda3/envs/bgx_main/bin:$PATH
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH

boltzgen run $R/binderdesign_3/epitopes/$ARM/binder.yaml --output $R/out/rescore/$ARM \
  --protocol $PROTOCOL --inverse_fold_model boltzif --num_designs 100 --budget 40 \
  --use_kernels false --reuse --steps esmfold2_scoring analysis filtering
