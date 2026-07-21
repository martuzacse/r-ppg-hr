#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=96:00:00
#SBATCH --job-name=hybrid_v2_4gpu
#SBATCH --output=${REPO_ROOT}/logs/hybrid_loss_v2/hybrid_v2_train_4gpu_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/hybrid_loss_v2 runs/exp_hybrid_loss_v2

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

CONFIG="${CONFIG_FILE:-configs/MIXED_UBFC_AFRICAN_HYBRID_LOSS_V2.yaml}"
python -u main.py --config_file "$CONFIG"
