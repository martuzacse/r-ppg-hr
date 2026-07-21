#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=96:00:00
#SBATCH --job-name=dnn_hyb_4gpu
#SBATCH --output=${REPO_ROOT}/logs/dnn_hybrid/dnn_hybrid_train_4gpu_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/dnn_hybrid runs/exp_dnn_hybrid

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Build mixed file lists from DNN caches first
echo "=== Building DNN mixed file lists ==="
python -u scripts/build_dnn_mixed_filelists.py

CONFIG="${CONFIG_FILE:-configs/MIXED_UBFC_AFRICAN_DNN_HYBRID.yaml}"
echo "=== Starting 4-GPU training ==="
python -u main.py --config_file "$CONFIG"
