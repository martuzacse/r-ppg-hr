#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=96:00:00
#SBATCH --job-name=mixed_imbal_2gpu
#SBATCH --output=${REPO_ROOT}/logs/mixed/imbalance/mixed_imbalance_train_2gpu_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/mixed/imbalance runs/exp_mixed_ubfc_african_imbalance

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1

CONFIG="${CONFIG_FILE:-configs/MIXED_UBFC_AFRICAN_IMBALANCE_EFFICIENTPHYS.yaml}"
echo "Launching imbalance-aware EfficientPhys training with 2 GPUs: $CONFIG"
python -u main.py --config_file "$CONFIG"
