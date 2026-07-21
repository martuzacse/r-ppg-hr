#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --job-name=y5f_3roi_MAN
#SBATCH --output=${REPO_ROOT}/logs/y5f_3roi_lm_MAN/man_train_2gpu_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/y5f_3roi_lm_MAN runs/exp_y5f_3roi_lm_MAN_hybrid

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1

CONFIG="${CONFIG_FILE:-configs/MIXED_UBFC_AFRICAN_Y5F_3ROI_LM_MAN_HYBRID.yaml}"
echo "=== MAN ablation: 3-ROI landmark + Melanin-Adaptive Normalization: $CONFIG ==="
python -u main.py --config_file "$CONFIG"
