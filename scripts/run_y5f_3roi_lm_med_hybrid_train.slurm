#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --job-name=y5flmmed_4gpu
#SBATCH --output=${REPO_ROOT}/logs/y5f_3roi_lm_med_hybrid/y5f_3roi_lm_med_train_4gpu_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/y5f_3roi_lm_med_hybrid runs/exp_y5f_3roi_lm_med_hybrid

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

echo "=== Building Y5F landmark-3ROI mixed file lists ==="
python -u scripts/build_y5f_3roi_lm_med_mixed_filelists.py

CONFIG="${CONFIG_FILE:-configs/MIXED_UBFC_AFRICAN_Y5F_3ROI_LM_MED_HYBRID.yaml}"
echo "=== Starting 4-GPU training (landmark ROIs, warm-started): $CONFIG ==="
python -u main.py --config_file "$CONFIG"
