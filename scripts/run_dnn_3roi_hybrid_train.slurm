#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --job-name=dnn_3roi_4gpu
#SBATCH --output=${REPO_ROOT}/logs/dnn_3roi_hybrid/dnn_3roi_hybrid_train_4gpu_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/dnn_3roi_hybrid runs/exp_dnn_3roi_hybrid

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 9-channel 3-ROI cache + file lists already exist; rebuild only if missing.
TRAIN_LIST="preprocessed/Mixed_UBFC_African_DNN_3ROI/DataFileLists_videos/mixed_train.csv"
if [ ! -f "$TRAIN_LIST" ]; then
  echo "=== Building DNN-3ROI mixed file lists ==="
  python -u scripts/build_dnn_3roi_mixed_filelists.py
else
  echo "=== Reusing existing DNN-3ROI file lists ==="
fi

CONFIG="${CONFIG_FILE:-configs/MIXED_UBFC_AFRICAN_DNN_3ROI_HYBRID.yaml}"
echo "=== Starting 4-GPU training (warm-started, batch 4): $CONFIG ==="
python -u main.py --config_file "$CONFIG"
