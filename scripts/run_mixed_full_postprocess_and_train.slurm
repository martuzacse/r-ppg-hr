#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=96:00:00
#SBATCH --job-name=mixed_full_tr
#SBATCH --output=${REPO_ROOT}/logs/mixed/mov_mp4_ubfc/mixed_full_post_train_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/mixed/mov_mp4_ubfc runs/exp_mixed_ubfc_african_mov_mp4_full

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

echo "=== Merge African preprocess fragments ==="
python -u scripts/merge_african_file_lists.py \
  --config_file configs/African_MOV_EFFICIENTPHYS_ALL_VIDEOS.yaml

echo "=== Rebuild mixed file lists (full MOV+mp4 + UBFC) ==="
python -u scripts/build_mixed_ubfc_african_videos_filelists.py

echo "=== Train EfficientPhys 4-GPU (full dataset) ==="
CONFIG="${CONFIG_FILE:-configs/MIXED_UBFC_AFRICAN_MOV_MP4_FULL_RETRAIN.yaml}"
python -u main.py --config_file "$CONFIG"
