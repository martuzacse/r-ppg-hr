#!/bin/bash
#SBATCH --partition=ai
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --job-name=mixed_3src_post
#SBATCH --output=${REPO_ROOT}/logs/mixed/mov_mp4_ubfc/postprocess_and_train_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/mixed/mov_mp4_ubfc runs/exp_mixed_ubfc_african_mov_mp4

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

echo "=== Merge African preprocess fragments ==="
python -u scripts/merge_african_file_lists.py \
  --config_file configs/African_MOV_EFFICIENTPHYS_ALL_VIDEOS.yaml

echo "=== Rebuild mixed UBFC + MOV + mp4 file lists ==="
python -u scripts/build_mixed_ubfc_african_videos_filelists.py

echo "=== Train EfficientPhys (3-way balanced) ==="
CONFIG="${CONFIG_FILE:-configs/MIXED_UBFC_AFRICAN_MOV_MP4_GENERALIZE.yaml}"
python -u main.py --config_file "$CONFIG"
