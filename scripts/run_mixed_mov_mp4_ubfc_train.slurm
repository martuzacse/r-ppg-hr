#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=96:00:00
#SBATCH --job-name=mixed_3src_4gpu
#SBATCH --output=${REPO_ROOT}/logs/mixed/mov_mp4_ubfc/mixed_3src_train_4gpu_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs/mixed/mov_mp4_ubfc runs/exp_mixed_ubfc_african_mov_mp4

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"
export CUDA_VISIBLE_DEVICES=0,1,2,3

CONFIG="${CONFIG_FILE:-configs/MIXED_UBFC_AFRICAN_MOV_MP4_GENERALIZE.yaml}"
python -u main.py --config_file "$CONFIG"
