#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=96:00:00
#SBATCH --job-name=african_train_4gpu
#SBATCH --output=${REPO_ROOT}/logs/african_mov/full_70_15_15/african_train_4gpu_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs runs/exp_african_mov_full runs/exp_african_mov_pilot

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"

# DataParallel uses cuda:0..3 on the allocated node.
export CUDA_VISIBLE_DEVICES=0,1,2,3

CONFIG="${CONFIG_FILE:-configs/African_MOV_EFFICIENTPHYS_FULL_PARALLEL.yaml}"
python -u main.py --config_file "$CONFIG"
