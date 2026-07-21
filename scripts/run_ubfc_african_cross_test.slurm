#!/bin/bash
#SBATCH --partition=ai
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --job-name=ubfc_african_test
#SBATCH --output=${REPO_ROOT}/logs/cross_dataset/ubfc_african_cross_%j.log

set -eo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
mkdir -p logs runs/exp_ubfc_african_cross

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rppg
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:16}"

python -u main.py --config_file configs/UBFC_AFRICAN_FULL_MODEL_ONLY_TEST.yaml
